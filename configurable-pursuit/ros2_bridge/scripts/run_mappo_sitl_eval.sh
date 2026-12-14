#!/usr/bin/env bash
# Multi-episode MAPPO SITL evaluation.
# Restarts the full multi-SITL stack each episode and parses EPISODE END lines.
#
#   bash ros2_bridge/scripts/run_mappo_sitl_eval.sh --episodes 5
#   bash ros2_bridge/scripts/run_mappo_sitl_eval.sh --episodes 10 --with-qgc
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CP="$REPO_ROOT/configurable-pursuit"
LAUNCH="$CP/ros2_bridge/scripts/run_multi_sitl_all.sh"
LOG_DIR="${SAGE_MULTI_LOG:-$HOME/sage-runs/multi-sitl}"
OUT_DIR="${SAGE_EVAL_OUT:-$HOME/sage-runs/mappo-sitl-eval}"
EPISODES=5
WITH_QGC=0
EPISODE_TIMEOUT_S=150

for arg in "$@"; do
  case "$arg" in
    --episodes=*) EPISODES="${arg#*=}" ;;
    --episodes) shift_next=episodes ;;
    --with-qgc) WITH_QGC=1 ;;
    --timeout=*) EPISODE_TIMEOUT_S="${arg#*=}" ;;
    --help|-h)
      echo "usage: $0 [--episodes N] [--with-qgc] [--timeout=SEC]"
      exit 0
      ;;
  esac
done
# handle "--episodes 5"
args=("$@")
for i in "${!args[@]}"; do
  if [[ "${args[$i]}" == "--episodes" && -n "${args[$((i+1))]:-}" ]]; then
    EPISODES="${args[$((i+1))]}"
  fi
done

mkdir -p "$OUT_DIR"
JSONL="$OUT_DIR/episodes.jsonl"
SUMMARY="$OUT_DIR/summary.json"
: >"$JSONL"

echo "[mappo-eval] episodes=$EPISODES out=$OUT_DIR"
export DISPLAY="${DISPLAY:-:1}"
export PYTHONPATH="$CP:${PYTHONPATH:-}"

outcome_name() {
  case "$1" in
    1) echo captured ;;
    2) echo evader_static_collision ;;
    3) echo evader_dynamic_collision ;;
    4) echo evader_boundary ;;
    5) echo evader_physical_failure ;;
    6) echo evader_goal ;;
    7) echo timeout ;;
    8) echo all_pursuers_crashed ;;
    *) echo unknown_$1 ;;
  esac
}

for ep in $(seq 1 "$EPISODES"); do
  echo "[mappo-eval] === episode $ep / $EPISODES ==="
  bash "$LAUNCH" --stop >/dev/null 2>&1 || true
  sleep 2
  EXTRA=()
  [[ "$WITH_QGC" == "1" && "$ep" == "1" ]] && EXTRA+=(--with-qgc)
  bash "$LAUNCH" "${EXTRA[@]}"
  # Wait for EPISODE END in offboard log
  end_line=""
  for _ in $(seq 1 "$EPISODE_TIMEOUT_S"); do
    if end_line=$(rg -N 'EPISODE END reason=' "$LOG_DIR/offboard.log" 2>/dev/null | tail -1); then
      if [[ -n "$end_line" ]]; then
        break
      fi
    fi
    sleep 1
  done
  if [[ -z "$end_line" ]]; then
    echo "{\"episode\":$ep,\"outcome\":-1,\"reason\":\"watchdog_timeout\",\"raw\":\"\"}" >>"$JSONL"
    echo "[mappo-eval] episode $ep WATCHDOG (no EPISODE END in ${EPISODE_TIMEOUT_S}s)"
    continue
  fi
  # Parse: reason=captured outcome=1 active=[True, False, True] capture_id=2
  reason=$(echo "$end_line" | sed -n 's/.*reason=\([^ ]*\).*/\1/p')
  outcome=$(echo "$end_line" | sed -n 's/.*outcome=\([0-9-]*\).*/\1/p')
  capture_id=$(echo "$end_line" | sed -n 's/.*capture_id=\([0-9-]*\).*/\1/p')
  active=$(echo "$end_line" | sed -n 's/.*active=\(\[[^]]*\]\).*/\1/p')
  python3 - <<PY >>"$JSONL"
import json
print(json.dumps({
  "episode": $ep,
  "outcome": int("$outcome" or -1),
  "reason": "$reason",
  "capture_id": int("$capture_id" or -1),
  "active": "$active",
  "raw": """$end_line""".strip(),
}, ensure_ascii=False))
PY
  echo "[mappo-eval] episode $ep → $reason (outcome=$outcome)"
done

bash "$LAUNCH" --stop >/dev/null 2>&1 || true

python3 - <<PY
import json, collections
from pathlib import Path
rows = [json.loads(l) for l in Path("$JSONL").read_text().splitlines() if l.strip()]
counts = collections.Counter(r.get("reason", "unknown") for r in rows)
n = len(rows) or 1
summary = {
  "episodes": len(rows),
  "counts": dict(counts),
  "capture_rate": counts.get("captured", 0) / n,
  "timeout_rate": counts.get("timeout", 0) / n,
  "all_pursuers_crashed_rate": counts.get("all_pursuers_crashed", 0) / n,
  "evader_goal_rate": counts.get("evader_goal", 0) / n,
  "watchdog_rate": counts.get("watchdog_timeout", 0) / n,
  "jsonl": "$JSONL",
}
Path("$SUMMARY").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

echo "[mappo-eval] done → $SUMMARY"
