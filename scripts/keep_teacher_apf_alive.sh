#!/usr/bin/env bash
# Watchdog: if the APF-teacher queue / MATD3-APF train is incomplete and nothing
# is running, restart queue_teacher_apf_compare.sh (which now self-retries).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$ROOT/results"
LOG="$RESULTS/keep-teacher-apf-alive.log"
QUEUE="$ROOT/queue_teacher_apf_compare.sh"
COMPARE_SUMMARY="$RESULTS/teacher-compare-orca-vs-apf-200/summary.json"
MATD3_OUT="$RESULTS/matd3-bc-apf"
MAPPO_OUT="$RESULTS/mappo-bc-apf"
MIN_STEPS=4900000
LOCK="$RESULTS/.keep-teacher-apf-alive.lock"
mkdir -p "$RESULTS"

exec >>"$LOG" 2>&1
echo "[keep-alive $(date -Iseconds)] check"

teacher_compare_complete() {
  [[ -f "$COMPARE_SUMMARY" ]] || return 1
  python3 - "$COMPARE_SUMMARY" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
methods = d.get("levels", {}).get("severe", {}).get("methods", {})
need = ("orca", "apf", "bc_orca", "bc_apf", "mappo", "mappo_apf", "matd3", "matd3_apf")
sys.exit(0 if all(name in methods for name in need) else 1)
PY
}

hist_steps_ok() {
  local hist="$1"
  [[ -f "$hist" ]] || return 1
  python3 - "$hist" "$MIN_STEPS" <<'PY'
import json, sys
hist = json.load(open(sys.argv[1]))
need = int(sys.argv[2])
if not hist:
    raise SystemExit(1)
steps = int(hist[-1].get("env_steps") or 0)
raise SystemExit(0 if steps >= need else 1)
PY
}

pipeline_complete() {
  [[ -f "$MAPPO_OUT/mappo_eval.pt" ]] && hist_steps_ok "$MAPPO_OUT/history.json" \
    && [[ -f "$MATD3_OUT/matd3_eval.pt" ]] && hist_steps_ok "$MATD3_OUT/history.json" \
    && teacher_compare_complete
}

if pipeline_complete; then
  echo "[keep-alive $(date -Iseconds)] pipeline complete; nothing to do"
  exit 0
fi

if pgrep -f "$ROOT/queue_teacher_apf_compare.sh" >/dev/null 2>&1; then
  echo "[keep-alive $(date -Iseconds)] skip: queue already running"
  exit 0
fi
if pgrep -f "parallel.training.matd3" >/dev/null 2>&1; then
  echo "[keep-alive $(date -Iseconds)] skip: matd3 train already running"
  exit 0
fi
if pgrep -f "parallel.training.mappo" >/dev/null 2>&1; then
  echo "[keep-alive $(date -Iseconds)] skip: mappo train already running"
  exit 0
fi
if pgrep -f "parallel.examples.final_all_algo_eval" >/dev/null 2>&1; then
  echo "[keep-alive $(date -Iseconds)] skip: final eval already running"
  exit 0
fi

if ! mkdir "$LOCK" 2>/dev/null; then
  echo "[keep-alive $(date -Iseconds)] skip: lock held"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT
echo $$ >"$LOCK/pid"

chmod +x "$QUEUE" || true
echo "[keep-alive $(date -Iseconds)] starting $QUEUE"
# Detach so the systemd oneshot can finish; queue keeps running under nohup.
nohup bash "$QUEUE" >>"$RESULTS/teacher-apf-compare-queue.log" 2>&1 &
echo "[keep-alive $(date -Iseconds)] launched pid=$!"
