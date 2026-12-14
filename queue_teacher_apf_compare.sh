#!/usr/bin/env bash
# After the ORCA-teacher rebuild/final eval: train MAPPO/MATD3 from an APF BC
# teacher and run a side-by-side teacher comparison eval.
#
# Resilient to SIGTERM/143: incomplete stages are retried with --resume instead
# of aborting the whole queue.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
CP="$ROOT/configurable-pursuit"
RESULTS="$ROOT/results"
BC_ORCA="$RESULTS/bc-orca-300/bc_orca.pt"
BC_APF="$RESULTS/bc-apf-300/bc_apf.pt"
MAPPO_ORCA="$RESULTS/mappo-bc-rl"
MATD3_ORCA="$RESULTS/matd3-bc-rl"
MAPPO_APF="$RESULTS/mappo-bc-apf"
MATD3_APF="$RESULTS/matd3-bc-apf"
COMPARE_OUT="$RESULTS/teacher-compare-orca-vs-apf-200"
LOG="$RESULTS/teacher-apf-compare-queue.log"
MIN_STEPS=4900000
MAX_ATTEMPTS="${MAX_ATTEMPTS:-100}"
RETRY_SLEEP="${RETRY_SLEEP:-45}"
mkdir -p "$RESULTS"
exec > >(tee -a "$LOG") 2>&1

cd "$CP"
set +u
# shellcheck disable=SC1091
source ./activate.sh
set -u

run_py() {
  local label="$1"; shift
  echo "[teacher-apf $(date -Iseconds)] START $label"
  set +e
  python -u "$@"
  local status=$?
  set -e
  if [[ "$status" -eq 0 ]]; then
    echo "[teacher-apf $(date -Iseconds)] DONE $label"
  else
    echo "[teacher-apf $(date -Iseconds)] FAIL $label exit=$status"
  fi
  return "$status"
}

_hist_steps_ok() {
  local hist="$1"
  [[ -f "$hist" ]] || return 1
  python - "$hist" "$MIN_STEPS" <<'PY'
import json, sys
hist = json.load(open(sys.argv[1]))
need = int(sys.argv[2])
if not hist:
    raise SystemExit(1)
steps = int(hist[-1].get("env_steps") or 0)
raise SystemExit(0 if steps >= need else 1)
PY
}

mappo_complete() {
  local out="$1"
  [[ -f "$out/mappo_eval.pt" ]] && _hist_steps_ok "$out/history.json"
}

mappo_resumable() {
  local out="$1"
  [[ -f "$out/mappo.pt" ]] && [[ -f "$out/history.json" ]]
}

matd3_complete() {
  local out="$1"
  [[ -f "$out/matd3_eval.pt" ]] && _hist_steps_ok "$out/history.json"
}

matd3_resumable() {
  local out="$1"
  [[ -f "$out/matd3.pt" ]] && [[ -f "$out/history.json" ]]
}

teacher_compare_complete() {
  local summary="$COMPARE_OUT/summary.json"
  [[ -f "$summary" ]] || return 1
  python - "$summary" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
methods = d.get("levels", {}).get("severe", {}).get("methods", {})
need = ("orca", "apf", "bc_orca", "bc_apf", "mappo", "mappo_apf", "matd3", "matd3_apf")
sys.exit(0 if all(name in methods for name in need) else 1)
PY
}

run_mappo() {
  local label="$1"; shift
  local out="$1"; shift
  if mappo_complete "$out"; then
    echo "[teacher-apf $(date -Iseconds)] SKIP $label (mappo complete)"
    return 0
  fi
  local attempt=0
  local status=0
  while ! mappo_complete "$out"; do
    attempt=$((attempt + 1))
    if [[ "$attempt" -gt "$MAX_ATTEMPTS" ]]; then
      echo "[teacher-apf $(date -Iseconds)] FAIL $label exceeded $MAX_ATTEMPTS attempts"
      exit 1
    fi
    if mappo_resumable "$out"; then
      echo "[teacher-apf $(date -Iseconds)] RESUME $label attempt=$attempt from $out/mappo.pt"
      run_py "$label" "$@" --output "$out" --resume --allow-partial-resume || status=$?
    else
      rm -rf "$out"
      echo "[teacher-apf $(date -Iseconds)] FRESH $label attempt=$attempt"
      run_py "$label" "$@" --output "$out" || status=$?
    fi
    if mappo_complete "$out"; then
      return 0
    fi
    echo "[teacher-apf $(date -Iseconds)] RETRY $label exit=$status incomplete; sleep ${RETRY_SLEEP}s"
    sleep "$RETRY_SLEEP"
  done
}

run_matd3() {
  local label="$1"
  local out="$2"
  local bc="$3"
  if matd3_complete "$out"; then
    echo "[teacher-apf $(date -Iseconds)] SKIP $label (matd3 complete)"
    return 0
  fi
  local common=(
    -m parallel.training.matd3
    --num-envs 128
    --rl-steps 5000000
    --confirm-episodes 1024
    --final-episodes 4096
    --perception mid360
    --scene full
    --teacher none
    --from-bc "$bc"
    --seed 41
    --output "$out"
  )
  local attempt=0
  local status=0
  while ! matd3_complete "$out"; do
    attempt=$((attempt + 1))
    if [[ "$attempt" -gt "$MAX_ATTEMPTS" ]]; then
      echo "[teacher-apf $(date -Iseconds)] FAIL $label exceeded $MAX_ATTEMPTS attempts"
      exit 1
    fi
    if matd3_resumable "$out"; then
      echo "[teacher-apf $(date -Iseconds)] RESUME $label attempt=$attempt from $out/matd3.pt"
      run_py "$label" "${common[@]}" --resume --allow-partial-resume || status=$?
    else
      rm -rf "$out"
      echo "[teacher-apf $(date -Iseconds)] FRESH $label attempt=$attempt"
      run_py "$label" "${common[@]}" || status=$?
    fi
    if matd3_complete "$out"; then
      return 0
    fi
    echo "[teacher-apf $(date -Iseconds)] RETRY $label exit=$status incomplete; sleep ${RETRY_SLEEP}s"
    sleep "$RETRY_SLEEP"
  done
}

# Keep MAPPO args in one assignment so a mid-run edit cannot leave a bare
# "ning.mappo" (broken wrap of parallel.training.mappo) on its own line.
MAPPO_COMMON=(-m parallel.training.mappo --num-envs 128 --rl-steps 5000000 --confirm-episodes 1024 --final-episodes 4096 --perception mid360 --scene full --teacher none --seed 41 --ablation full)

[[ -f "$BC_ORCA" ]] || { echo "missing ORCA BC $BC_ORCA"; exit 1; }
[[ -f "$MAPPO_ORCA/mappo_eval.pt" ]] || { echo "missing ORCA MAPPO $MAPPO_ORCA/mappo_eval.pt"; exit 1; }
[[ -f "$MATD3_ORCA/matd3_eval.pt" ]] || { echo "missing ORCA MATD3 $MATD3_ORCA/matd3_eval.pt"; exit 1; }

echo "[teacher-apf $(date -Iseconds)] APF-teacher BC → MAPPO/MATD3 + ORCA-vs-APF compare"

# 1) APF behavior cloning (same collect/fit protocol as ORCA BC)
if [[ -f "$BC_APF" ]]; then
  echo "[teacher-apf $(date -Iseconds)] SKIP bc-apf"
else
  rm -rf "$RESULTS/bc-apf-300"
  run_py bc-apf \
    -m parallel.examples.bc_orca \
    --teacher apf \
    --encoder hetero \
    --output "$RESULTS/bc-apf-300" \
    --seed 1000 \
    --episodes 100
  [[ -f "$BC_APF" ]] || { echo "missing $BC_APF after bc-apf"; exit 1; }
fi
[[ -f "$BC_APF" ]] || { echo "missing $BC_APF after bc-apf"; exit 1; }

# 2) MAPPO / MATD3 from APF BC (same RL budget as ORCA pipeline)
run_mappo mappo-apf "$MAPPO_APF" \
  "${MAPPO_COMMON[@]}" --from-bc "$BC_APF"

run_matd3 matd3-apf "$MATD3_APF" "$BC_APF"

# 3) Side-by-side teacher comparison on the same seeds/levels
echo "[teacher-apf $(date -Iseconds)] enter teacher-compare stage"
if teacher_compare_complete; then
  echo "[teacher-apf $(date -Iseconds)] SKIP teacher-compare"
else
  attempt=0
  while ! teacher_compare_complete; do
    attempt=$((attempt + 1))
    if [[ "$attempt" -gt "$MAX_ATTEMPTS" ]]; then
      echo "[teacher-apf $(date -Iseconds)] FAIL teacher-compare exceeded $MAX_ATTEMPTS attempts"
      exit 1
    fi
    rm -rf "$COMPARE_OUT"
    status=0
    run_py teacher-compare \
      -m parallel.examples.final_all_algo_eval \
      --episodes 200 --env-width 100 --seed 4000000 \
      --levels medium hard severe \
      --methods orca apf bc_orca bc_apf mappo mappo_apf matd3 matd3_apf \
      --bc-checkpoint "$BC_ORCA" \
      --mappo-checkpoint "$MAPPO_ORCA/mappo_eval.pt" \
      --matd3-checkpoint "$MATD3_ORCA/matd3_eval.pt" \
      --bc-apf-checkpoint "$BC_APF" \
      --mappo-apf-checkpoint "$MAPPO_APF/mappo_eval.pt" \
      --matd3-apf-checkpoint "$MATD3_APF/matd3_eval.pt" \
      --output "$COMPARE_OUT" || status=$?
    if teacher_compare_complete; then
      break
    fi
    echo "[teacher-apf $(date -Iseconds)] RETRY teacher-compare exit=$status; sleep ${RETRY_SLEEP}s"
    sleep "$RETRY_SLEEP"
  done
fi

echo "[teacher-apf $(date -Iseconds)] APF teacher compare finished"
