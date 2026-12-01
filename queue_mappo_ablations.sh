#!/usr/bin/env bash
# Rebuild wiped RL weights + MAPPO module ablations + unified final eval.
# Power-fail safe: incomplete runs resume from mappo.pt / matd3.pt instead of wiping.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
CP="$ROOT/configurable-pursuit"
RESULTS="$ROOT/results"
BC_HETERO="$RESULTS/bc-orca-300/bc_orca.pt"
BC_FLAT="$RESULTS/bc-orca-flat-300/bc_orca.pt"
MAPPO_OUT="$RESULTS/mappo-bc-rl"
MATD3_OUT="$RESULTS/matd3-bc-rl"
LOG="$RESULTS/mappo-ablation-queue.log"
MIN_STEPS=4900000
mkdir -p "$RESULTS"
exec > >(tee -a "$LOG") 2>&1

cd "$CP"
set +u
# shellcheck disable=SC1091
source ./activate.sh
set -u

run_py() {
  local label="$1"; shift
  echo "[queue $(date -Iseconds)] START $label"
  if ! python -u "$@"; then
    echo "[queue $(date -Iseconds)] FAIL $label exit=$?"
    exit 1
  fi
  echo "[queue $(date -Iseconds)] DONE $label"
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

safety_eval_complete() {
  local summary="$RESULTS/mappo-safety-ablate-eval-200/summary.json"
  [[ -f "$summary" ]] || return 1
  python - "$summary" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
methods = d.get("levels", {}).get("severe", {}).get("methods", {})
sys.exit(0 if "full" in methods and "full_safety_off" in methods else 1)
PY
}

ablation_eval_complete() {
  local summary="$RESULTS/mappo-ablation-eval-200/summary.json"
  [[ -f "$summary" ]] || return 1
  python - "$summary" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
methods = d.get("levels", {}).get("severe", {}).get("methods", {})
need = ("full", "pure", "no_hetero", "no_bc", "no_epn", "no_aeg", "no_safety", "full_safety_off")
sys.exit(0 if all(name in methods for name in need) else 1)
PY
}

final_eval_complete() {
  local summary="$RESULTS/final-all-algo-200/summary.json"
  [[ -f "$summary" ]] || return 1
  # Rebuild marker: summary must post-date current MAPPO/MATD3 eval ckpts.
  python - "$summary" "$MAPPO_OUT/mappo_eval.pt" "$MATD3_OUT/matd3_eval.pt" <<'PY'
import json, sys
from pathlib import Path
summary = Path(sys.argv[1])
mappo = Path(sys.argv[2]); matd3 = Path(sys.argv[3])
if not mappo.is_file() or not matd3.is_file():
    raise SystemExit(1)
d = json.load(open(summary))
methods = d.get("levels", {}).get("severe", {}).get("methods", {})
if "mappo" not in methods or "matd3" not in methods:
    raise SystemExit(1)
# Old tables must not satisfy a freshly rebuilt MATD3/MAPPO.
st = summary.stat().st_mtime
if st < mappo.stat().st_mtime or st < matd3.stat().st_mtime:
    raise SystemExit(1)
raise SystemExit(0)
PY
}

run_mappo() {
  local label="$1"; shift
  local out="$1"; shift
  if mappo_complete "$out"; then
    echo "[queue $(date -Iseconds)] SKIP $label (mappo complete)"
    return 0
  fi
  if mappo_resumable "$out"; then
    echo "[queue $(date -Iseconds)] RESUME $label from $out/mappo.pt"
    run_py "$label" "$@" --output "$out" --resume --allow-partial-resume
  else
    rm -rf "$out"
    run_py "$label" "$@" --output "$out"
  fi
  if ! mappo_complete "$out"; then
    echo "[queue $(date -Iseconds)] FAIL $label incomplete under $out"
    exit 1
  fi
}

MAPPO_COMMON=(
  -m parallel.training.mappo
  --num-envs 128
  --rl-steps 5000000
  --confirm-episodes 1024
  --final-episodes 4096
  --perception mid360
  --scene full
  --teacher none
  --seed 41
)

# Ablations keep a lighter final eval budget; training steps stay 5M.
ABLATION_COMMON=(
  -m parallel.training.mappo
  --num-envs 128
  --rl-steps 5000000
  --confirm-episodes 1024
  --final-episodes 1024
  --perception mid360
  --scene full
  --teacher none
  --seed 41
)

[[ -f "$BC_HETERO" ]] || { echo "missing $BC_HETERO"; exit 1; }

echo "[queue $(date -Iseconds)] full RL rebuild: MAPPO + MATD3 + MAPPO ablations + final eval"

# 1) Full MAPPO (reference)
run_mappo full-mappo "$MAPPO_OUT" \
  "${MAPPO_COMMON[@]}" --ablation full --from-bc "$BC_HETERO"

# 2) Safety-layer analysis on frozen full MAPPO
if ! safety_eval_complete; then
  rm -rf "$RESULTS/mappo-safety-ablate-eval-200"
  run_py safety-eval \
    -m parallel.examples.mappo_ablation_eval \
    --episodes 200 --env-width 100 --seed 4000000 \
    --variants full --include-full-safety-off \
    --output "$RESULTS/mappo-safety-ablate-eval-200"
  if ! safety_eval_complete; then
    echo "[queue $(date -Iseconds)] FAIL safety-eval incomplete"
    exit 1
  fi
else
  echo "[queue $(date -Iseconds)] SKIP safety-eval"
fi

# 3) Flat BC for no_hetero
if [[ ! -f "$BC_FLAT" ]]; then
  rm -rf "$RESULTS/bc-orca-flat-300"
  run_py bc-flat \
    -m parallel.examples.bc_orca \
    --encoder flat \
    --output "$RESULTS/bc-orca-flat-300" \
    --seed 1000 \
    --episodes 100
fi
[[ -f "$BC_FLAT" ]] || { echo "missing $BC_FLAT after bc-flat"; exit 1; }

# 4) MAPPO leave-one-out / pure ablations
run_mappo no-epn "$RESULTS/mappo-ablate-no-epn" \
  "${ABLATION_COMMON[@]}" --ablation no_epn --from-bc "$BC_HETERO"

run_mappo no-aeg "$RESULTS/mappo-ablate-no-aeg" \
  "${ABLATION_COMMON[@]}" --ablation no_aeg --from-bc "$BC_HETERO"

run_mappo no-bc "$RESULTS/mappo-ablate-no-bc" \
  "${ABLATION_COMMON[@]}" --ablation no_bc

run_mappo pure "$RESULTS/mappo-ablate-pure" \
  "${ABLATION_COMMON[@]}" --ablation pure

run_mappo no-hetero "$RESULTS/mappo-ablate-no-hetero" \
  "${ABLATION_COMMON[@]}" --ablation no_hetero --from-bc "$BC_FLAT"

run_mappo no-safety "$RESULTS/mappo-ablate-no-safety" \
  "${ABLATION_COMMON[@]}" --ablation no_safety --from-bc "$BC_HETERO"

# 5) Unified MAPPO ablation table
if ! ablation_eval_complete; then
  rm -rf "$RESULTS/mappo-ablation-eval-200"
  run_py ablation-eval \
    -m parallel.examples.mappo_ablation_eval \
    --episodes 200 --env-width 100 --seed 4000000 \
    --include-full-safety-off \
    --output "$RESULTS/mappo-ablation-eval-200"
  if ! ablation_eval_complete; then
    echo "[queue $(date -Iseconds)] FAIL ablation-eval incomplete"
    exit 1
  fi
else
  echo "[queue $(date -Iseconds)] SKIP ablation-eval"
fi

# 6) Full MATD3 (same BC → RL protocol as the wiped run)
if matd3_complete "$MATD3_OUT"; then
  echo "[queue $(date -Iseconds)] SKIP matd3 (complete)"
elif matd3_resumable "$MATD3_OUT"; then
  echo "[queue $(date -Iseconds)] RESUME matd3 from $MATD3_OUT/matd3.pt"
  run_py matd3 \
    -m parallel.training.matd3 \
    --num-envs 128 \
    --rl-steps 5000000 \
    --confirm-episodes 1024 \
    --final-episodes 4096 \
    --perception mid360 \
    --scene full \
    --teacher none \
    --from-bc "$BC_HETERO" \
    --seed 41 \
    --output "$MATD3_OUT" \
    --resume --allow-partial-resume
  if ! matd3_complete "$MATD3_OUT"; then
    echo "[queue $(date -Iseconds)] FAIL matd3 incomplete under $MATD3_OUT"
    exit 1
  fi
else
  rm -rf "$MATD3_OUT"
  run_py matd3 \
    -m parallel.training.matd3 \
    --num-envs 128 \
    --rl-steps 5000000 \
    --confirm-episodes 1024 \
    --final-episodes 4096 \
    --perception mid360 \
    --scene full \
    --teacher none \
    --from-bc "$BC_HETERO" \
    --seed 41 \
    --output "$MATD3_OUT"
  if ! matd3_complete "$MATD3_OUT"; then
    echo "[queue $(date -Iseconds)] FAIL matd3 incomplete under $MATD3_OUT"
    exit 1
  fi
fi

# 7) Re-run 8×3×200 final table on rebuilt MAPPO/MATD3 weights
if final_eval_complete; then
  echo "[queue $(date -Iseconds)] SKIP final-all-algo-eval"
else
  if [[ -d "$RESULTS/final-all-algo-200" && ! -d "$RESULTS/final-all-algo-200-pre-wipe" ]]; then
    cp -a "$RESULTS/final-all-algo-200" "$RESULTS/final-all-algo-200-pre-wipe"
    echo "[queue $(date -Iseconds)] archived previous final table to final-all-algo-200-pre-wipe"
  fi
  rm -rf "$RESULTS/final-all-algo-200"
  run_py final-all-algo-eval \
    -m parallel.examples.final_all_algo_eval \
    --episodes 200 --env-width 100 --seed 4000000 \
    --levels medium hard severe \
    --mappo-checkpoint "$MAPPO_OUT/mappo_eval.pt" \
    --matd3-checkpoint "$MATD3_OUT/matd3_eval.pt" \
    --bc-checkpoint "$BC_HETERO" \
    --output "$RESULTS/final-all-algo-200"
  if ! final_eval_complete; then
    echo "[queue $(date -Iseconds)] FAIL final-all-algo-eval incomplete"
    exit 1
  fi
fi

echo "[queue $(date -Iseconds)] all RL rebuild + ablation jobs finished"

# 8) ORCA vs APF teacher comparison (BC → MAPPO/MATD3 + side-by-side eval)
echo "[queue $(date -Iseconds)] chaining APF-teacher compare queue"
exec "$ROOT/queue_teacher_apf_compare.sh"
