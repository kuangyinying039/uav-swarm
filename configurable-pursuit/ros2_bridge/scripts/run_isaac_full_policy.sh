#!/usr/bin/env bash
# Run the full SAGE policy stack in Isaac Sim: 3 pursuers + 1 evader + cylinder/disk obstacles.
# This is the primary path for "complete strategy + simulation" (not Gazebo multi-SITL).
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO="$(cd "$ROOT/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source ./activate.sh

# Prefer repo results/ when writable; else $HOME/sage-runs (kyy often lacks write on results/).
DEFAULT_OUT="$REPO/results/isaac-full-policy-smoke"
if mkdir -p "$DEFAULT_OUT" 2>/dev/null; then
  rmdir "$DEFAULT_OUT" 2>/dev/null || true
  OUT="${SAGE_ISAAC_OUT:-$DEFAULT_OUT}"
else
  OUT="${SAGE_ISAAC_OUT:-$HOME/sage-runs/isaac-full-policy-smoke}"
fi
CKPT="${SAGE_CHECKPOINT:-$REPO/results/mappo-bc-rl/mappo_eval.pt}"
EPISODES="${SAGE_EPISODES:-2}"
SEED="${SAGE_SEED:-4000000}"

mkdir -p "$(dirname "$OUT")"
echo "[isaac-full] checkpoint=$CKPT"
echo "[isaac-full] output=$OUT episodes=$EPISODES"

# Prefer the existing final eval entry when checkpoint is present; otherwise short env check.
if [[ -f "$CKPT" ]]; then
  # env-width must divide episodes; keep smoke small.
  python -u -m parallel.examples.final_all_algo_eval \
    --episodes "$EPISODES" \
    --env-width 2 \
    --seed "$SEED" \
    --methods mappo \
    --levels medium \
    --mappo-checkpoint "$CKPT" \
    --output "$OUT"
else
  echo "[isaac-full] WARN: missing $CKPT — running physics check only" >&2
  python -m parallel.examples.run --mode check --num-envs 4 --steps 12 --output "${OUT}-check"
fi

echo "[isaac-full] done — inspect $OUT"
