#!/usr/bin/env bash
# Multi-seed MAPPO retrain from frozen ORCA-BC (no BC recollect).
# Does NOT overwrite results/mappo-bc-rl (seed 41 baseline).
# After each seed: term-v2 MAPPO-only 200×3 eval, then a compare table.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
CP="$ROOT/configurable-pursuit"
RESULTS="$ROOT/results"
BC_HETERO="$RESULTS/bc-orca-300/bc_orca.pt"
LOG="$RESULTS/mappo-multiseed-queue.log"
COMPARE="$RESULTS/mappo-multiseed-compare"
MIN_STEPS=4900000
# New seeds only; seed 41 remains the existing mappo-bc-rl baseline.
SEEDS=(42 43 44)
GPU_FREE_MIB="${GPU_FREE_MIB:-8000}"
WAIT_POLL_SEC="${WAIT_POLL_SEC:-120}"

mkdir -p "$RESULTS"
exec > >(tee -a "$LOG") 2>&1

cd "$CP"
set +u
# shellcheck disable=SC1091
source ./activate.sh
set -u

[[ -f "$BC_HETERO" ]] || { echo "missing $BC_HETERO"; exit 1; }

echo "[multiseed $(date -Iseconds)] start seeds=${SEEDS[*]} bc=$BC_HETERO"

wait_for_gpu() {
  echo "[multiseed $(date -Iseconds)] waiting for GPU free_mem>=${GPU_FREE_MIB}MiB"
  while true; do
    local free used apps
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
    echo "[multiseed $(date -Iseconds)] gpu free=${free}MiB used=${used}MiB apps=${apps}"
    if [[ "${free:-0}" -ge "$GPU_FREE_MIB" ]]; then
      echo "[multiseed $(date -Iseconds)] GPU ready"
      return 0
    fi
    sleep "$WAIT_POLL_SEC"
  done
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

eval_complete() {
  local summary="$1"
  [[ -f "$summary" ]] || return 1
  python - "$summary" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
levels = d.get("levels", {})
for level in ("medium", "hard", "severe"):
    methods = levels.get(level, {}).get("methods", {})
    if "mappo" not in methods:
        raise SystemExit(1)
raise SystemExit(0)
PY
}

run_py() {
  local label="$1"; shift
  echo "[multiseed $(date -Iseconds)] START $label"
  if ! python -u "$@"; then
    echo "[multiseed $(date -Iseconds)] FAIL $label exit=$?"
    exit 1
  fi
  echo "[multiseed $(date -Iseconds)] DONE $label"
}

train_one() {
  local seed="$1"
  local out="$RESULTS/mappo-bc-rl-seed${seed}"
  local label="mappo-seed${seed}"
  if mappo_complete "$out"; then
    echo "[multiseed $(date -Iseconds)] SKIP $label (complete)"
    return 0
  fi
  wait_for_gpu
  local common=(
    -m parallel.training.mappo
    --num-envs 128
    --rl-steps 5000000
    --confirm-episodes 1024
    --final-episodes 4096
    --perception mid360
    --scene full
    --teacher none
    --ablation full
    --from-bc "$BC_HETERO"
    --seed "$seed"
  )
  if mappo_resumable "$out"; then
    echo "[multiseed $(date -Iseconds)] RESUME $label from $out/mappo.pt"
    run_py "$label" "${common[@]}" --output "$out" --resume --allow-partial-resume
  else
    rm -rf "$out"
    run_py "$label" "${common[@]}" --output "$out"
  fi
  if ! mappo_complete "$out"; then
    echo "[multiseed $(date -Iseconds)] FAIL $label incomplete under $out"
    exit 1
  fi
}

eval_one() {
  local seed="$1"
  local ckpt="$RESULTS/mappo-bc-rl-seed${seed}/mappo_eval.pt"
  local out="$RESULTS/mappo-seed${seed}-eval-term-v2-200"
  local label="eval-seed${seed}"
  [[ -f "$ckpt" ]] || { echo "missing $ckpt"; exit 1; }
  if eval_complete "$out/summary.json"; then
    echo "[multiseed $(date -Iseconds)] SKIP $label (complete)"
    return 0
  fi
  wait_for_gpu
  rm -rf "$out"
  run_py "$label" \
    -m parallel.examples.final_all_algo_eval \
    --episodes 200 --env-width 100 --seed 4000000 \
    --levels medium hard severe \
    --methods mappo \
    --mappo-checkpoint "$ckpt" \
    --output "$out"
  if ! eval_complete "$out/summary.json"; then
    echo "[multiseed $(date -Iseconds)] FAIL $label incomplete"
    exit 1
  fi
}

write_compare() {
  mkdir -p "$COMPARE"
  python - "$RESULTS" "$COMPARE" "${SEEDS[@]}" <<'PY'
import json, sys
from pathlib import Path

results = Path(sys.argv[1])
out = Path(sys.argv[2])
seeds = [int(x) for x in sys.argv[3:]]

rows = []

def add(label, summary_path, ckpt):
    if not summary_path.is_file():
        return
    d = json.loads(summary_path.read_text())
    rates = []
    goals = []
    for level in ("medium", "hard", "severe"):
        m = d["levels"][level]["methods"]["mappo"]
        rates.append(float(m["capture_rate"]))
        goals.append(float(m.get("goal_rate") or 0.0))
    rows.append({
        "label": label,
        "checkpoint": str(ckpt) if ckpt else "",
        "medium": rates[0],
        "hard": rates[1],
        "severe": rates[2],
        "avg": sum(rates) / 3.0,
        "goal_avg": sum(goals) / 3.0,
    })

# Existing seed-41 baseline (prefer term-v2 RL table if present).
baseline = results / "final-rl-term-v2-200" / "summary.json"
if baseline.is_file():
    add("seed41-baseline(final-rl-term-v2)", baseline, results / "mappo-bc-rl" / "mappo_eval.pt")
else:
    add("seed41-baseline(final-all-algo-200)", results / "final-all-algo-200" / "summary.json", results / "mappo-bc-rl" / "mappo_eval.pt")

for seed in seeds:
    add(
        f"seed{seed}",
        results / f"mappo-seed{seed}-eval-term-v2-200" / "summary.json",
        results / f"mappo-bc-rl-seed{seed}" / "mappo_eval.pt",
    )

# Paper pre-rebuild reference (old weights lost; numbers only).
rows.append({
    "label": "paper-pre-rebuild(ref-only)",
    "checkpoint": "(weights overwritten)",
    "medium": 0.795,
    "hard": 0.830,
    "severe": 0.805,
    "avg": 0.810,
    "goal_avg": None,
})

(out / "summary.json").write_text(json.dumps({"rows": rows}, indent=2))
lines = [
    "# MAPPO multi-seed compare (term-v2, 200×3, seed_start=4000000)",
    "",
    "| label | medium | hard | severe | avg | goal_avg |",
    "| --- | ---: | ---: | ---: | ---: | ---: |",
]
best = None
for r in rows:
    paper = r["label"].startswith("paper-")
    g = "—" if paper or r.get("goal_avg") is None else f"{r['goal_avg']:.3f}"
    if not paper and (best is None or r["avg"] > best["avg"]):
        best = r
    lines.append(
        f"| {r['label']} | {r['medium']:.3f} | {r['hard']:.3f} | {r['severe']:.3f} | {r['avg']:.3f} | {g} |"
    )
lines.append("")
if best is not None:
    lines.append(f"Best trainable row: **{best['label']}** avg={best['avg']:.3f}")
    lines.append(f"Checkpoint: `{best['checkpoint']}`")
(out / "table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
}

for seed in "${SEEDS[@]}"; do
  train_one "$seed"
  eval_one "$seed"
done

write_compare
echo "[multiseed $(date -Iseconds)] all seeds finished; compare at $COMPARE/table.md"
