#!/usr/bin/env bash
# Term-v2 eval for BC-ORCA only (fills the missing row in the term-v2 main table).
# Waits until MAPPO multiseed train is not holding the GPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
CP="$ROOT/configurable-pursuit"
OUT="$ROOT/results/final-bc-orca-term-v2-200"
BC="$ROOT/results/bc-orca-300/bc_orca.pt"
LOG="$ROOT/results/bc-orca-term-v2-eval.log"
GPU_FREE_MIB="${GPU_FREE_MIB:-12000}"
WAIT_POLL_SEC="${WAIT_POLL_SEC:-120}"

mkdir -p "$ROOT/results"
exec > >(tee -a "$LOG") 2>&1

[[ -f "$BC" ]] || { echo "missing $BC"; exit 1; }

echo "[bc-eval $(date -Iseconds)] waiting: no mappo train + free_mem>=${GPU_FREE_MIB}MiB"
while true; do
  if pgrep -f "parallel.training.mappo" >/dev/null 2>&1; then
    echo "[bc-eval $(date -Iseconds)] mappo still training; sleep ${WAIT_POLL_SEC}s"
    sleep "$WAIT_POLL_SEC"
    continue
  fi
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  echo "[bc-eval $(date -Iseconds)] gpu free=${free}MiB"
  if [[ "${free:-0}" -ge "$GPU_FREE_MIB" ]]; then
    break
  fi
  sleep "$WAIT_POLL_SEC"
done

cd "$CP"
set +u
# shellcheck disable=SC1091
source ./activate.sh
set -u

if [[ -f "$OUT/summary.json" ]]; then
  python - "$OUT/summary.json" <<'PY' && {
import json, sys
d=json.load(open(sys.argv[1]))
ok=all("bc_orca" in d.get("levels",{}).get(lv,{}).get("methods",{}) for lv in ("medium","hard","severe"))
raise SystemExit(0 if ok else 1)
PY
    echo "[bc-eval $(date -Iseconds)] SKIP already complete: $OUT"
    exit 0
  }
fi

rm -rf "$OUT"
echo "[bc-eval $(date -Iseconds)] START bc_orca term-v2 → $OUT"
python -u -m parallel.examples.final_all_algo_eval \
  --episodes 200 --env-width 100 --seed 4000000 \
  --levels medium hard severe \
  --methods bc_orca \
  --bc-checkpoint "$BC" \
  --output "$OUT"
echo "[bc-eval $(date -Iseconds)] DONE → $OUT/summary.json"

# Merge classical + rl + bc into one readable table
python - "$ROOT/results" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])

def rates(path):
    d = json.loads(Path(path).read_text())
    out = {}
    for lv in ("medium", "hard", "severe"):
        for name, m in d["levels"][lv]["methods"].items():
            out.setdefault(name, {})[lv] = float(m["capture_rate"])
    return out

merged = {}
for path in (
    root / "final-classical-term-v2-200" / "summary.json",
    root / "final-rl-term-v2-200" / "summary.json",
    root / "final-bc-orca-term-v2-200" / "summary.json",
):
    if path.is_file():
        merged.update(rates(path))

order = ["apf", "frpn", "orca", "cbf", "mpc", "bc_orca", "mappo", "matd3"]
lines = [
    "# Term-v2 总表（拼合）",
    "",
    "- classical: `final-classical-term-v2-200`",
    "- bc_orca: `final-bc-orca-term-v2-200`",
    "- mappo/matd3: `final-rl-term-v2-200`",
    "",
    "| method | medium | hard | severe | avg |",
    "| --- | ---: | ---: | ---: | ---: |",
]
for name in order:
    if name not in merged:
        lines.append(f"| {name} | — | — | — | — |")
        continue
    r = merged[name]
    avg = (r["medium"] + r["hard"] + r["severe"]) / 3
    lines.append(
        f"| {name} | {r['medium']:.3f} | {r['hard']:.3f} | {r['severe']:.3f} | {avg:.3f} |"
    )
out = root / "final-term-v2-merged"
out.mkdir(exist_ok=True)
(out / "table.md").write_text("\n".join(lines) + "\n")
(out / "summary.json").write_text(json.dumps({"methods": merged}, indent=2))
print("\n".join(lines))
print(f"wrote {out / 'table.md'}")
PY
