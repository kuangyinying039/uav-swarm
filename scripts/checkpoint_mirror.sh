#!/usr/bin/env bash
# Mirror live training checkpoints with fsync so a hard power cut mid-write
# is less likely to leave a truncated *.pt. Does not stop the trainer.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$ROOT/results"
LOG="$RESULTS/checkpoint-mirror.log"
mkdir -p "$RESULTS"

mirror_one() {
  local src="$1"
  local dst="$2"
  [[ -f "$src" ]] || return 0
  # Skip if mirror already newer/same size and mtime.
  if [[ -f "$dst" ]]; then
    local s_sz d_sz
    s_sz=$(stat -c%s "$src" 2>/dev/null || echo 0)
    d_sz=$(stat -c%s "$dst" 2>/dev/null || echo 0)
    if [[ "$s_sz" == "$d_sz" ]] && [[ ! "$src" -nt "$dst" ]]; then
      return 0
    fi
  fi
  local tmp="${dst}.tmp.$$"
  cp -a -- "$src" "$tmp"
  # Flush file data then rename; also sync history sibling if present.
  python3 - "$tmp" "$dst" <<'PY'
import os, sys
tmp, dst = sys.argv[1], sys.argv[2]
fd = os.open(tmp, os.O_RDONLY)
try:
    os.fsync(fd)
finally:
    os.close(fd)
os.replace(tmp, dst)
try:
    dfd = os.open(os.path.dirname(dst) or ".", os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
except OSError:
    pass
PY
  echo "[mirror $(date -Iseconds)] synced $src -> $dst"
}

echo "[mirror $(date -Iseconds)] start"

# Prefer the live no_safety / any incomplete train dirs that still lack eval ckpt.
shopt -s nullglob
for hist in "$RESULTS"/mappo-*/history.json "$RESULTS"/matd3-*/history.json "$RESULTS"/mappo-bc-rl/history.json "$RESULTS"/matd3-bc-rl/history.json; do
  dir=$(dirname "$hist")
  base=$(basename "$dir")
  if [[ -f "$dir/mappo_eval.pt" || -f "$dir/matd3_eval.pt" ]]; then
    continue
  fi
  if [[ -f "$dir/mappo.pt" ]]; then
    mirror_one "$dir/mappo.pt" "$dir/mappo.pt.mirror"
    mirror_one "$dir/history.json" "$dir/history.json.mirror"
  fi
  if [[ -f "$dir/matd3.pt" ]]; then
    mirror_one "$dir/matd3.pt" "$dir/matd3.pt.mirror"
    mirror_one "$dir/history.json" "$dir/history.json.mirror"
  fi
done

# Sync filesystem so buffered writes hit disk before power loss.
sync
echo "[mirror $(date -Iseconds)] done" | tee -a "$LOG"
