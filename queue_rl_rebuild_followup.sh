#!/usr/bin/env bash
# Wait for the in-flight ablation queue (old script body), then re-enter the
# updated queue script so MATD3 + final eval and any incomplete tails run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOG="$ROOT/results/mappo-ablation-queue.log"
mkdir -p "$ROOT/results"

echo "[followup $(date -Iseconds)] waiting for mappo-ablation-queue.service to finish" | tee -a "$LOG"

# The active unit is this rebuild's parent when launched via systemd after stop;
# if an older unit is still running, wait for it.
while systemctl --user is-active --quiet mappo-ablation-queue.service 2>/dev/null; do
  # If we ourselves are that unit, break and just run the script.
  if [[ "${INVOCATION_ID:-}" != "" ]]; then
    # When launched as a different unit name, keep waiting.
    :
  fi
  sleep 30
done

echo "[followup $(date -Iseconds)] starting updated full rebuild queue" | tee -a "$LOG"
exec "$ROOT/queue_mappo_ablations.sh"
