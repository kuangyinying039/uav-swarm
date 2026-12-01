#!/usr/bin/env bash
# Wait for the in-flight ORCA rebuild queue to finish, then run APF teacher compare.
# Used because the already-running bash may not pick up a mid-flight script append.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/results/teacher-apf-compare-queue.log"
LOCK="$ROOT/results/.wait-teacher-apf.lock"
mkdir -p "$ROOT/results"

if ! mkdir "$LOCK" 2>/dev/null; then
  if [[ -f "$LOCK/pid" ]] && kill -0 "$(cat "$LOCK/pid")" 2>/dev/null; then
    echo "[wait-apf $(date -Iseconds)] skip: waiter already running" | tee -a "$LOG"
    exit 0
  fi
  rm -rf "$LOCK"
  mkdir "$LOCK"
fi
echo $$ >"$LOCK/pid"
trap 'rm -rf "$LOCK" 2>/dev/null || true' EXIT

echo "[wait-apf $(date -Iseconds)] waiting for queue_mappo_ablations.sh to exit" | tee -a "$LOG"
while pgrep -f "$ROOT/queue_mappo_ablations.sh" >/dev/null 2>&1; do
  sleep 60
done
# Also wait out any leftover ORCA-pipeline trainers (not APF).
while pgrep -f "parallel.training.(mappo|matd3)" >/dev/null 2>&1; do
  # If an APF job already started elsewhere, don't block forever on it.
  if pgrep -f "$ROOT/queue_teacher_apf_compare.sh" >/dev/null 2>&1; then
    echo "[wait-apf $(date -Iseconds)] teacher-apf queue already running; exit" | tee -a "$LOG"
    exit 0
  fi
  sleep 60
done

echo "[wait-apf $(date -Iseconds)] starting queue_teacher_apf_compare.sh" | tee -a "$LOG"
exec "$ROOT/queue_teacher_apf_compare.sh"
