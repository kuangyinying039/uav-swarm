#!/usr/bin/env bash
# Boot / crash recovery: continue the RL rebuild queue if anything is incomplete.
# Safe with Linger=yes user systemd. Skips when a live queue/train is already up.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/results/powerfail-autoresume.log"
QUEUE="$ROOT/queue_mappo_ablations.sh"
LOCK_DIR="$ROOT/results/.powerfail-autoresume.lock"
mkdir -p "$ROOT/results"

exec >>"$LOG" 2>&1
echo "[powerfail $(date -Iseconds)] boot/resume check"

# Avoid stacking another queue on top of a healthy run.
if pgrep -f "$ROOT/queue_mappo_ablations.sh" >/dev/null 2>&1; then
  echo "[powerfail $(date -Iseconds)] skip: queue already running"
  exit 0
fi
if pgrep -f "parallel.training.mappo" >/dev/null 2>&1; then
  echo "[powerfail $(date -Iseconds)] skip: mappo train already running"
  exit 0
fi
if pgrep -f "parallel.training.matd3" >/dev/null 2>&1; then
  echo "[powerfail $(date -Iseconds)] skip: matd3 train already running"
  exit 0
fi

# Directory lock so two boot units cannot race. Drop stale locks (reboot / killed run).
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  stale=0
  if [[ -f "$LOCK_DIR/pid" ]]; then
    old_pid=$(cat "$LOCK_DIR/pid" 2>/dev/null || true)
    if [[ -n "${old_pid:-}" ]] && ! kill -0 "$old_pid" 2>/dev/null; then
      stale=1
    fi
  else
    # Empty leftover from a hard power cut before pid was written.
    stale=1
  fi
  if [[ "$stale" -eq 1 ]]; then
    echo "[powerfail $(date -Iseconds)] clearing stale lock"
    rm -rf "$LOCK_DIR"
    mkdir "$LOCK_DIR"
  else
    echo "[powerfail $(date -Iseconds)] skip: lock held by live process"
    exit 0
  fi
fi
echo $$ >"$LOCK_DIR/pid"
trap 'rm -rf "$LOCK_DIR" 2>/dev/null || true' EXIT

# Give GPU / NFS / disk a moment after hard power-on.
sleep 20

if [[ ! -x "$QUEUE" ]]; then
  chmod +x "$QUEUE" || true
fi

echo "[powerfail $(date -Iseconds)] starting $QUEUE"
# Do not exec: keep trap so the lock is released when the queue exits.
# queue_mappo_ablations.sh ends by exec'ing the APF teacher compare when present.
"$QUEUE"
status=$?
echo "[powerfail $(date -Iseconds)] main queue finished exit=$status"
if [[ "$status" -eq 0 ]]; then
  COMPARE="$ROOT/queue_teacher_apf_compare.sh"
  if [[ -x "$COMPARE" ]] && ! pgrep -f "$COMPARE" >/dev/null 2>&1; then
    # If the main queue already exec'd into teacher compare, this is a no-op path;
    # otherwise (older queue without chain) run it here.
    if [[ ! -f "$ROOT/results/teacher-compare-orca-vs-apf-200/summary.json" ]]; then
      echo "[powerfail $(date -Iseconds)] starting APF teacher compare"
      "$COMPARE" || status=$?
    fi
  fi
fi
echo "[powerfail $(date -Iseconds)] all finished exit=$status"
exit "$status"
