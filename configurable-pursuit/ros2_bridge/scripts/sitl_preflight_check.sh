#!/usr/bin/env bash
# Workstation / CI preflight for SAGE Offboard bring-up (no PX4 required).
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

echo "[preflight] root=$ROOT"

# Prefer already-active python; activate.sh may trip nounset under Isaac hooks.
if ! command -v python >/dev/null 2>&1; then
  echo "[preflight] ERROR: python not on PATH (source your venv first)" >&2
  exit 1
fi

echo "[preflight] unit tests"
python -m unittest \
  ros2_bridge.test_offboard_fsm \
  ros2_bridge.test_policy_loop \
  test_safety_contract

echo "[preflight] FSM dry-run"
python -m ros2_bridge.policy_offboard_node --dry-run-fsm

echo "[preflight] fake target dry-run"
python -m ros2_bridge.fake_target_node --dry-run --dry-run-seconds 1 --rate-hz 10

TS="${SAGE_TORCHSCRIPT:-/srv/data/projects/kyy/xieton/repro/results/mappo-bc-rl/export/policy_mean_command.ts}"
if [[ -f "$TS" ]]; then
  echo "[preflight] policy hold dry-run (torchscript present)"
  python -m ros2_bridge.policy_offboard_node --dry-run --dry-run-steps 12
else
  echo "[preflight] WARN: no torchscript at $TS (skip policy dry-run)"
fi

echo "[preflight] OK — next: start PX4 SITL + XRCE, then see docs/SITL_CHECKLIST.md"
