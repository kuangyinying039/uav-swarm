#!/usr/bin/env bash
# Launch Gazebo Harmonic with the SAGE cylinder arena (16 static + 3 dynamic).
# PX4 vehicles are started separately (see docs/FULL_STACK_SIM_PATH.md).
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORLD="${SAGE_GZ_WORLD:-$ROOT/ros2_bridge/gazebo/sage_cylinders.sdf}"
test -f "$WORLD"
echo "[sage-gz] world=$WORLD"
# -r run, -v 1 verbose; GUI included unless SAGE_GZ_HEADLESS=1
if [[ "${SAGE_GZ_HEADLESS:-0}" == "1" ]]; then
  exec gz sim -s -r -v 1 "$WORLD"
else
  exec gz sim -r -v 1 "$WORLD"
fi
