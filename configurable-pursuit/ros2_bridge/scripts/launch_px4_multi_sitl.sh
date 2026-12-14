#!/usr/bin/env bash
# Print / optionally start multi-vehicle PX4 SITL (Gazebo Harmonic).
# Full narrative: docs/MULTI_SITL_STEPS.md
#
# Usage:
#   bash launch_px4_multi_sitl.sh           # print commands only
#   bash launch_px4_multi_sitl.sh --run 1   # start instance 1 (first, starts gz)
#   bash launch_px4_multi_sitl.sh --run 2
#   bash launch_px4_multi_sitl.sh --run 3
set -eo pipefail

PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
BIN="$PX4_DIR/build/px4_sitl_default/bin/px4"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
WORLD_FILE="$REPO_ROOT/configurable-pursuit/ros2_bridge/gazebo/sage_cylinders.sdf"

test -x "$BIN" || {
  echo "missing $BIN — build: cd ~/PX4-Autopilot && make px4_sitl_default" >&2
  exit 1
}

# instance -> pose (x,y,z) matching sage_cylinders.json agent spawns
pose_for() {
  case "$1" in
    1) echo "0,4,0.3" ;;
    2) echo "-3,3,0.3" ;;
    3) echo "3,3,0.3" ;;
    0) echo "0,-5,0.3" ;;
    *) echo "0,0,0.3" ;;
  esac
}

print_help() {
  cat <<EOF
[multi-sitl] PX4_DIR=$PX4_DIR
[multi-sitl] Detailed steps: $REPO_ROOT/docs/MULTI_SITL_STEPS.md

Terminal A (once):
  micro-xrce-dds-agent udp4 -p 8888

Terminal B (FIRST vehicle — starts Gazebo, NO STANDALONE):
  cd $PX4_DIR
  PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 \\
    PX4_GZ_MODEL_POSE='$(pose_for 1)' PX4_UXRCE_DDS_NS=px4_1 \\
    $BIN -i 1

Terminal C/D (additional — WITH STANDALONE):
  PX4_GZ_STANDALONE=1 PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 \\
    PX4_GZ_MODEL_POSE='$(pose_for 2)' PX4_UXRCE_DDS_NS=px4_2 \\
    $BIN -i 2
  # likewise -i 3 pose=$(pose_for 3) NS=px4_3

Then ROS:
  ros2 topic list | grep px4_
  python -m ros2_bridge.multi_policy_offboard_node \\
    --vehicles px4_1:0,px4_2:1,px4_3:2 --auto-start --no-policy

Optional world file (if your PX4 build accepts absolute PX4_GZ_WORLD):
  $WORLD_FILE
EOF
}

RUN_ID=""
if [[ "${1:-}" == "--run" ]]; then
  RUN_ID="${2:?instance number required}"
fi

if [[ -z "$RUN_ID" ]]; then
  print_help
  exit 0
fi

POSE="$(pose_for "$RUN_ID")"
NS="px4_${RUN_ID}"
cd "$PX4_DIR"
export PX4_SYS_AUTOSTART=4001
export PX4_SIM_MODEL=gz_x500
export PX4_GZ_MODEL_POSE="$POSE"
export PX4_UXRCE_DDS_NS="$NS"
if [[ "$RUN_ID" != "1" ]]; then
  export PX4_GZ_STANDALONE=1
fi
echo "[multi-sitl] starting -i $RUN_ID NS=$NS pose=$POSE STANDALONE=${PX4_GZ_STANDALONE:-0}"
exec "$BIN" -i "$RUN_ID"
