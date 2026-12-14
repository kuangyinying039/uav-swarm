#!/usr/bin/env bash
# One-command SAGE multi-SITL:
#   4× x500 (3 pursuers + 1 real evader) + sage_cylinders (16 static + 3 dynamic) + XRCE
#   + target bridge from evader + scene obstacles + multi Offboard (+ optional QGC)
#
#   bash ros2_bridge/scripts/run_multi_sitl_all.sh
#   bash ros2_bridge/scripts/run_multi_sitl_all.sh --no-policy
#   bash ros2_bridge/scripts/run_multi_sitl_all.sh --baseline-chase
#   bash ros2_bridge/scripts/run_multi_sitl_all.sh --with-qgc
#   bash ros2_bridge/scripts/run_multi_sitl_all.sh --stop
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CP="$REPO_ROOT/configurable-pursuit"
WORLD_NAME=sage_cylinders
WORLD_SRC="$CP/ros2_bridge/gazebo/${WORLD_NAME}.sdf"
LAYOUT_SRC="$CP/ros2_bridge/gazebo/${WORLD_NAME}.json"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
BIN="$PX4_DIR/build/px4_sitl_default/bin/px4"
LOG_DIR="${SAGE_MULTI_LOG:-$HOME/sage-runs/multi-sitl}"
TS="${SAGE_TORCHSCRIPT:-$REPO_ROOT/results/mappo-bc-rl/export/policy_mean_command.ts}"
PID_FILE="$LOG_DIR/pids.txt"
# Ubuntu 22.04: use QGC v4.4.4 (glibc 2.35). Newer AppImages need 24.04.
QGC_APP="${SAGE_QGC_APP:-$HOME/QGroundControl-v4.4.4.AppImage}"
WITH_POLICY=1
BASELINE_CHASE=0
WITH_QGC=0
# Isaac free-3D cruise altitude is the evader spawn z (5 m). Gazebo still
# starts on the ground so PX4 can arm, then both sides climb to that altitude.
if [[ -n "${SAGE_TAKEOFF_H:-}" ]]; then
  TAKEOFF_H="$SAGE_TAKEOFF_H"
else
  TAKEOFF_H="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["agents"]["evader"]["spawn_enu"][2])' "$LAYOUT_SRC")"
fi

# Horizontal pose is the one-side handoff triangle. z=0.3 is only the ground contact.
gz_pose() {
  python3 - "$LAYOUT_SRC" "$1" <<'PY'
import json, sys
layout = json.load(open(sys.argv[1]))
key = sys.argv[2]
if key == "evader":
    x, y, _z = layout["agents"]["evader"]["spawn_enu"]
else:
    x, y, _z = layout["agents"]["pursuers"][int(key)]["spawn_enu"]
print(f"{float(x):.3f},{float(y):.3f},0.3")
PY
}

for arg in "$@"; do
  case "$arg" in
    --no-policy) WITH_POLICY=0 ;;
    --baseline-chase) BASELINE_CHASE=1; WITH_POLICY=0 ;;
    --with-qgc) WITH_QGC=1 ;;
    --stop)
      if [[ -f "$PID_FILE" ]]; then
        while read -r pid; do kill "$pid" 2>/dev/null || true; done <"$PID_FILE"
        rm -f "$PID_FILE"
        echo "[multi-sitl] stopped tracked PIDs"
      fi
      pkill -f 'multi_policy_offboard_node' 2>/dev/null || true
      pkill -f 'chase_baseline_offboard_node' 2>/dev/null || true
      pkill -f 'scene_publisher_node' 2>/dev/null || true
      pkill -f 'evader_odom_bridge' 2>/dev/null || true
      pkill -f 'evader_offboard_node' 2>/dev/null || true
      pkill -f 'fake_target_node' 2>/dev/null || true
      pkill -f 'micro-xrce-dds-agent udp4 -p 8888' 2>/dev/null || true
      pkill -f 'bin/px4 -i' 2>/dev/null || true
      pkill -f 'QGroundControl' 2>/dev/null || true
      # Gazebo may outlive PX4 (orphan gz server/gui)
      pkill -f 'gz sim' 2>/dev/null || true
      pkill -f 'ruby.*gz' 2>/dev/null || true
      sleep 1
      pkill -9 -f 'gz sim' 2>/dev/null || true
      # Prevent multi-GB PX4 logs from previous collisions/bounces.
      truncate -s 0 "$LOG_DIR"/px4_*.log 2>/dev/null || true
      echo "[multi-sitl] stop done"
      exit 0
      ;;
    -h|--help)
      grep -E '^#' "$0" | head -20
      exit 0
      ;;
  esac
done

test -x "$BIN" || { echo "missing $BIN" >&2; exit 1; }
test -f "$WORLD_SRC" || { echo "missing $WORLD_SRC" >&2; exit 1; }
test -f "$LAYOUT_SRC" || { echo "missing $LAYOUT_SRC" >&2; exit 1; }
command -v micro-xrce-dds-agent >/dev/null || { echo "missing micro-xrce-dds-agent" >&2; exit 1; }
mkdir -p "$LOG_DIR"
: >"$PID_FILE"
track() { echo "$1" >>"$PID_FILE"; }

# --- Install sage_cylinders into Gazebo + PX4 world search paths (user-writable) ---
GZ_WORLD_DIR="$HOME/.simulation-gazebo/worlds"
PX4_WORLD_DIR="$PX4_DIR/Tools/simulation/gz/worlds"
mkdir -p "$GZ_WORLD_DIR"
cp -f "$WORLD_SRC" "$GZ_WORLD_DIR/${WORLD_NAME}.sdf"
if [[ -d "$(dirname "$PX4_WORLD_DIR")" ]]; then
  mkdir -p "$PX4_WORLD_DIR" 2>/dev/null || true
  cp -f "$WORLD_SRC" "$PX4_WORLD_DIR/${WORLD_NAME}.sdf" 2>/dev/null || true
fi
export GZ_SIM_RESOURCE_PATH="${GZ_WORLD_DIR}/..:${GZ_SIM_RESOURCE_PATH:-}"
export PX4_GZ_WORLD="$WORLD_NAME"
echo "[multi-sitl] world=${WORLD_NAME} (16 static + 3 dynamic cylinders) → $GZ_WORLD_DIR"

# --- Optional QGroundControl AppImage ---
ensure_qgc() {
  # Ubuntu 22.04 = glibc 2.35. QGC ≥5.x AppImages need glibc 2.36+/24.04.
  # Prefer a marked 22.04-compatible binary; otherwise fetch v4.4.4.
  local qgc_jammy="${SAGE_QGC_APP_JAMMY:-$HOME/QGroundControl-v4.4.4.AppImage}"
  if [[ -x "$QGC_APP" ]]; then
    # Reject known-incompatible "latest" if it already failed glibc checks once
    if [[ -f "${QGC_APP}.incompatible" ]]; then
      QGC_APP="$qgc_jammy"
    else
      return 0
    fi
  fi
  if [[ -x "$qgc_jammy" ]]; then
    QGC_APP="$qgc_jammy"
    return 0
  fi
  echo "[multi-sitl] downloading QGroundControl v4.4.4 (Ubuntu 22.04 / glibc 2.35) → $qgc_jammy"
  curl -fL --retry 3 -o "$qgc_jammy" \
    "https://github.com/mavlink/qgroundcontrol/releases/download/v4.4.4/QGroundControl.AppImage" \
    || curl -fL --retry 3 -o "$qgc_jammy" \
    "https://ghproxy.net/https://github.com/mavlink/qgroundcontrol/releases/download/v4.4.4/QGroundControl.AppImage" \
    || {
      echo "[multi-sitl] WARN: QGC download failed; skip --with-qgc" >&2
      echo "[multi-sitl] 手动: wget -O ~/QGroundControl-v4.4.4.AppImage https://github.com/mavlink/qgroundcontrol/releases/download/v4.4.4/QGroundControl.AppImage" >&2
      return 1
    }
  chmod +x "$qgc_jammy"
  QGC_APP="$qgc_jammy"
}

echo "[multi-sitl] logs → $LOG_DIR"
echo "[multi-sitl] stop: bash $0 --stop"

# --- XRCE ---
if ! pgrep -f 'micro-xrce-dds-agent udp4 -p 8888' >/dev/null; then
  nohup micro-xrce-dds-agent udp4 -p 8888 >"$LOG_DIR/xrce.log" 2>&1 &
  track $!
  sleep 1
fi

start_px4() {
  local i="$1" pose="$2" ns="$3" standalone="${4:-0}"
  local log="$LOG_DIR/px4_${i}.log"
  if pgrep -f "bin/px4 -i ${i}$" >/dev/null || pgrep -f "bin/px4 -i ${i} " >/dev/null; then
    echo "[multi-sitl] px4 -i $i already running"
    return
  fi
  (
    cd "$PX4_DIR"
    export PX4_SYS_AUTOSTART=4001
    export PX4_SIM_MODEL=gz_x500
    export PX4_GZ_MODEL_POSE="$pose"
    export PX4_UXRCE_DDS_NS="$ns"
    export PX4_GZ_WORLD="$WORLD_NAME"
    export GZ_SIM_RESOURCE_PATH="${GZ_WORLD_DIR}/..:${GZ_SIM_RESOURCE_PATH:-}"
    if [[ "$standalone" == "1" ]]; then
      export PX4_GZ_STANDALONE=1
    else
      unset PX4_GZ_STANDALONE || true
    fi
    exec "$BIN" -i "$i"
  ) >"$log" 2>&1 &
  track $!
  echo "[multi-sitl] px4 -i $i ns=$ns pose=$pose → $log"
}

# 3 pursuers on the goal side of the evader, then the evader at the south start.
# First instance starts Gazebo with sage_cylinders.
echo "[multi-sitl] takeoff altitude ${TAKEOFF_H} m (Isaac cruise)"
start_px4 1 "$(gz_pose 0)" px4_1 0
echo "[multi-sitl] waiting for Gazebo + cylinders ..."
for _ in $(seq 1 90); do
  if grep -E -q "Ready for takeoff|Startup script returned successfully|pxh>" "$LOG_DIR/px4_1.log" 2>/dev/null; then
    break
  fi
  sleep 2
done
sleep 4
start_px4 2 "$(gz_pose 1)" px4_2 1
sleep 4
start_px4 3 "$(gz_pose 2)" px4_3 1
sleep 4
start_px4 0 "$(gz_pose evader)" px4_0 1   # evader at the south start
sleep 5

# ROS env
set +e
source /opt/ros/humble/setup.bash 2>/dev/null
[[ -f "$HOME/px4_ros_ws/install/setup.bash" ]] && source "$HOME/px4_ros_ws/install/setup.bash"
[[ -f "$HOME/sage-venv/bin/activate" ]] && source "$HOME/sage-venv/bin/activate"
set -e
export PYTHONPATH="$CP:${PYTHONPATH:-}"

echo "[multi-sitl] waiting for /px4_1 and /px4_0 odometry ..."
for _ in $(seq 1 45); do
  topics="$(ros2 topic list 2>/dev/null || true)"
  if printf '%s\n' "$topics" | grep -F -q '/px4_1/fmu/out/vehicle_odometry' \
    && printf '%s\n' "$topics" | grep -F -q '/px4_0/fmu/out/vehicle_odometry'; then
    echo "[multi-sitl] ROS namespaces OK"
    break
  fi
  sleep 2
done

# Evader = real drone odometry → /sage/target_track
nohup python -m ros2_bridge.evader_odom_bridge --ns px4_0 \
  >"$LOG_DIR/evader_bridge.log" 2>&1 &
track $!
echo "[multi-sitl] evader bridge (px4_0 → target_track) pid $!"
sleep 1

# Obstacle/peer slots from fixed cylinder layout (no target; evader bridge owns that)
nohup python -m ros2_bridge.scene_publisher_node \
  --layout "$LAYOUT_SRC" --no-target --self-id 0 \
  >"$LOG_DIR/scene.log" 2>&1 &
track $!
echo "[multi-sitl] scene publisher (16+3 cylinders) pid $!"
sleep 1

if [[ "$BASELINE_CHASE" == "1" ]]; then
  nohup python -m ros2_bridge.chase_baseline_offboard_node \
    --vehicles px4_1:0,px4_2:1,px4_3:2 --auto-start --takeoff-height-m "$TAKEOFF_H" \
    --layout "$LAYOUT_SRC" \
    >"$LOG_DIR/offboard.log" 2>&1 &
  track $!
  echo "[multi-sitl] chase baseline offboard pid $!"
else
  POLICY_ARGS=(--vehicles px4_1:0,px4_2:1,px4_3:2 --auto-start --takeoff-height-m "$TAKEOFF_H" --layout "$LAYOUT_SRC")
  if [[ "$WITH_POLICY" == "1" && -f "$TS" ]]; then
    POLICY_ARGS+=(--torchscript "$TS")
    echo "[multi-sitl] MAPPO torchscript → $TS"
  else
    POLICY_ARGS+=(--no-policy)
    [[ "$WITH_POLICY" == "1" ]] && echo "[multi-sitl] WARN: missing torchscript, using --no-policy" >&2
  fi
  nohup python -m ros2_bridge.multi_policy_offboard_node "${POLICY_ARGS[@]}" \
    >"$LOG_DIR/offboard.log" 2>&1 &
  track $!
  echo "[multi-sitl] MAPPO offboard pid $!"
fi

# Stagger evader Offboard so px4_1..3 finish arm handshake first (avoids arm_timeout).
sleep 3
nohup python -m ros2_bridge.evader_offboard_node --auto-start --level "${SAGE_EVADER_LEVEL:-medium}" \
  --layout "$LAYOUT_SRC" \
  >"$LOG_DIR/evader_offboard.log" 2>&1 &
track $!
echo "[multi-sitl] evader goal_avoid pid $!"

if [[ "$WITH_QGC" == "1" ]]; then
  if ensure_qgc; then
    # No libfuse2 on many servers → extract-and-run; all SITL instances TX to UDP 14550
    : >"$LOG_DIR/qgc.log"
    nohup env DISPLAY="${DISPLAY:-:1}" "$QGC_APP" --appimage-extract-and-run \
      >"$LOG_DIR/qgc.log" 2>&1 &
    track $!
    echo "[multi-sitl] QGroundControl pid $! ($QGC_APP) DISPLAY=${DISPLAY:-:1}"
  fi
fi

cat <<EOF

[multi-sitl] READY
  Gazebo:   ${WORLD_NAME}（16 米色静态圆柱 + 3 蓝色动态圆柱 + 4 架 x500）
  逃逸机:   px4_0 南端起点，爬到场景高度后 goal_avoid 飞向北端目标
  追捕机:   px4_1/2/3 交接三角；$([[ "$BASELINE_CHASE" == "1" ]] && echo "直追基线" || echo "MAPPO Offboard")
  障碍:     /sage/obstacle_slots（layout 驱动；Gazebo 中动态柱目前为静态位姿可视化）
  地面站:   $([[ "$WITH_QGC" == "1" ]] && echo "已尝试启动 QGC（UDP 14550）" || echo "加 --with-qgc 启动 QGroundControl")
  日志:     $LOG_DIR
  停止:     bash $0 --stop

Gazebo 视角:
  滚轮缩放；中键拖拽平移；右键旋转；Entity tree 点选 x500_* / static_* / dynamic_*
  若仍像空白地：确认日志含 ${WORLD_NAME}，或看 $LOG_DIR/px4_1.log 是否回退到 default

QGC 看轨迹:
  四机 Normal MAVLink 都发到 UDP 14550；QGC → Comm Links → UDP 14550 → Connect
  若窗口没起来：DISPLAY=:1 $QGC_APP --appimage-extract-and-run

若解锁失败，在各机 pxh>：
  param set NAV_DLL_ACT 0
  param set COM_ARM_ODID 0

EOF
