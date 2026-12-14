#!/usr/bin/env bash
# Install ROS 2 Humble + PX4 SITL deps + a personal workspace under $HOME.
# Run as the target user (kyy), not as root:
#   bash install_sitl_home.sh
# System packages need sudo. Source trees stay in ~/PX4-Autopilot, ~/px4_ros_ws, ~/sage-venv.
set -eo pipefail

if [[ "$(id -u)" -eq 0 ]]; then
  echo "Do not run as root. Log in as kyy and re-run." >&2
  exit 1
fi

if ! sudo -v; then
  echo "sudo failed. kyy must be in the sudo group and you must enter the password." >&2
  exit 1
fi

echo "[1/6] OS check"
. /etc/os-release
echo "PRETTY_NAME=$PRETTY_NAME user=$USER home=$HOME"
if [[ "${VERSION_ID}" != "22.04" ]]; then
  echo "This script targets Ubuntu 22.04 (ROS Humble). Found ${VERSION_ID}." >&2
  exit 1
fi

echo "[2/6] apt: build tools + ROS 2 Humble"
# colcon is NOT in Ubuntu's own archive. Add the ROS 2 repo first, then install it.
sudo apt update
sudo apt install -y git curl wget build-essential cmake python3-pip python3-venv python3-dev \
  software-properties-common tmux
sudo add-apt-repository -y universe
if [[ ! -f /usr/share/keyrings/ros-archive-keyring.gpg ]]; then
  sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
fi
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu ${UBUNTU_CODENAME} main" | \
  sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
sudo apt update
sudo apt install -y ros-humble-desktop python3-colcon-common-extensions
test -f /opt/ros/humble/setup.bash
command -v colcon >/dev/null

echo "[3/6] PX4 source in \$HOME (ubuntu.sh installs Gazebo deps system-wide)"
# Direct github.com TLS often dies on this network (GnuTLS -110).
# gh-proxy.com answered HTTP 200 from this server; rewrite all GitHub URLs,
# including PX4 submodules, through it. Override with GIT_GITHUB_PREFIX="" to disable.
GIT_GITHUB_PREFIX="${GIT_GITHUB_PREFIX-https://gh-proxy.com/https://github.com/}"
if [[ -n "$GIT_GITHUB_PREFIX" ]]; then
  git config --global url."${GIT_GITHUB_PREFIX}".insteadOf "https://github.com/"
  echo "git insteadOf: https://github.com/ -> ${GIT_GITHUB_PREFIX}"
fi
if [[ ! -d "$HOME/PX4-Autopilot/.git" ]]; then
  rm -rf "$HOME/PX4-Autopilot"
  git clone --recursive https://github.com/PX4/PX4-Autopilot.git "$HOME/PX4-Autopilot"
else
  git -C "$HOME/PX4-Autopilot" submodule update --init --recursive
fi
# ubuntu.sh calls sudo itself for apt. Do not wrap the whole script in sudo:
# its pip install --user would land in /root/.local, and the login user's
# python3 (used by make) cannot import kconfiglib / menuconfig.
# --no-nuttx skips the ESP32 Xtensa toolchain. That step is a quiet wget of
# a GitHub release tarball (no progress, and this network cannot finish it).
# gz_x500 SITL does not need NuttX or Xtensa.
env -u VIRTUAL_ENV DEBIAN_FRONTEND=noninteractive bash "$HOME/PX4-Autopilot/Tools/setup/ubuntu.sh" --no-nuttx || {
  echo "ubuntu.sh returned non-zero. Read the log above; rerun this script after fixing apt." >&2
  exit 1
}
# Repair a previous sudo run that installed these modules for root only.
env -u VIRTUAL_ENV python3 -m pip install --user -r "$HOME/PX4-Autopilot/Tools/setup/requirements.txt"
env -u VIRTUAL_ENV python3 -c "import menuconfig, kconfiglib"

echo "[4/6] Micro XRCE Agent (snap if allowed, else skip with a message)"
if ! command -v MicroXRCEAgent >/dev/null 2>&1 && ! command -v micro-xrce-dds-agent >/dev/null 2>&1; then
  if command -v snap >/dev/null 2>&1; then
    sudo snap install micro-xrce-dds-agent --edge || echo "WARN: snap agent failed; build from source later"
  else
    echo "WARN: no snap. Install Micro-XRCE-DDS-Agent from source into \$HOME."
  fi
fi

echo "[5/6] px4_msgs colcon workspace in \$HOME/px4_ros_ws"
source /opt/ros/humble/setup.bash
mkdir -p "$HOME/px4_ros_ws/src"
if [[ ! -d "$HOME/px4_ros_ws/src/px4_msgs/.git" ]]; then
  git clone https://github.com/PX4/px4_msgs.git "$HOME/px4_ros_ws/src/px4_msgs"
fi
cd "$HOME/px4_ros_ws"
colcon build --symlink-install
test -f "$HOME/px4_ros_ws/install/setup.bash"

echo "[6/6] Python venv ~/sage-venv (torch CPU + numpy)"
if [[ ! -x "$HOME/sage-venv/bin/activate" ]]; then
  rm -rf "$HOME/sage-venv"
  python3 -m venv "$HOME/sage-venv"
fi
# shellcheck disable=SC1091
source "$HOME/sage-venv/bin/activate"
python -m pip install --upgrade pip
pip install numpy
pip install torch --index-url https://download.pytorch.org/whl/cpu
deactivate || true

BASHRC_MARK="# sage-sitl"
if ! grep -q "$BASHRC_MARK" "$HOME/.bashrc"; then
  cat >> "$HOME/.bashrc" <<'EOF'

# sage-sitl
source /opt/ros/humble/setup.bash
[ -f "$HOME/px4_ros_ws/install/setup.bash" ] && source "$HOME/px4_ros_ws/install/setup.bash"
EOF
fi

echo
echo "INSTALL_BASE_OK"
echo "Next (manual, needs a display or virtual GL):"
echo "  cd ~/PX4-Autopilot && make px4_sitl gz_x500"
echo "Success: Gazebo shows a vehicle and the shell prints pxh>"
