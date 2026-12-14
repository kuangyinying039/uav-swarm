# 在 kyy 个人目录安装 PX4 / ROS 2 / Gazebo（wb-server）

当前机器：Ubuntu 22.04，`kyy` 已在 `sudo` 组。  
家目录 `/home/kyy` 只有本人能进。**源码和工作空间放家里；apt 装的 ROS、Gazebo 依赖是系统级的**（没有 root 装不了这些库）。服务器上现在没有 `/opt/ros`、没有 Gazebo、没有 PX4。

磁盘：根分区约剩 440 GB，够装。

用 **kyy 登录**后执行，不要用 `wb` 替你往家里写。

---

## 0. 登录并确认身份

```bash
whoami          # 必须是 kyy
id              # groups 里要有 sudo
sudo -v         # 输入 kyy 的密码，不报错
df -h /         # Avail 建议 > 40G
```

**成功判定：** `whoami` 为 `kyy`，`sudo -v` 退出码为 0。

---

## 1. 拉仓库（若家里还没有）

```bash
cd ~
git clone https://github.com/kuangyinying039/uav-swarm.git
cd ~/uav-swarm && git checkout main && git pull
ls results/mappo-bc-rl/export/policy_mean_command.ts
```

服务器上若已有 `/srv/data/projects/kyy/xieton/repro`，也可以直接用那份，不必再 clone。脚本路径：

`configurable-pursuit/ros2_bridge/scripts/install_sitl_home.sh`

**成功判定：** `policy_mean_command.ts` 文件存在，大小约 1 MB。

---

## 2. 一键安装基础包（约 30–90 分钟，看网速）

```bash
cd ~/uav-swarm/configurable-pursuit   # 或 /srv/data/projects/kyy/xieton/repro/configurable-pursuit
bash ros2_bridge/scripts/install_sitl_home.sh
```

脚本会：

1. `sudo apt` 安装编译工具和 **ROS 2 Humble**（系统路径 `/opt/ros/humble`）
2. `git clone` **PX4** 到 `~/PX4-Autopilot`，并跑官方 `Tools/setup/ubuntu.sh`（Gazebo 等依赖）
3. 尝试安装 **Micro XRCE Agent**（snap）
4. 在 `~/px4_ros_ws` 编译 **px4_msgs**
5. 建 `~/sage-venv` 并安装 CPU 版 torch、numpy
6. 把 ROS / px4_msgs 的 `source` 追加到 `~/.bashrc`

**成功判定：** 终端最后一行是 `INSTALL_BASE_OK`，并且下面四条都通过：

```bash
test -f /opt/ros/humble/setup.bash && echo ROS_OK
test -d ~/PX4-Autopilot && echo PX4_SRC_OK
test -f ~/px4_ros_ws/install/setup.bash && echo PX4_MSGS_OK
test -f ~/sage-venv/bin/activate && echo VENV_OK
```

新开一个终端后再测 Python 与消息包：

```bash
source ~/.bashrc
source ~/sage-venv/bin/activate
python -c "import rclpy, torch; from px4_msgs.msg import VehicleCommand; print('PY_OK', torch.__version__)"
```

**成功判定：** 打印 `PY_OK` 和 torch 版本，无 ImportError。

若 `import rclpy` 失败，把系统 ROS 加进当前 venv 的查找路径后再试：

```bash
export PYTHONPATH="/opt/ros/humble/lib/python3.10/site-packages:${PYTHONPATH:-}"
python -c "import rclpy; print('rclpy_ok')"
```

---

## 3. 编译并启动 PX4 SITL（需要图形界面）

在 **kyy 的图形桌面或带显示的终端** 里：

```bash
cd ~/PX4-Autopilot
make px4_sitl gz_x500
```

第一次编译可能 20–60 分钟。

**成功判定：**

- Gazebo 窗口里有一架无人机
- 终端出现 `pxh>`
- 另开终端执行 `command -v MicroXRCEAgent` 有路径，或脚本里 snap 安装成功

停掉：在 `pxh>` 里 `shutdown`，或该终端 `Ctrl+C`。

### XRCE（第二个终端）

```bash
MicroXRCEAgent udp4 -p 8888
```

**成功判定：** 进程不退出，并出现 `create client` / session 之类日志（PX4 SITL 已在跑时）。

### ROS 话题（第三个终端）

```bash
source ~/.bashrc
ros2 topic list | grep fmu
ros2 topic echo /fmu/out/vehicle_odometry --once
```

**成功判定：** 能列出 `/fmu/out/vehicle_odometry` 和 `/fmu/out/vehicle_status`，echo 能打出一条里程计。

没有 `/fmu` 时不要往下接策略：先看 XRCE 是否在跑、PX4 是否是带 DDS 的版本。

---

## 4. 接到本仓库的软件在环

三个终端都先：

```bash
source ~/.bashrc
source ~/sage-venv/bin/activate
cd ~/uav-swarm/configurable-pursuit   # 或服务器上的 repro 路径
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

无图形也可先做这一步（不启动 Gazebo）：

```bash
./ros2_bridge/scripts/sitl_preflight_check.sh
```

**成功判定：** 最后一行 `[preflight] OK`。

然后按 `docs/SITL_CHECKLIST.md`：

1. 终端 A：`make px4_sitl gz_x500` 已在飞  
2. 终端 B：`MicroXRCEAgent udp4 -p 8888`  
3. 终端 C：

```bash
python -m ros2_bridge.fake_target_node --mode hover_ahead --ahead-m 5 --height-m 2
```

4. 终端 D：先不起策略

```bash
python -m ros2_bridge.policy_offboard_node --auto-start --no-policy --takeoff-height-m 2.0
```

**成功判定：** Gazebo 里飞机离地到大约 2 m 并悬停；`ros2 topic echo /sage/offboard_diag` 里高度项上升。

5. 再开策略（停掉上一个节点后）：

```bash
python -m ros2_bridge.policy_offboard_node \
  --auto-start \
  --torchscript ~/uav-swarm/results/mappo-bc-rl/export/policy_mean_command.ts \
  --takeoff-height-m 2.0
```

**成功判定：** 节点不报错退出；停掉 `fake_target_node` 约 0.5 s 后速度指令回到 0（failsafe）。

---

## 5. 装完后个人目录里有什么

| 路径 | 内容 |
| --- | --- |
| `~/PX4-Autopilot` | PX4 源码与 SITL 编译产物 |
| `~/px4_ros_ws` | `px4_msgs` |
| `~/sage-venv` | torch / numpy |
| `~/uav-swarm` | 本仓库（若你 clone 在家目录） |
| `/opt/ros/humble` | ROS 2（系统级，所有用户可用） |
| Gazebo | 由 PX4 `ubuntu.sh` 装到系统，不在 zht 家目录 |

---

## 6. 失败时先看什么

| 现象 | 处理 |
| --- | --- |
| `sudo` 失败 | 重新登录，确认 `id` 含 `sudo` |
| `python3-full` 找不到 | 22.04 不需要这个包，脚本没装它 |
| `ubuntu.sh` apt 报错 | 把报错贴出；不要改用 zht 家目录里的 Gazebo |
| Gazebo 起不来 | 必须有显示或虚拟 GL；纯 SSH 无 DISPLAY 时 SITL 图形会失败 |
| 无 `/fmu` 话题 | XRCE 没启动或 PX4 没连上 DDS |
| `rclpy` 导入失败 | `source /opt/ros/humble/setup.bash` 后再开 venv |
