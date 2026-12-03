# PX4 SITL / 台架启动清单（单机 Offboard）

目标：在**不上真机螺旋桨旋转风险**的前提下，跑通  
`假感知 → Offboard 状态机 →（可选）SAGE 策略+安全层`。

相关代码：

- 状态机：`configurable-pursuit/ros2_bridge/offboard_fsm.py`
- 节点：`ros2_bridge/policy_offboard_node.py`
- 假目标：`ros2_bridge/fake_target_node.py`
- 一键检查脚本：`ros2_bridge/scripts/sitl_preflight_check.sh`

---

## A. 工作站自检（无 ROS 也可）

在 `configurable-pursuit` 目录：

```bash
source ./activate.sh   # 或机载 CPU venv
export PYTHONPATH=$PWD:$PYTHONPATH

python -m unittest ros2_bridge.test_offboard_fsm ros2_bridge.test_policy_loop test_safety_contract
python -m ros2_bridge.policy_offboard_node --dry-run-fsm
python -m ros2_bridge.fake_target_node --dry-run
./ros2_bridge/scripts/sitl_preflight_check.sh
```

通过标准：FSM 最终相位为 `RUN_POLICY`；假目标数组长度为 22。

---

## B. PX4 SITL + Micro XRCE + ROS 2

> 具体二进制路径因安装而异；下列为常见 Humble + PX4 流程。

### B1. 终端 1 — PX4 SITL

```bash
cd /path/to/PX4-Autopilot
make px4_sitl gz_x500          # 或 jmavsim / gazebo 经典目标
# 确认控制台无持续报错，飞控处于 standby
```

### B2. 终端 2 — Micro XRCE Agent

```bash
MicroXRCEAgent udp4 -p 8888
# 或你的 px4_ros_com 启动方式
```

### B3. 终端 3 — 环境

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
source /path/to/ws/install/setup.bash   # 若 px4_msgs 在工作空间
cd /path/to/configurable-pursuit
export PYTHONPATH=$PWD:$PYTHONPATH
```

检查话题（名称以你的桥为准，常见如下）：

```bash
ros2 topic list | grep -E 'fmu|sage'
ros2 topic echo /fmu/out/vehicle_status --once
ros2 topic echo /fmu/out/vehicle_odometry --once
```

---

## C. 推荐Bring-up顺序

### 步骤 1：只开假目标

```bash
python -m ros2_bridge.fake_target_node \
  --mode hover_ahead --ahead-m 5 --height-m 2 --rate-hz 20
```

另开终端：

```bash
ros2 topic echo /sage/target_track --once
```

### 步骤 2：FSM only（不起策略）

**拆桨 / SITL 无桨。** 先验证 arm/offboard/起飞悬停：

```bash
python -m ros2_bridge.policy_offboard_node \
  --auto-start --no-policy --takeoff-height-m 2.0
```

观察：

```bash
ros2 topic echo /sage/offboard_diag
# data[0]=phase_id, [1]=height_enu, [2]=armed, [3]=offboard
```

期望相位推进：`PRESTREAM → WAIT_OFFBOARD → WAIT_ARM → TAKEOFF → RUN_POLICY`（无策略时 RUN_POLICY 内发零速保持）。

若卡在 `WAIT_OFFBOARD`：检查 XRCE、是否持续在发 `/fmu/in/trajectory_setpoint`、PX4 参数 `COM_RCL_EXCEPT` / Offboard 相关。

### 步骤 3：接入 SAGE 策略

确认已导出 TorchScript：

```bash
ls results/mappo-bc-rl/export/policy_mean_command.ts
```

```bash
python -m ros2_bridge.policy_offboard_node \
  --auto-start \
  --torchscript /abs/path/policy_mean_command.ts \
  --takeoff-height-m 2.0
```

同时保持假目标节点运行。

### 步骤 4：故意断感知（failsafe）

停掉 `fake_target_node`，>0.5 s 后应零速；`/sage/offboard_diag` 中 failsafe 标志置位；日志出现 `perception_timeout`。

### 步骤 5：假障碍干预（可选）

```bash
python -m ros2_bridge.fake_target_node \
  --mode hover_ahead --ahead-m 5 --height-m 2 \
  --obstacle-xyr 1.0 0.0 0.5
```

靠近该障碍时 `intervention`（diag data[4]）应上升。

---

## D. 录包建议

```bash
ros2 bag record \
  /fmu/out/vehicle_odometry \
  /fmu/out/vehicle_status \
  /fmu/in/trajectory_setpoint \
  /fmu/in/offboard_control_mode \
  /fmu/in/vehicle_command \
  /sage/target_track \
  /sage/obstacle_slots \
  /sage/offboard_diag
```

回放时核对：ENU 策略速度经 `frames.py` 变成 NED setpoint，符号正确。

---

## E. 上真机前的硬门槛（全部勾选）

- [ ] `--dry-run-fsm` 与单元测试通过  
- [ ] SITL：`--no-policy --auto-start` 能起飞并悬停  
- [ ] SITL：假感知 + 策略，断感知会停  
- [ ] 坐标系抽检通过（北向运动 ↔ NED x）  
- [ ] 地理围栏 / 失控保护 / 切手动流程已演练  
- [ ] 真机首次：**拆桨或系留**，再重复步骤 2–4  
- [ ] 未完成速度阶跃标定前，不做近障极限试飞  

---

## F. 常见故障

| 现象 | 处理 |
| --- | --- |
| 无 `/fmu/out/*` | XRCE Agent / DDS 域 / 防火墙 |
| 一直 WAIT_OFFBOARD | setpoint 流中断；QoS；PX4 拒绝 Offboard |
| arm 被拒 | 解锁检查、RC、电池、prearm 标志 |
| 起飞后乱飘 | ENU/NED 反了；先 `--no-policy` 只发爬升 |
| 策略尖峰 | 先假目标 `valid=1` 且目标够远；查 shield 日志 |

更完整的协议说明见 [`SIM2REAL_SINGLE_UAV.md`](SIM2REAL_SINGLE_UAV.md)。
