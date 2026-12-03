# Sim2Real 单机准备（320 决策步 / PX4 Offboard + ROS2）

## 协议冻结

| 项 | 值 |
| --- | --- |
| 决策周期 | **0.2 s** |
| 控制频率 | **50 Hz**（每 10 tick 更新一次策略，中间保持 `executed`） |
| 最大决策步 | **320**（物理步 3200 @ `dt=0.02`） |
| 动作 | 世界系 ENU 名义速度 `(vx, vy, vz, yaw_rate)` → 半空间安全层 → 执行速度 |
| 观测 | 训练兼容 **64 维**；单机时队友槽位置零（无效） |
| 主结果协议 | 继续以 320 决策步为准；`final-all-algo-200-dec400` 仅作参考 |

配置源：[`configurable-pursuit/parallel/config/safety.json`](../configurable-pursuit/parallel/config/safety.json)

## 软件栈映射

```
Livox/VIO tracks  →  perception_protocol (TargetTrack / ObstacleSlot)
                  →  build_single_agent_obs_from_ego → [1,64]
MAPPO Actor (TS)  →  a_nom (ENU)
velocity_shield   →  a_exe (ENU)
frames.py         →  NED velocity + yawspeed
PX4 Offboard      →  TrajectorySetpoint
```

| 模块 | 路径 |
| --- | --- |
| 安全参数 | `parallel/config/safety.json` + `parallel/env/safety_config.py` |
| 感知/观测契约 | `parallel/env/perception_protocol.py` |
| 纯函数安全层 | `parallel/env/velocity_shield.py` |
| 仿真入口（同语义） | `parallel/examples/radar5_guidance.apply_pursuer_safety` |
| 策略导出 | `python -m parallel.tools.export_policy` |
| NPZ 回放 | `python -m parallel.examples.replay_observation` |
| Offboard 环 | `ros2_bridge/policy_loop.py` + `policy_offboard_node.py` |
| Arm/Offboard 状态机 | `ros2_bridge/offboard_fsm.py` |
| 假目标节点 | `ros2_bridge/fake_target_node.py` |
| SITL 清单 | [`SITL_CHECKLIST.md`](SITL_CHECKLIST.md) |

## 坐标系

- **仿真 / 策略 / 安全层**：局部 ENU 风格（x–东, y–北, z–上），偏航绕 +z（上）右手系。
- **PX4 `TrajectorySetpoint.velocity`**：NED（x–北, y–东, z–下）。
- 转换：`ros2_bridge/frames.py`（`enu_velocity_to_ned`，偏航率取反）。

切勿把 ENU 速度直接当 NED 下发，否则半空间“外法向”与边界约束会整体反号。

## 限幅（与训练一致）

- 水平速度模长 ≤ **1.48 m/s**
- 垂直速度 ≤ **0.8 m/s**
- 偏航角速度 ≤ **1.4 rad/s**
- 刹车：`brake_accel=2.5 m/s²`，`response_time=0.35 s`，`safety_buffer=0.25 m`（工程假设，待飞行标定）

## ROS 话题（第一阶段约定）

| 方向 | 话题 | 说明 |
| --- | --- | --- |
| 订阅 | `/fmu/out/vehicle_odometry` | PX4 里程计（NED） |
| 订阅 | `/sage/target_track` | `Float32MultiArray`：`x y z vx vy vz valid [forecast×15]`，目标为 **世界系 ENU** |
| 订阅 | `/sage/obstacle_slots` | `Float32MultiArray`：每障碍 5 个数 `rel_x rel_y gap radius dynamic`（相对水平，ego−center） |
| 发布 | `/fmu/in/offboard_control_mode` | `velocity=true` |
| 发布 | `/fmu/in/trajectory_setpoint` | NED 速度 + `yawspeed` |
| 发布 | `/fmu/in/vehicle_command` | 切 Offboard / arm / disarm / land |
| 订阅 | `/fmu/out/vehicle_status` | armed、nav_state（Offboard） |
| 发布 | `/sage/offboard_diag` | phase / height / armed / intervention 等调试 |

## 故障行为

下列任一情况发布 **零速悬停**（failsafe），并在日志中写原因：

- 感知超时（默认 >0.5 s 无刷新）
- 里程计未就绪
- 安全层 `unresolved`
- 观测维数错误 / 机体标记为 not alive

**禁止**将策略 `a_nom` 不经 `velocity_shield` 直连电机或 Offboard。

## Bag / 日志字段建议

每决策步记录：

- `stamp`, `decision_index`
- `obs[64]`, `a_nom[4]`, `a_exe[4]`（ENU）
- `intervention_norm`, `min_static_clearance`, `unresolved`, `failsafe_reason`
- `setpoint_ned[3]`, `yawspeed_ned`
- 可选：原始点云/跟踪器 ID（外场标定用）

## 导出与自检命令

```bash
cd configurable-pursuit
source ./activate.sh

python -m parallel.tools.export_policy \
  --checkpoint /srv/data/projects/kyy/xieton/repro/results/mappo-bc-rl/mappo_eval.pt \
  --output /srv/data/projects/kyy/xieton/repro/results/mappo-bc-rl/export

python -m parallel.examples.replay_observation \
  --checkpoint /srv/data/projects/kyy/xieton/repro/results/mappo-bc-rl/mappo_eval.pt \
  --torchscript /srv/data/projects/kyy/xieton/repro/results/mappo-bc-rl/export/policy_mean_command.ts \
  --synthetic /tmp/sage_replay.npz

python -m unittest test_safety_contract ros2_bridge.test_policy_loop ros2_bridge.test_offboard_fsm
python -m ros2_bridge.policy_offboard_node --dry-run
python -m ros2_bridge.policy_offboard_node --dry-run-fsm
./ros2_bridge/scripts/sitl_preflight_check.sh
```

SITL / 台架逐步操作见 [`SITL_CHECKLIST.md`](SITL_CHECKLIST.md)。不要跳过「`--no-policy` 先起飞」直接真机近障。

## 飞行标定清单（阶段 3）

1. **速度阶跃**：悬停 → 水平 1.0 m/s 阶跃，拟合一阶滞后，回填 `safety.json` 的 `response_time_s` / `brake_accel_m_s2`。
2. **近障干预**：人工接近已知圆柱/杆，确认 `intervention_norm` 上升且不发散。
3. **航迹噪声**：用 bag 对齐 MID-360 代理的 `TRACK_*` / 测距噪声（`mid360.py`），缩小 obs 分布差。
4. **单机无效队友冒烟**：仿真 dump 中强制 peer 全无效，对比策略输出漂移；必要时短训单机微调后再外场。
5. **仍不做**：三机协同、捕获率验收、400 决策步主协议。

## 验收标准（第一阶段）

- 空旷单机 Offboard：速度指令可跟踪，无失控。
- 近障时安全层明显改写 setpoint；failsafe 可复现。
- 与仿真 replay 同 checkpoint 时，TorchScript 输出 L2 低于约定阈值（导出 meta / replay 报告）。
