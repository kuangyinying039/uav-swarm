# 单机 PX4 SITL 软件在环 — 通过记录

**日期：** 2026-12-07  
**机器：** wb-server，账号 `kyy`  
**PX4：** `~/PX4-Autopilot`（约 v1.18 SITL + Gazebo Harmonic `gz_x500`）

## 已验证项

| 项 | 结果 |
| --- | --- |
| ROS 2 Humble + `px4_msgs` + XRCE (`micro-xrce-dds-agent udp4 -p 8888`) | 通过 |
| `/fmu/out/vehicle_odometry` | 有数据 |
| `/fmu/out/vehicle_status_v5`（1.18 带版本后缀） | 有数据 |
| `NAV_DLL_ACT=0`，`COM_ARM_ODID=0` | 已设（无 GCS / 无 Remote ID 时解锁） |
| `commander takeoff` / `land` | 通过 |
| Offboard 节点 `--no-policy` 起飞悬停 | 通过（相位 `RUN_POLICY`，高度约 2 m） |
| TorchScript 策略 + 假目标 | 通过；`perception_timeout` 停目标后零速悬停 |
| 探测样本（`probe_offboard_diag.py`，static 目标） | armed/offboard=1，failsafe=0；水平速度呈南北振荡（策略行为，非链路故障） |

## 已知限制

- Gazebo 中假目标**无实体**，只在 `/sage/target_track` 上
- `posctl` 无遥控时不能解锁（需 Offboard 流或 `commander takeoff`）
- 单机观测队友槽置零；完整 3v1 语义在 Isaac，不在本记录范围

## 复现入口

见 [`SITL_CHECKLIST.md`](SITL_CHECKLIST.md)、[`KY_HOME_PX4_SETUP.md`](KY_HOME_PX4_SETUP.md)。  
下一阶段：[`FULL_STACK_SIM_PATH.md`](FULL_STACK_SIM_PATH.md)。
