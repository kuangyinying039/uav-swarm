# Sim2Real 推进路径（SITL → 实物）

对齐当前仓库状态与后续工作。详细单机协议见 [`SIM2REAL_SINGLE_UAV.md`](SIM2REAL_SINGLE_UAV.md)。

## 1. SITL 多机 MAPPO 做稳（进行中）

| 项 | 状态 | 入口 |
| --- | --- | --- |
| 每机相对障碍槽 | 已接：`sitl_perception.obstacle_slots_for_ego` + `/sage/cylinder_world` | `multi_policy_offboard_node` |
| MID-360 代理 | 已接：噪声/FOV/遮挡/10 Hz/丢检 coast | `ros2_bridge/sitl_perception.py`（常量同 `parallel/env/mid360.py`） |
| 局终裁判 | 已接：free_3d + force-disarm | `episode_referee.py` |
| 多局统计 | 脚本 | `ros2_bridge/scripts/run_mappo_sitl_eval.sh --episodes N` |

```bash
cd /srv/data/projects/kyy/xieton/repro
bash configurable-pursuit/ros2_bridge/scripts/run_mappo_sitl_eval.sh --episodes 5
# 结果：~/sage-runs/mappo-sitl-eval/summary.json + episodes.jsonl
```

验收：捕获/超时/全灭/goal 比率可复现；`shield_unresolved` 不再因共享障碍槽刷屏。

已知坑与修复：
- 逃逸机 `arm_timeout`：`4001_gz_x500` 默认 `NAV_DLL_ACT=2` + 电源预检 → 无 GCS 时解不开。已在 PX4 airframe 设 `NAV_DLL_ACT=0`、`COM_ARM_ODID=0`、`CBRK_SUPPLY_CHK=894281`。
- 局钟需逃逸机高度 ≥0.8×巡航高；逃逸机 Offboard 延后启动并在 FAULT 后重试。
- 碰撞后 PX4 日志可涨到 GB 级：`--stop` 时 truncate。

## 2. 缩小植物差（Hummingbird+Lee → 实物/x500）

训练植物：OmniDrones Hummingbird（~0.72 kg）+ LeePositionController。  
SITL 植物：PX4 `gz_x500`（~2 kg）+ PX4 级联 Offboard。

| 步骤 | 做什么 |
| --- | --- |
| 限幅对齐 | 保持 `safety.json`：水平 ≤1.48 m/s，垂直 ≤0.8，偏航 ≤1.4 |
| 阶跃辨识 | 悬停→1.0 m/s 水平阶跃，拟合一阶滞后 → 回填 `response_time_s` / `brake_accel_m_s2` |
| 机型选择 | 优先接近蜂鸟质量/力臂的机架；若固定 x500，需在 SITL 用辨识后的等效限幅重评 MAPPO |
| 捕获半径 | 继续逻辑球 `body=0.3 / contact=0.6`，与网格解耦 |

标定清单仍以 [`SIM2REAL_SINGLE_UAV.md`](SIM2REAL_SINGLE_UAV.md)「飞行标定清单」为准。

## 3. 感知真接（Livox / VIO）

| 话题 | 含义 | 坐标系 |
| --- | --- | --- |
| `/sage/target_track` | 逃逸机航迹 | 世界 ENU |
| `/sage/obstacle_slots` | 本机最近障碍 | **本机相对**（ego−center） |
| `/sage/cylinder_world` | 可选全局柱 | 世界 ENU |

策略侧禁止订阅仿真真值。Stub：

```bash
python -m ros2_bridge.livox_track_bridge --dry-run
# 实装：Livox 聚类 → 圆柱拟合 + VIO 位姿 → 填上述话题
```

SITL 当前用 `evader_odom_bridge` 作真值源，经 **每机 MID-360 代理** 后再进 Actor（不是直通真值）。

## 建议顺序

1. 跑通 `run_mappo_sitl_eval.sh`（≥5 局）并固化 summary  
2. 单机室外：Offboard + 安全层 + RC 接管 + 围栏  
3. 接 Livox/VIO → 替换 stub  
4. 真机阶跃标定 → 更新 `safety.json`  
5. 再上 3v1 场地
