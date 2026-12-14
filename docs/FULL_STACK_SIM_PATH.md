# 完整策略仿真路径：4 机 + 圆柱/圆盘障碍

## 结论先说

| 目标 | 推荐平台 | 状态 |
| --- | --- | --- |
| **完整策略语义**（3 追 + 1 逃 + 16 静柱 + 3 动盘 + MID-360 + MAPPO） | **Isaac Sim 4.1 + OmniDrones** | 仓库已具备；用脚本一键冒烟 |
| **单机 Offboard 软件在环** | PX4 SITL + Gazebo + ROS 2 | **已通**（见 [`SITL_SINGLE_UAV_PASSED.md`](SITL_SINGLE_UAV_PASSED.md)） |
| **多机 PX4 + 圆柱 Gazebo**（实机前中间层） | Gazebo Harmonic + 多实例 PX4 | `sage_cylinders` 世界与启动骨架已加；多机 Offboard 节点待接 |

**不要用「在 Gazebo 里重训一遍」替代 Isaac。** 算法保真度在 Isaac；Gazebo/PX4 负责控制链路与实机接口。

---

## 阶段 0 — 已完成：单机 SITL

已验证：XRCE、`/fmu` 话题、Offboard 解锁起飞、TorchScript 策略、感知超时 failsafe。  
记录：[`SITL_SINGLE_UAV_PASSED.md`](SITL_SINGLE_UAV_PASSED.md)。

---

## 阶段 A — 立刻跑通「完整策略 + 仿真」（Isaac）【主路径】

场景对象（与训练一致）：

- 飞机 **4 架**：逃逸机 E ×1 + 追捕机 P ×3（`Hummingbird`）
- **静态圆柱 16 + 动态圆盘 3**（PEG / `environment.json` 雷达5 场景）
- 观测 64 维 × 3 追捕机；安全层半空间刹车

### A1. 冒烟（2 局 MAPPO）

在有 GPU、Isaac 可用的账号下：

```bash
cd /srv/data/projects/kyy/xieton/repro/configurable-pursuit
bash ros2_bridge/scripts/run_isaac_full_policy.sh
```

成功：`results/isaac-full-policy-smoke/` 下有评测输出，无 Python 崩溃。

### A2. 正式规模（可选）

```bash
source ./activate.sh
python -u -m parallel.examples.final_all_algo_eval \
  --episodes 200 --env-width 100 --seed 4000000 \
  --methods mappo --levels medium hard severe \
  --mappo-checkpoint ../results/mappo-bc-rl/mappo_eval.pt \
  --output ../results/final-mappo-full-rerun
```

### A3. 可视化演示

```bash
python -m parallel.examples.demo --headless --record --episodes 1 --seed 41
```

---

## 阶段 B — Gazebo 圆柱世界（视觉 / 碰撞对齐）【已落地资产】

| 文件 | 作用 |
| --- | --- |
| `configurable-pursuit/ros2_bridge/gazebo/sage_cylinders.json` | 固定 16+3 圆柱布局 + 出生点 |
| `.../gazebo/sage_cylinders.sdf` | Gazebo Harmonic 世界（可见圆柱） |
| `.../scripts/launch_gz_sage_world.sh` | 只开世界 |
| `.../scene_publisher_node.py` | 把圆柱/目标发成 `/sage/obstacle_slots` + `/sage/target_track` |

```bash
# 终端：只看圆柱世界
bash configurable-pursuit/ros2_bridge/scripts/launch_gz_sage_world.sh

# 或接单机 SITL：先 px4 gz，再
python -m ros2_bridge.scene_publisher_node --mode evader_spawn
python -m ros2_bridge.policy_offboard_node --auto-start \
  --torchscript results/mappo-bc-rl/export/policy_mean_command.ts \
  --takeoff-height-m 2.0
```

说明：Gazebo 圆柱是真碰撞体；发给策略的障碍槽与 `velocity_shield` 契约一致。

---

## 阶段 C — 四机 PX4 SITL（实机前）

**逐步操作手册：** [`MULTI_SITL_STEPS.md`](MULTI_SITL_STEPS.md)

```bash
bash configurable-pursuit/ros2_bridge/scripts/launch_px4_multi_sitl.sh
# 或直接启动某一架：bash .../launch_px4_multi_sitl.sh --run 1
```

计划步骤：

1. `gz sim` 加载 `sage_cylinders.sdf`
2. 启动 4 个 `px4 -i 0..3`，不同 `PX4_GZ_MODEL_POSE` / `PX4_UXRCE_DDS_NS=px4_N`
3. XRCE Agent；ROS 话题变为 `/px4_N/fmu/...`
4. **已实现骨架** `ros2_bridge/multi_policy_offboard_node.py`：3 个追捕共享 MAPPO，话题 `/px4_N/fmu/...`，队友槽用真实相对位姿
5. 逃逸机：脚本目标（`scene_publisher_node` / `fake_target_node`）或第 4 架 `--no-policy` 占位
6. 联调：XRCE + 4×`px4 -i` + `sage_cylinders` 世界；统一 failsafe / 禁飞区仍待飞测

```bash
# FSM dry-run（无 ROS）
python -m ros2_bridge.multi_policy_offboard_node --dry-run-fsm

# 有多机 SITL 后：
python -m ros2_bridge.multi_policy_offboard_node \
  --vehicles px4_1:0,px4_2:1,px4_3:2 \
  --auto-start \
  --torchscript ../results/mappo-bc-rl/export/policy_mean_command.ts
```

---

## 阶段 D — 真机

仅在阶段 0 +（建议）阶段 C 单机/多机台架通过后：拆桨系留 → 单机速度阶跃 → 再谈多机。
