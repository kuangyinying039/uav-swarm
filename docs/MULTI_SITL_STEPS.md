# 多机 PX4 SITL 详细步骤（3 追捕 + 假目标 / 可选第 4 架）

适用：`kyy@wb-server`，已能单机 `make px4_sitl gz_x500`，且装好 ROS 2 Humble、`px4_msgs`、`micro-xrce-dds-agent`。

目标：Gazebo 里同时出现多架 `x500`，ROS 话题为 `/px4_N/fmu/...`，再接 `multi_policy_offboard_node`。

---

## 一键启动（推荐）

先停掉旧的单机/多机 SITL，然后：

```bash
bash /srv/data/projects/kyy/xieton/repro/configurable-pursuit/ros2_bridge/scripts/run_multi_sitl_all.sh --with-qgc
```

一条命令会后台拉起：`sage_cylinders` 圆柱世界 → XRCE → **4 架真 x500**（`px4_0` 逃逸 + `px4_1..3` 追捕）→ 逃逸里程计桥 → 三机 Offboard+策略 → 可选 **QGroundControl**。

可视化说明见 [`MULTI_SITL_VISUAL.md`](MULTI_SITL_VISUAL.md)。

```bash
# 只起飞、不起策略
bash .../run_multi_sitl_all.sh --no-policy

# 结束
bash .../run_multi_sitl_all.sh --stop
```

日志在 `~/sage-runs/multi-sitl/`。若仍解锁失败，到各 `px4_*.log` 对应的交互 `pxh>`（或重启后手动）执行 `param set NAV_DLL_ACT 0` 与 `param set COM_ARM_ODID 0`。

下面是同一流程的**分终端版**（调试用）。

---

## 0. 开始前

1. **停掉**旧的单机 SITL（跑着 `make px4_sitl gz_x500` 的窗口 `Ctrl+C`，Gazebo 一并关掉）。
2. 确认二进制存在：

```bash
test -x ~/PX4-Autopilot/build/px4_sitl_default/bin/px4 && echo PX4_OK
command -v micro-xrce-dds-agent
test -f /srv/data/projects/kyy/xieton/repro/configurable-pursuit/ros2_bridge/gazebo/sage_cylinders.sdf && echo WORLD_OK
```

3. 每个终端都先：

```bash
source ~/.bashrc
cd ~/PX4-Autopilot
```

建议开 **至少 6 个终端**：XRCE ×1、PX4×3（追捕）、场景×1、策略×1。逃逸先用假目标话题，不必第 4 架飞控。

---

## 1. 终端 A — Micro XRCE Agent（先开）

```bash
micro-xrce-dds-agent udp4 -p 8888
```

成功：进程不退出。后面每台 PX4 连上会出现 `create client` / session 日志。

---

## 2. 终端 B — 第 1 架追捕（会启动 Gazebo）

**第一架不要加 `PX4_GZ_STANDALONE`**，由它拉起 gz-server。

可选：圆柱世界（路径按你机器）：

```bash
export PX4_GZ_WORLD=/srv/data/projects/kyy/xieton/repro/configurable-pursuit/ros2_bridge/gazebo/sage_cylinders
```

若 PX4 只认「世界名」不认绝对路径，可先不用该变量，用默认 `default` 空地；圆柱世界可后接。

启动（实例 `-i 1` → 默认 `MAV_SYS_ID=2`，话题命名空间我们强制为 `px4_1`）：

```bash
cd ~/PX4-Autopilot
PX4_SYS_AUTOSTART=4001 \
PX4_SIM_MODEL=gz_x500 \
PX4_GZ_MODEL_POSE="0,9,0.3" \
PX4_UXRCE_DDS_NS=px4_1 \
./build/px4_sitl_default/bin/px4 -i 1
```

成功判定：

- Gazebo 窗口出现，有一架 `x500_1`（或类似名）
- 终端出现 `pxh>`
- 可先设（与单机相同，避免 GCS/ODID 拦解锁）：

```text
param set NAV_DLL_ACT 0
param set COM_ARM_ODID 0
```

---

## 3. 终端 C — 第 2 架追捕

```bash
cd ~/PX4-Autopilot
PX4_GZ_STANDALONE=1 \
PX4_SYS_AUTOSTART=4001 \
PX4_SIM_MODEL=gz_x500 \
PX4_GZ_MODEL_POSE="-3,8,0.3" \
PX4_UXRCE_DDS_NS=px4_2 \
./build/px4_sitl_default/bin/px4 -i 2
```

`pxh>` 里同样：

```text
param set NAV_DLL_ACT 0
param set COM_ARM_ODID 0
```

---

## 4. 终端 D — 第 3 架追捕

```bash
cd ~/PX4-Autopilot
PX4_GZ_STANDALONE=1 \
PX4_SYS_AUTOSTART=4001 \
PX4_SIM_MODEL=gz_x500 \
PX4_GZ_MODEL_POSE="3,8,0.3" \
PX4_UXRCE_DDS_NS=px4_3 \
./build/px4_sitl_default/bin/px4 -i 3
```

同样设置 `NAV_DLL_ACT` / `COM_ARM_ODID`。

Gazebo 里应能看到 **3 架** 四旋翼，大致在北侧一字排开。

---

## 5. 终端 E — 确认 ROS 话题

```bash
source ~/.bashrc
source ~/sage-venv/bin/activate   # 若你平时这样用 ROS/Python
ros2 topic list | grep -E 'px4_[123]/fmu'
```

应能看到类似：

```text
/px4_1/fmu/out/vehicle_odometry
/px4_1/fmu/out/vehicle_status_v5
/px4_2/fmu/out/vehicle_odometry
...
/px4_3/fmu/in/trajectory_setpoint
```

抽检：

```bash
ros2 topic echo /px4_1/fmu/out/vehicle_odometry --once
ros2 topic echo /px4_2/fmu/out/vehicle_status_v5 --once
```

**没有 `/px4_N`：** 检查 XRCE 是否在跑、是否设置了 `PX4_UXRCE_DDS_NS`。  
若误用了默认命名，可能是 `/uav_1/...`，把下面策略节点的 `--vehicles` 改成对应名字，或重启 PX4 并带上 `PX4_UXRCE_DDS_NS`。

---

## 6. 终端 F — 假目标 / 场景（逃逸机先用话题）

```bash
source ~/.bashrc
source ~/sage-venv/bin/activate
cd /srv/data/projects/kyy/xieton/repro/configurable-pursuit
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# 简单：固定逃逸点
python -m ros2_bridge.fake_target_node --mode static_world --world-xyz 0 -8 2

# 或：带楼柱障碍槽的布局发布
# python -m ros2_bridge.scene_publisher_node --mode evader_spawn
```

---

## 7. 终端 G — 三机 Offboard + 策略

先只验证解锁起飞（不起策略）：

```bash
source ~/.bashrc
source ~/sage-venv/bin/activate
cd /srv/data/projects/kyy/xieton/repro/configurable-pursuit
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

python -m ros2_bridge.multi_policy_offboard_node \
  --vehicles px4_1:0,px4_2:1,px4_3:2 \
  --auto-start --no-policy --takeoff-height-m 2.0
```

成功：三机都爬升到约 2 m；可看：

```bash
ros2 topic echo /sage/px4_1/offboard_diag
ros2 topic echo /sage/px4_2/offboard_diag
```

再停掉节点，`Ctrl+C` 后接策略：

```bash
python -m ros2_bridge.multi_policy_offboard_node \
  --vehicles px4_1:0,px4_2:1,px4_3:2 \
  --auto-start \
  --torchscript /srv/data/projects/kyy/xieton/repro/results/mappo-bc-rl/export/policy_mean_command.ts \
  --takeoff-height-m 2.0
```

说明：`px4_N:role` 里 role 是 MAPPO 的 0/1/2；`target_system` 会按命名空间推成 `N+1`（与 SITL `MAV_SYS_ID` 一致）。

---

## 8.（可选）第 4 架真机身当逃逸机

再开一窗，**仍用 STANDALONE**：

```bash
cd ~/PX4-Autopilot
PX4_GZ_STANDALONE=1 \
PX4_SYS_AUTOSTART=4001 \
PX4_SIM_MODEL=gz_x500 \
PX4_GZ_MODEL_POSE="0,-8,0.3" \
PX4_UXRCE_DDS_NS=px4_0 \
./build/px4_sitl_default/bin/px4 -i 0
```

逃逸可先手动 `commander takeoff`，或以后单独写逃逸节点。策略节点仍只绑 `px4_1..3`；假目标可改为跟踪 `/px4_0/fmu/out/vehicle_odometry`（尚未实现，当前继续用假目标即可）。

---

## 参数速查

| 实例 `-i` | 建议 `PX4_UXRCE_DDS_NS` | `MAV_SYS_ID` | `--vehicles` 片段 |
| ---: | --- | ---: | --- |
| 1 | `px4_1` | 2 | `px4_1:0` |
| 2 | `px4_2` | 3 | `px4_2:1` |
| 3 | `px4_3` | 4 | `px4_3:2` |

- 第一架：**无** `PX4_GZ_STANDALONE`
- 后续架：**有** `PX4_GZ_STANDALONE=1`
- `PX4_GZ_MODEL_POSE="x,y,z"`（米；也可 `"x,y,z,roll,pitch,yaw"`）

---

## 常见问题

| 现象 | 处理 |
| --- | --- |
| 第二架起不来 / 连不上 Gazebo | 确认第一架没加 STANDALONE，且仍在跑 |
| 只有 `/fmu/...` 没有 `/px4_N` | 忘了 `PX4_UXRCE_DDS_NS`，或看的是 `-i 0` 默认无前缀 |
| 话题在 `/uav_1` | 未设 NS 时的默认；改 NS 重启，或把 `--vehicles` 改成 `uav_1:0,...` |
| `arm_timeout` | 每架 `pxh>` 设 `NAV_DLL_ACT 0`、`COM_ARM_ODID 0`；Gazebo 勿暂停 |
| 解锁命令无效 | `target_system` 必须是 instance+1；用仓库里已改过的 `multi_policy_offboard_node` |
| 机器卡 | 4 机 + GUI 很吃 CPU；可先 2 机（只开 `-i 1,2`） |

---

## 建议验收顺序

1. 3 机出现在 Gazebo  
2. `ros2 topic list` 有三套 `/px4_N/fmu/out/vehicle_odometry`  
3. `--no-policy --auto-start` 三机起飞悬停  
4. 接 TorchScript，假目标有效，停假目标后 failsafe 零速  

完成第 3 步即可认为多机 SITL 控制链路打通；第 4 步才是多机策略在环。
