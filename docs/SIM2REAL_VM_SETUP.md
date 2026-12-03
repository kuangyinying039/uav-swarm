# 虚拟机（PX4 + Gazebo）Sim2Real / SITL 拉取说明

仓库：`https://github.com/kuangyinying039/uav-swarm`  
分支：`main`

Isaac Sim **不能**替代 PX4+Gazebo。虚拟机只跑 **Offboard 软件在环**；训练仍在 Isaac 服务器。

---

## 虚拟机需要哪些内容

克隆**整个仓库**最省事（体积可控；大训练 log 已被 gitignore）。  
上机后**真正会用到**的是下面这些路径：

### 必用（软件在环）

| 路径 | 用途 |
| --- | --- |
| `configurable-pursuit/ros2_bridge/` | Offboard 状态机、假目标、策略节点 |
| `configurable-pursuit/parallel/env/` | `velocity_shield`、`perception_protocol`、`safety_config` 等 |
| `configurable-pursuit/parallel/config/safety.json` | 限幅 / 刹车 / 320 决策步协议 |
| `configurable-pursuit/parallel/training/hetero.py` | 观测与 Actor 结构（导出加载需要） |
| `configurable-pursuit/parallel/training/mappo.py` | `Actor` / `unit_to_command` |
| `configurable-pursuit/parallel/tools/export_policy.py` | 可选：在 VM 上重导出 |
| `results/mappo-bc-rl/export/policy_mean_command.ts` | **机载/SITL 推理权重（TorchScript）** |
| `results/mappo-bc-rl/export/actor_cpu.pt` | 备用 CPU 权重 |
| `results/mappo-bc-rl/export/export_meta.json` | 导出元数据 |
| `docs/SITL_CHECKLIST.md` | 启动步骤 |
| `docs/SIM2REAL_SINGLE_UAV.md` | 协议与话题 |
| `docs/SIM2REAL_VM_SETUP.md` | 本文 |

### 不用拷进虚拟机运行时的

- Isaac / OmniDrones / `configurable-pursuit/runtime/`
- 大规模 `results/*` 评测表（teacher-compare、消融等）
- 论文稿 `docs/SAGE_Pursuit_paper_revised.md`

---

## 在虚拟机里怎么 git

```bash
# 1) 克隆
git clone git@github.com:kuangyinying039/uav-swarm.git
# 或 HTTPS：
# git clone https://github.com/kuangyinying039/uav-swarm.git

cd uav-swarm
git checkout main
git pull

# 2) 确认导出权重在
ls -lh results/mappo-bc-rl/export/policy_mean_command.ts
ls -lh results/mappo-bc-rl/mappo_eval.pt   # 可选备用

# 3) Python（不要用 Isaac conda）
python3 -m venv ~/sage-venv
source ~/sage-venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy

# 4) ROS 2 + px4_msgs（按你 VM 已有环境）
source /opt/ros/$ROS_DISTRO/setup.bash
# 若 px4_msgs 在工作空间：
# source ~/px4_ros_com_ws/install/setup.bash

cd configurable-pursuit
export PYTHONPATH=$PWD:$PYTHONPATH

# 5) 无 PX4 先自检
./ros2_bridge/scripts/sitl_preflight_check.sh
```

然后按 [`SITL_CHECKLIST.md`](SITL_CHECKLIST.md) 启动：

1. PX4 SITL + Gazebo  
2. Micro XRCE Agent  
3. `python -m ros2_bridge.fake_target_node ...`  
4. `python -m ros2_bridge.policy_offboard_node --auto-start --no-policy`  
5. 再开带 `--torchscript` 的策略节点  

TorchScript 绝对路径示例：

```bash
python -m ros2_bridge.policy_offboard_node \
  --auto-start \
  --torchscript $HOME/uav-swarm/results/mappo-bc-rl/export/policy_mean_command.ts \
  --takeoff-height-m 2.0
```

---

## 只要“最小目录”时（可选 sparse）

若磁盘极紧，可用 sparse-checkout（仍建议全量 clone）：

```bash
git clone --filter=blob:none --sparse git@github.com:kuangyinying039/uav-swarm.git
cd uav-swarm
git sparse-checkout set \
  configurable-pursuit \
  results/mappo-bc-rl \
  docs/SITL_CHECKLIST.md \
  docs/SIM2REAL_SINGLE_UAV.md \
  docs/SIM2REAL_VM_SETUP.md \
  .gitignore README.md
```

注意：`configurable-pursuit/parallel` 下训练模块有相互 import，不要只 checkout `ros2_bridge` 单目录。

---

## 更新权重后

在 Isaac 训练机重新导出并 push 后，虚拟机：

```bash
cd ~/uav-swarm
git pull
ls -lh results/mappo-bc-rl/export/policy_mean_command.ts
```
