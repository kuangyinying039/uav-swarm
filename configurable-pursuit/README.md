# 并行无人机追逃环境

在 Isaac Sim 中搭建并行多机追逃：1 架逃逸机 E、可配置数量追捕机 P、静障碍 S 与动障碍 D。环境负责物理、场景、观测、奖励与终止；外部策略控制追捕机（或全部飞机）。训练与终评入口见仓库根目录 [`README.md`](../README.md)。

## 快速开始

需要 Linux、NVIDIA GPU、Isaac Sim 4.1 与对应 OmniDrones。在本目录激活依赖后做短程自检：

```bash
cd configurable-pursuit
source ./activate.sh

python -m parallel.examples.run --mode check --num-envs 128 --steps 12 \
  --output runtime/first-check
```

`runtime/first-check/result.json` 中 `status=passed` 表示通过。输出目录须为新目录。可写缓存默认在 `runtime/isaac-kit/`，勿与其他项目并发共用。

自定义依赖路径：

```bash
export OMNIDRONES_ACTIVATE=/path/to/activate-omnidrones.sh
export OMNIDRONES_SOURCE=/path/to/OmniDrones
source ./activate.sh
```

`OMNIDRONES_SOURCE` 下应存在 `examples/demo.yaml`。

## 目录

| 位置 | 内容 |
| --- | --- |
| `activate.sh` | 选择已安装依赖，不安装软件 |
| `parallel/config/` | environment / pursuer / visualization |
| `parallel/env/` | 场景、物理、MID-360、奖励、安全层 |
| `parallel/training/` | hetero、EPN、AEG、MAPPO、MATD3 |
| `parallel/examples/` | 自检、演示、BC、规则基线、终评 |
| `parallel/tools/` | 策略导出（TorchScript）等 |
| `ros2_bridge/` | 单机 PX4 Offboard + Gazebo 楼宇世界 / 场景发布 |
| `parallel/strategies/` | 规则追捕策略 |

Sim2Real（320 决策步 / 单机）说明见仓库 [`docs/SIM2REAL_SINGLE_UAV.md`](../docs/SIM2REAL_SINGLE_UAV.md)。  
完整 4 机策略仿真路径见 [`docs/FULL_STACK_SIM_PATH.md`](../docs/FULL_STACK_SIM_PATH.md)（主路径为 Isaac）。

## 配置要点

三份 JSON 分别描述仿真/场景/任务/奖励/观测、追捕机出生与规则策略、可视化。加载器会校验结构与未知字段。默认物理步长与决策周期由 `radar5_contract` 与环境配置共同约束；PEG 主实验使用自由三维、MID-360 感知与统一半空间刹车。

飞机轴为 `[E,P]`。观测槽位与真实数量独立：追捕机默认保留前三槽；障碍保留最近可见对象槽位。

## 演示

```bash
# 单局规则逃逸机演示（可选录像）
python -m parallel.examples.demo --headless --record --episodes 1 --seed 41
```

## 训练与评测

```bash
# ORCA 行为克隆
python -m parallel.examples.bc_orca --teacher orca --output ../results/bc-orca-300

# BC → MAPPO
python -m parallel.training.mappo \
  --teacher none --from-bc ../results/bc-orca-300/bc_orca.pt \
  --num-envs 128 --rl-steps 5000000 --perception mid360 --scene full \
  --output ../results/mappo-bc-rl

# 全算法终评
python -u -m parallel.examples.final_all_algo_eval \
  --episodes 200 --env-width 100 --seed 4000000 \
  --output ../results/final-all-algo-200
```

## 限制

短程 `check` / `bench` 只做有界验收，不能推断任意密度或长期训练都稳定。安全层处理静障碍与边界硬约束，不单独保证任意多体接触情形。正式算法结论以根目录 README 与 `docs/FINAL_ALL_ALGO_EVAL.md` 为准。
