# 多无人机协同追逃（PEG）

三维四旋翼 **3 追 1** 追逃实验代码。追捕机只用本机 MID-360 几何航迹（不用仿真目标真值），意图速度统一经过半空间刹车安全层后再交给 Lee 位置内环。现行主线在 `configurable-pursuit/`。

## 算法流程与原理

```mermaid
flowchart LR
  ORCA[ORCA教师] --> BC[行为克隆]
  BC --> RL[MAPPO或MATD3]
  Obs[异构图观测与EPN] --> RL
  AEG[AEG难度课程] --> RL
  RL --> Intent[刹车前意图]
  Intent --> Safety[半空间安全层]
  Safety --> Lee[Lee内环]
```

1. **场景与控制**  
   一场 1 架逃逸机对 3 架 Hummingbird。物理步长 0.02 s，高层每 0.2 s 输出一次世界系速度与偏航角速度。场地含 16 根静圆柱与 3 个运动圆盘；逃逸机由 `goal_avoid` 驱动并垂直躲避追捕机。捕获定义为任一存活追捕机与逃逸机三维机体接触。

2. **观测**  
   每架追捕机用自己的雷达航迹构图：本机、目标航迹、队友、最近障碍节点。队友位速共享；任务目标点不进图。EPN 用过去 10 步航迹预测逃逸机未来 5 步位置，写入目标节点；推理不读真值。

3. **安全执行**  
   网络输出的是刹车前意图。学员与教师共用同一刹车器，再发给内环。模仿标签与策略概率/价值都对齐「刹车前意图」，避免学成刹车器本身。

4. **学习管线**  
   - 用 ORCA 采集成功示范，行为克隆得到 BC 策略；  
   - 冻结 BC 后分别用 MAPPO / MATD3 做 offline-to-online 强化学习；  
   - 训练期 AEG 按近期捕获率在 medium / hard / severe 三档逃逸速度间调度。

5. **评测**  
   规则基线（APF / FRPN / ORCA / CBF / MPC）与学习策略共用同一场景、同一安全层、同一批种子，保证可比。

## 仓库结构

```text
configurable-pursuit/     # PEG 并行环境、规则基线、BC / MAPPO / MATD3
  parallel/env/           # 场景、MID-360、奖励、安全层
  parallel/training/      # hetero / EPN / AEG / mappo / matd3
  parallel/examples/      # BC 采集、终评、演示
docs/FINAL_ALL_ALGO_EVAL.md
results/final-all-algo-200/   # 冻结主表
results/bc-orca-300/          # ORCA-BC 权重与报告
results/mappo-bc-rl/          # MAPPO 终测摘要
results/matd3-bc-rl/          # MATD3 终测摘要
cooperative_search_env.py     # 协同搜索（TPM）模块，独立于 PEG 主线
tpm_search_base_env.py
pursuit_evasion_env.py        # 搜索后的二维追逃交接环境
target_tracker.py
```

环境层细节见 [`configurable-pursuit/README.md`](configurable-pursuit/README.md)。评测协议与完整分析见 [`docs/FINAL_ALL_ALGO_EVAL.md`](docs/FINAL_ALL_ALGO_EVAL.md)。

## 环境依赖

- Linux + NVIDIA GPU  
- Isaac Sim 4.1 + 对应 OmniDrones 源码  
- 通过 `configurable-pursuit/activate.sh` 选择本机已安装的依赖；也可显式指定：

```bash
export OMNIDRONES_ACTIVATE=/path/to/activate-omnidrones.sh
export OMNIDRONES_SOURCE=/path/to/OmniDrones
```

## 快速使用

```bash
cd configurable-pursuit
source ./activate.sh

# 环境短程自检（不训练）
python -m parallel.examples.run --mode check --num-envs 128 --steps 12 \
  --output runtime/first-check

# ORCA 行为克隆
python -m parallel.examples.bc_orca \
  --teacher orca --output ../results/bc-orca-300

# 从 BC 热启动 MAPPO（示例）
python -m parallel.training.mappo \
  --teacher none --from-bc ../results/bc-orca-300/bc_orca.pt \
  --num-envs 128 --rl-steps 5000000 --perception mid360 --scene full \
  --output ../results/mappo-bc-rl

# 复现 8 方法 × 3 难度终评主表
python -u -m parallel.examples.final_all_algo_eval \
  --episodes 200 --env-width 100 --seed 4000000 \
  --levels medium hard severe \
  --output ../results/final-all-algo-200
```

仓库已附带冻结的终评摘要与 ORCA-BC 权重。MAPPO / MATD3 的 `.pt` 体积较大，默认不纳入版本库；本地有权重时可直接跑终评脚本。

## 主结果（捕获率）

协议：PEG full + MID-360 + `one_side` 出生 + 统一安全层；每方法每难度 200 局，`seed_start=4000000`。

| method | medium | hard | severe |
|--------|-------:|-----:|-------:|
| APF | 0.665 | 0.780 | 0.785 |
| FRPN | 0.280 | 0.250 | 0.280 |
| ORCA | 0.675 | 0.655 | 0.605 |
| CBF-QP | 0.655 | 0.555 | 0.665 |
| MPC | 0.640 | 0.745 | 0.615 |
| BC-ORCA | 0.585 | 0.670 | 0.425 |
| MAPPO | **0.795** | **0.830** | **0.805** |
| MATD3 | 0.565 | 0.680 | 0.420 |

原始表：[`results/final-all-algo-200/`](results/final-all-algo-200/)。

## 说明

本仓库面向仿真实验复现与方法对照。结果建立在几何 MID-360 代理、脚本化逃逸机与全连接通信假设上，不能直接当作真机安全性结论。根目录协同搜索模块与 PEG 训练管线相互独立，使用时按各自入口即可。
