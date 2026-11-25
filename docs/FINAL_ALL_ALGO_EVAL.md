# 全算法终评说明与分析（2026-11-25）

## 1. 实验目的

在统一场景与统一评测协议下，比较规则制导基线与学习策略（BC → RL）在三维多机追逃任务上的表现，为论文主结果表提供可复现数据。

## 2. 评测协议

| 项 | 设定 |
| --- | --- |
| 场景 | PEG full：16 静圆柱 + 3 动障，自由三维飞行 |
| 感知 | 本机 MID-360 航迹（无仿真目标真值作策略输入） |
| 出生 | `one_side`：目标侧交接三角形，8–10 m，初始可见 |
| 控制 | 策略输出意图速度 → **同一半空间刹车安全层** |
| 难度 | medium / hard / severe（AEG 水平/垂直速度档） |
| 局数 | 每方法每难度 **200** 局 |
| 种子 | `seed_start = 4000000`（全部方法共用） |
| 指标 | 捕获率、终局碰撞率、平均捕获步数、超时数、逃逸成功数（goal）、过程障碍/队友接触率等 |

学习策略 checkpoint：

- BC：`results/bc-orca-300/bc_orca.pt`（ORCA 行为克隆）
- MAPPO：`results/mappo-bc-rl/mappo_eval.pt`（冻结 BC 后 RL）
- MATD3：`results/matd3-bc-rl/matd3_eval.pt`（冻结 BC 后 RL）

评测入口：

```bash
cd configurable-pursuit && source ./activate.sh
python -u -m parallel.examples.final_all_algo_eval \
  --episodes 200 --env-width 100 --seed 4000000 \
  --levels medium hard severe \
  --output ../results/final-all-algo-200
```

原始结果：`results/final-all-algo-200/{summary.json,table.csv,table.md}`

## 3. 主结果（捕获率）

| method | medium | hard | severe |
| --- | ---: | ---: | ---: |
| APF | 0.665 | 0.780 | 0.785 |
| FRPN | 0.280 | 0.250 | 0.280 |
| ORCA | 0.675 | 0.655 | 0.605 |
| CBF-QP | 0.655 | 0.555 | 0.665 |
| MPC | 0.640 | 0.745 | 0.615 |
| BC-ORCA | 0.585 | 0.670 | 0.425 |
| **MAPPO** | **0.795** | **0.830** | **0.805** |
| MATD3 | 0.565 | 0.680 | 0.420 |

## 4. 简要分析

1. **MAPPO 在三档难度上均为最高捕获率（约 80–83%）**，相对最强规则基线（medium 上 ORCA 0.675；hard/severe 上 APF 约 0.78）仍有稳定优势。说明在 MID-360 局部航迹 + 共享安全层的设定下，on-policy 微调能够学到超越教师/规则的协同拦截策略。
2. **MATD3 未能稳定超过 BC，severe 上与 BC 同跌至约 0.42**。捕获失败主要转为逃逸成功（goal 数高、超时少），表现为策略偏保守或难以在高速逃逸下完成合围，而非大量碰撞终止。
3. **规则基线内部差异大**：FRPN 三档均约 0.25–0.28，明显落后；APF 在 hard/severe 上意外强势；ORCA 在 medium 上是最强规则方法，但随难度上升捕获下降。
4. **终局碰撞率普遍很低（大多 ≤ 2%）**，因为执行端统一过安全层。过程中的障碍接触率（`pursuer_obstacle_collision_rate`）更高（约 3–20%），论文中应区分「终局碰撞」与「过程接触/安全层干预」。
5. **MAPPO 的超时相对 BC/MATD3 更多、goal 更少**：它更倾向「拖到超时也不让逃逸进门」之外的主动拦截，但平均捕获步数并不显著更短，论文可讨论成功模式（快捕 vs 防逃逸）。

## 5. 论文写作时建议强调的边界

- 本表是 **仿真、几何 MID-360 代理、脚本化逃逸机、全连接通信假设** 下的结果，不能外推为真实飞行安全性结论。
- 学习法均从 **同一 ORCA-BC** 出发；MATD3/MAPPO 的差异主要来自算法骨干与 O2O 稳定化，而非不同示范来源。
- Checkpoint 权重（`.pt`）因体积未进 git；本地路径见上表，复现评测只需 JSON 结果与评测脚本即可画主表。

## 6. 给 Codex 写论文用的指令（可直接复制）

见下一节；也可单独复制 `docs/PAPER_CODEX_PROMPT.md`。
