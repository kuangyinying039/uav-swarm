# 全算法终评说明（2026-11-25）

在统一场景与统一评测协议下，比较规则制导基线与学习策略（BC → RL）在三维多机追逃任务上的表现。

## 评测协议

| 项 | 设定 |
| --- | --- |
| 场景 | PEG full：16 静圆柱 + 3 动障，自由三维飞行 |
| 感知 | 本机 MID-360 航迹（策略不读仿真目标真值） |
| 出生 | `one_side`：目标侧交接三角形，8–10 m，初始可见 |
| 控制 | 策略输出意图速度 → 同一半空间刹车安全层 |
| 难度 | medium / hard / severe（AEG 水平/垂直速度档） |
| 局数 | 每方法每难度 **200** 局 |
| 种子 | `seed_start = 4000000`（全部方法共用） |
| 指标 | 捕获率、终局碰撞率、平均捕获步数、超时数、逃逸成功数（goal）、过程障碍/队友接触率 |

学习策略 checkpoint：

- BC：`results/bc-orca-300/bc_orca.pt`
- MAPPO：`results/mappo-bc-rl/mappo_eval.pt`
- MATD3：`results/matd3-bc-rl/matd3_eval.pt`

复现命令：

```bash
cd configurable-pursuit && source ./activate.sh
python -u -m parallel.examples.final_all_algo_eval \
  --episodes 200 --env-width 100 --seed 4000000 \
  --levels medium hard severe \
  --output ../results/final-all-algo-200
```

原始结果：`results/final-all-algo-200/{summary.json,table.csv,table.md}`

## 主结果（捕获率）

| method | medium | hard | severe |
| --- | ---: | ---: | ---: |
| APF | 0.665 | 0.780 | 0.785 |
| FRPN | 0.280 | 0.250 | 0.280 |
| ORCA | 0.675 | 0.655 | 0.605 |
| CBF-QP | 0.655 | 0.555 | 0.665 |
| MPC | 0.640 | 0.745 | 0.615 |
| BC-ORCA | 0.585 | 0.670 | 0.425 |
| MAPPO | **0.795** | **0.830** | **0.805** |
| MATD3 | 0.565 | 0.680 | 0.420 |

## 结果解读

1. MAPPO 在三档难度上捕获率最高（约 0.80–0.83），相对最强规则基线仍有稳定优势。
2. MATD3 未能稳定超过 BC；severe 上与 BC 同落到约 0.42，失败多为逃逸成功（goal），而非大量碰撞终止。
3. 规则基线差异大：FRPN 三档约 0.25–0.28；APF 在 hard/severe 较强；ORCA 在 medium 最强，但随难度上升捕获下降。
4. 终局碰撞率普遍很低（大多 ≤ 2%），执行端统一过安全层；过程障碍接触率更高，二者应分开报告。
5. 相对 BC/MATD3，MAPPO 超时更多、goal 更少，更偏向主动拦截而非被动拖延。

## 边界

- 结果来自仿真、几何 MID-360 代理、脚本化逃逸机与全连接通信假设，不能外推为真机安全性结论。
- 学习法均从同一 ORCA-BC 出发；MAPPO 与 MATD3 的差异主要来自算法骨干与 offline-to-online 稳定化，而非不同示范来源。
- 大体积 RL 权重默认不入库；复现主表可直接使用本目录已冻结的 JSON / CSV。
