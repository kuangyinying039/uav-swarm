# MAPPO 模块消融实验设计（2026-11-25）

## 对照定义

全模型（已冻结）：`results/mappo-bc-rl`  
异构图 + ORCA-BC 热启动 + EPN + AEG + 半空间安全层，5M RL 步。

| 变体 | 含义 | 输出目录 |
| --- | --- | --- |
| full | 全模型 | `results/mappo-bc-rl` |
| pure | 去掉 BC、EPN、AEG（保留异构图+安全层） | `results/mappo-ablate-pure` |
| no_hetero | 扁平 MLP 替换 HeteroEncoder（需 flat BC） | `results/mappo-ablate-no-hetero` |
| no_bc | 去掉 BC 热启动与 KL 锚 | `results/mappo-ablate-no-bc` |
| no_epn | 预测特征置零且不更新 EPN | `results/mappo-ablate-no-epn` |
| no_aeg | 逃逸难度固定 medium | `results/mappo-ablate-no-aeg` |
| no_safety | 训练与执行绕过刹车安全层 | `results/mappo-ablate-no-safety` |
| full_safety_off | **同一** full 权重，仅评测时关安全层 | `results/mappo-safety-ablate-eval-200` |

训练预算与全模型对齐：`--rl-steps 5000000`，`--num-envs 128`，`--seed 41`。  
统一终评：每变体 × medium/hard/severe × 200 局，种子 `4000000`（与主表相同，便于 full 与主表 MAPPO 逐格对齐）。  
终局口径与主表一致：追捕机单机碰撞/失稳仅失效；逃逸机碰障/出界/失稳、全体追捕机失效、捕获、goal 或超时结束。  
新口径消融表：`results/mappo-ablation-eval-term-v2-200/`。

## 队列

```bash
bash queue_mappo_ablations.sh
# 或已启动的服务：
journalctl --user -u mappo-ablation-queue.service -f
```

预计墙钟：安全层评测约 40 分钟 + flat BC 约 1 小时 + 6 次训练各约 12–14 小时 ≈ **3–4 天**。

## 开关实现

`parallel.training.mappo`：`--no-epn` / `--no-aeg` / `--no-hetero` / `--no-safety` / `--ablation ...`  
Flat BC：`python -m parallel.examples.bc_orca --encoder flat --output results/bc-orca-flat-300`  
评测：`python -m parallel.examples.mappo_ablation_eval`

## 结果落盘

- 训练中：各 `results/mappo-ablate-*/{train.log,eval.json,mappo_eval.pt}`
- 安全层即时评测：`results/mappo-safety-ablate-eval-200/`
- 全部训完后总表：`results/mappo-ablation-eval-200/`（旧终局）
- 新终局口径总表：`results/mappo-ablation-eval-term-v2-200/`

## 新终局消融摘要（seed 4000000×200）

| 变体 | medium | hard | severe | avg cap | avg eva | avg all_down |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 0.795 | 0.710 | 0.665 | 0.723 | 0.012 | 0.000 |
| no_aeg | 0.795 | 0.780 | 0.705 | 0.760 | 0.022 | 0.000 |
| no_epn | 0.685 | 0.785 | 0.685 | 0.718 | 0.012 | 0.000 |
| no_hetero | 0.545 | 0.545 | 0.460 | 0.517 | 0.013 | 0.000 |
| no_bc | 0.360 | 0.420 | 0.400 | 0.393 | 0.008 | 0.000 |
| pure | 0.385 | 0.390 | 0.385 | 0.387 | 0.012 | 0.000 |
| no_safety | 0.750 | 0.755 | 0.715 | 0.740 | 0.012 | 0.182 |
| full_safety_off | 0.730 | 0.710 | 0.750 | 0.730 | 0.012 | 0.245 |
