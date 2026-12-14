# SAGE-Pursuit 终稿写作交接包

面向「专门写论文的智能体」：本文件给出**唯一口径、算法定义、结果解读、图表路径、Gazebo 边界与禁止写法**。正文草稿见 `docs/SAGE_Pursuit_paper_revised.md`。

---

## 1. 唯一主结果口径（禁止混表）

| 项目 | 规定 |
| --- | --- |
| 主表目录 | `results/final-all-algo-200-pre-rebuild/` |
| 摘要 JSON | `summary.pre-matd3-rebuild-20261127-174505.json` |
| 协议 | PEG full，MID-360，`one_side`，统一半空间刹车，200 局/方法/难度，`seed_start=4_000_000` |
| MAPPO | **0.795 / 0.830 / 0.805，等权 0.810** |
| 不要当作主表 | `final-all-algo-200`、`final-*-term-v2-*`、`final-all-algo-rerun-*`、`mappo-bc-rl-seed{42,43,44}` 评测 |

后续重训/复评有波动；正文只报上述冻结表。多种子若写入，必须单开小节并标明「非主表」。

---

## 2. 八方法定义（共享执行层）

全部方法：同一 MID-360 航迹观测 → 名义速度 \(a^{nom}\) → **同一**半空间刹车 \(S(\cdot)\) → Lee/植物。差异只在 \(a^{nom}\)。

| ID | 名称 | 类别 | 一句话机制 |
| --- | --- | --- | --- |
| 1 | APF | 规则 | 吸引−排斥势场合力 |
| 2 | FRPN | 规则 | 视线旋转率比例导引 + 速度修正 |
| 3 | ORCA | 规则 | 互惠速度障碍半平面上的可行速度 |
| 4 | CBF-QP | 规则 | \(\min\|v-v_{pref}\|^2\) + CBF/刹车半空间 |
| 5 | MPC | 规则 | ~1.6 s 滚动时域速度 QP |
| 6 | BC-ORCA | 模仿 | 冻结 BC，拟合**过滤前** ORCA 意图，无 RL |
| 7 | MAPPO | CTDE | ORCA-BC 热启 + 衰减 KL 锚 + Hetero + EPN + AEG；**clipped PPO（不是 TRPO）** |
| 8 | MATD3 | CTDE | 同观测/BC；Twin Critic + 确定性 Actor + MSE 锚 |

实现入口：`configurable-pursuit/parallel/examples/radar5_guidance.py`、`classical.py`、`parallel/training/mappo.py`、`matd3.py`、`bc_orca.py`。

---

## 3. 主表数字（写作可直接粘贴）

| 方法 | medium | hard | severe | avg |
| --- | ---: | ---: | ---: | ---: |
| APF | 66.5% | 78.0% | 78.5% | 74.3% |
| FRPN | 28.0% | 25.0% | 28.0% | 27.0% |
| ORCA | 67.5% | 65.5% | 60.5% | 64.5% |
| CBF-QP | 65.5% | 55.5% | 66.5% | 62.5% |
| MPC | 64.0% | 74.5% | 61.5% | 66.7% |
| BC-ORCA | 58.5% | 67.0% | 42.5% | 56.0% |
| **MAPPO** | **79.5%** | **83.0%** | **80.5%** | **81.0%** |
| MATD3 | 56.5% | 68.0% | 42.0% | 55.5% |

MAPPO 补充：severe goal 8.0%、timeout 9.5%；过程障碍接触 14.5/14.0/12.5%；安全完成率 73.5/76.0/74.0%；捕获决策步均值 54.2/59.5/58.3。

柱状图：`docs/figures/capture_rate_by_difficulty_zh.png`（中文）/ `_en.png`（英文）。

---

## 4. 消融（`full` 已锚定主表）

变体评测：`results/mappo-ablation-eval-term-v2-200-frozen/`。  
**`full` 行必须写主表 MAPPO（0.795/0.830/0.805/0.810）**，勿再用旧消融批次的 0.723。

| 变体 | med | hard | sev | avg | 相对 full 的要点 |
| --- | ---: | ---: | ---: | ---: | --- |
| full（主表） | 0.795 | 0.830 | 0.805 | 0.810 | 系统主结果 |
| no_aeg | 0.795 | 0.780 | 0.705 | 0.760 | ≈−5.0 pp；课程≠单调增益器 |
| no_epn | 0.685 | 0.785 | 0.685 | 0.718 | ≈−9.2 pp；条件性增益 |
| no_hetero | 0.545 | 0.545 | 0.460 | 0.517 | ≈−29.3 pp |
| no_bc | 0.360 | 0.420 | 0.400 | 0.393 | ≈−42 pp，goal↑ |
| pure | 0.385 | 0.390 | 0.385 | 0.387 | 同 no_bc 量级 |
| no_safety | 0.750 | 0.755 | 0.715 | 0.740 | 捕获仍高，过程接触/坠毁恶化 |
| full_safety_off | 0.730 | 0.710 | 0.750 | 0.730 | 同上 |

叙事顺序建议：先验（BC）→ 表征（hetero）→ 预测（EPN）→ 课程（AEG）→ 安全层（过程指标）。

---

## 5. 教师对照（ORCA vs APF）

路径：`results/teacher-compare-orca-vs-apf-200-frozen/`。  
**绝对率勿与主表逐格混用**；只谈表内相对关系。

核心结论：
- BC-APF 可强（avg≈0.675）但仍是局部势场可模仿性；
- ORCA→MAPPO 拉开拦截、severe goal↓；
- APF→MAPPO 硬档回退、goal↑；
- 「示范结构质量 > 有没有 BC」。

---

## 6. Gazebo / PX4 SITL（必须有图，但不是主表）

| 项 | 内容 |
| --- | --- |
| 作用 | 控制链路 / Offboard 部署验证 |
| 世界 | `ros2_bridge/gazebo/sage_cylinders.sdf`（16+3 柱） |
| 栈 | Gazebo Harmonic + PX4 SITL×4 + ROS 2 +（可选）QGC |
| 策略 | TorchScript `results/mappo-bc-rl/export/policy_mean_command.ts` |
| 录像包 | `results/sitl-mappo-gazebo-video-20261211/` |
| 成功例 | `gazebo_mappo_side_top_full.mp4`，日志 `captured` / `capture_id=2` |
| 失败例 | `gazebo_mappo_full_episode.mp4` 可为 `all_pursuers_crashed` |

### 推荐插图（已截帧）

| 文件 | 用途 |
| --- | --- |
| `docs/figures/gazebo/frame_t5.jpg` | 世界 + Entity Tree + 单机 |
| `docs/figures/gazebo/side_t12.jpg` | 侧上方飞行与圆柱 |
| `docs/figures/gazebo/ep_t40.jpg` | 多机在环 |
| `docs/figures/gazebo/preview_t25.jpg` | 俯视偏侧构型 |
| `docs/figures/gazebo/preview_end.jpg` / `last_frame.jpg` | 可选终局帧 |
| `docs/figures/figure1_peg_cylinders.png` | Isaac/PEG 场景示意（若用） |

### 禁止写法
- 「Gazebo 上达到 81% 捕获率」
- 「与 Isaac MID-360 感知完全一致」
- 「已完成真机验证」
- 用 SITL 一两局替换 200×3 统计

文档索引：`docs/SITL_SINGLE_UAV_PASSED.md`、`MULTI_SITL_STEPS.md`、`MULTI_SITL_VISUAL.md`、`FULL_STACK_SIM_PATH.md`。

---

## 7. 系统与训练要点（方法节）

- 任务：3 追 1 逃，固定 `goal_avoid` 逃逸脚本；捕获=存活追捕机与逃逸机三维扫掠中心距 ≤ 0.6 m。
- 分层：\(a^{nom}\)（策略/规则）≠ \(a^{exe}\)（过滤后）；BC/log-prob 对齐名义动作。
- MAPPO：clip≈0.08，entropy，可选 ref-KL（对 **BC 参考**，不是 TRPO 硬约束），`kl_target` 早停监控。
- KL 日程：前 20% 权重 1，其后线性→0；\(\kappa=0.5\)。
- 预算：\(5\times10^6\) RL 步，128 并行环境。
- 平台分工：**Isaac = 训练与主评测**；**Gazebo/PX4 = 软件在环部署**。

---

## 8. RQ 与可声明 / 不可声明

| RQ | 可声明 | 不可声明 |
| --- | --- | --- |
| RQ1 专家先验 | ORCA-BC→MAPPO 相对 BC-ORCA/从弱基线有增益；APF 教师线对照 | BC-init 与 KL 已因子分解；任意教师都有效 |
| RQ2 表征/EPN | no_hetero 大跌；no_epn 中等、条件性 | 新图网络算法；EPN 充分条件 |
| RQ3 安全层 | 主要改善过程接触与团队坠毁 | 形式化安全 / CBF 不变集证明 |

---

## 9. 建议终稿结构

1. 引言（RQ1–3）  
2. 相关工作  
3. 问题形式化与统一执行接口  
4. 方法（Hetero / EPN / BC+KL / MAPPO·MATD3 / AEG / 安全层）  
5. 实验  
   - 设置与八算法表  
   - 主结果 + 柱状图  
   - 终局构成  
   - 教师对照  
   - 消融（full=主表）  
   - 安全/过程指标  
   - **Gazebo SITL + 截图**  
   - 边界  
6. 结论  

中文草稿已按此组织：`docs/SAGE_Pursuit_paper_revised.md`。

---

## 10. 文件清单速查

```
docs/SAGE_Pursuit_paper_revised.md          # 中文技术草稿（已统一主表/消融/Gazebo）
docs/PAPER_WRITING_HANDOFF.md               # 本交接包
docs/figures/capture_rate_by_difficulty_*.png
docs/figures/gazebo/*.jpg
docs/figures/figure1_peg_cylinders.png
results/final-all-algo-200-pre-rebuild/
results/mappo-ablation-eval-term-v2-200-frozen/
results/teacher-compare-orca-vs-apf-200-frozen/
results/sitl-mappo-gazebo-video-20261211/
configurable-pursuit/ros2_bridge/gazebo/sage_cylinders.sdf
```
