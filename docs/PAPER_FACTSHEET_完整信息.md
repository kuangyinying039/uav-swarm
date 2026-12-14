# SAGE-Pursuit 论文事实表（可核对，不编造）

> 用途：交给写作智能体。凡数值均可回溯到代码或 `results/*/table.csv`。  
> **缺项会明确写「仓库未提供」**，请勿自行补造均值±标准差或真机结果。  
> 唯一主表口径：`results/final-all-algo-200-pre-rebuild/`（MAPPO 等权 **81.0%**）。  
> 自包含 Word（含图）：`docs/SAGE_Pursuit_paper_handoff_with_figures.docx`

---

## A. 研究问题与贡献

### A1. 任务具体定义

- **任务名**：三维部分可观测多无人机协同追逃（PEG / radar5 协议）。
- **设定**：固定脚本逃逸策略下的 **3 追捕 + 1 逃逸**；追捕机局部感知目标与障碍，队友位姿共享；高层输出名义速度意图，经统一半空间刹车后再由 Lee 内环跟踪。
- **成功**：任一仍存活追捕机与逃逸机发生三维扫掠接触（机体半径各 0.3 m → 中心距条件等价于接触球半径之和 0.6 m；实现为 `_sphere_sweep(... radius=2*evader_radius)`，`task.py`）。
- **逃逸成功 (goal)**：逃逸机进入目标球（半径 \(R_g=0.75\) m，训练/终评目标高度 5.0 m）且未同时碰撞/失效。
- **其它终局**：静态/动态碰撞（逃逸侧）、越界、物理失效、超时（默认最长 3200 物理步 = 320 决策步）。
- **非目标**：不是双方同时学习；不是持续跟踪评分；不是真机捕获实验。

### A2. 数量、动力学、约束

| 项 | 值 | 来源 |
| --- | --- | --- |
| 追捕者数量 | 3 | 代码硬约束（Hetero 按 3 机角色） |
| 逃逸者数量 | 1 |  |
| 仿真机体 | OmniDrones **Hummingbird** | `environment.json` / 训练设置 |
| 内环 | **LeePositionController** | 同上 |
| 机体半径 | 0.3 m | `BODY_RADIUS` |
| 追捕水平/垂直速度上限 | 1.48 / 0.8 m/s | `PURSUER_HORIZONTAL/VERTICAL` |
| 逃逸垂直上限 | 0.88 m/s（档位可覆盖） | `EVADER_VERTICAL` / AEG |
| 逃逸水平档位 (medium/hard/severe) | (1.46,0.84) / (1.52,0.88) / (1.72,1.00) m/s | `LEVEL_SPEED` |
| 偏航角速度上限 | 1.4 rad/s | `MAX_YAW_RATE` |
| 决策周期 / 物理步长 | 0.2 s / 0.02 s（10 子步） | `DECISION_DT` / `PHYSICS_DT` |
| 控制接口（策略侧） | 世界系 `(vx,vy,vz,yaw_rate)` | 四维动作 |
| 工作空间半范围 | \(x\pm10.5\) m，\(y\pm13.0\) m | `environment.json` scene.bounds |
| 飞行模式（训练/终评覆盖） | **free_3d**，目标高度 5.0 m；失效高度窗 [0.5,14.0] m，水平速度失效阈 4.0 m/s | `_radar5_settings()`（覆盖 JSON 默认 planar） |

**逃逸策略**：固定脚本（`goal_avoid` 类），**不与追捕者同时训练**。

### A3. 任务目标（多目标优先级）

1. **捕获**（主指标）  
2. **避障 / 团队存活**（过程障碍接触、队友接触、安全完成率；安全层）  
3. **协同围捕倾向**（奖励势中的 enclosure 项；非独立评测指标）  
4. **不作为主指标**：持续跟踪、能耗、轨迹长度（仓库主表未汇总）

### A4. 要解决的主要问题

在局部观测 + 三维障碍 + 受限飞行下：专家意图示范与参考策略正则能否改善 RL 初始化，并在统一执行约束下保留回报优化能力（见 RQ1–RQ3）。

### A5. 相对已有方法的改进点（限定表述）

- **不是**宣称发明 ORCA / PPO / 注意力 / EPN / AEG。  
- **可强调**：统一的名义意图–过滤–执行接口；ORCA-BC→MAPPO/MATD3 的具体动作语义；类型感知局部实体编码；同一刹车层下 8 方法可比；Isaac 主评测 + Gazebo/PX4 部署链路。

### A6. 计划贡献（建议三点 + 可选第四点）

1. 专家先验学习接口（示范 / 意图 / 执行分层 + 冻结参考 KL）。  
2. 类型感知局部表示 + 短时预测（EPN）的可分离评估。  
3. 统一协议下的规则/学习/消融对比（任务终局 + 团队过程指标），主表单次冻结口径。  
4. （可选）Gazebo+PX4 SITL 软件在环，验证 Offboard 部署（不替代主表）。

---

## B. 方法细节

### B1. 强化学习算法

| 主线 | 算法 | 备注 |
| --- | --- | --- |
| 主方法 | **MAPPO**（多智能体 PPO，CTDE） | clipped PPO，**不是 TRPO** |
| 学习对照 | **MATD3** | Twin Critic + 延迟 Actor + TD3-BC 风格项 + MSE 锚 |
| 模仿阶段 | Behavior Cloning（ORCA 或 APF 教师） | 过滤前意图标签 |

### B2. 单智能体 / 多智能体

- **多智能体**：3 个追捕共享 Actor 参数；联合 Critic（MAPPO 读 3×64 维图观测拼接）。  
- 逃逸机非学习对手。

### B3. 观测、动作、状态表示

**观测（每机）**：`graph_observation` → **64 维**  
`10 (self) + 22 (target) + 2×7 (peers) + 3×6 (obstacles) = 64`

| 块 | 维 | 内容摘要 |
| --- | ---: | --- |
| self | 10 | 速度归一、偏航、高度、存活、检出、one-hot 角色 |
| target | 22 | 相对位置（无航迹填 -5）、目标速度、EPN 预测 15 维、检出标志 |
| peers | 14 | 最近 2 个队友相对位姿/速度/存活 |
| obstacles | 18 | 最近 3 个可见圆柱：相对平面、间隙、半径、动静标志、可见 |

感知：**MID-360 几何航迹代理**（非原始点云）：距离 0.2–16 m，HFOV 360°，VFOV [-7°,52°]，10 Hz，检测概率 0.95，位置噪声 \(0.08+0.005d\) m 等（`mid360.py`）。

**动作（每机）**：4 维连续 `(vx, vy, vz, yaw_rate)`，tanh-Gaussian（MAPPO）或确定性（MATD3）；执行前经半空间刹车得 \(a^{exe}\)。

**Critic 状态**：三机观测拼接（192 维），不读逃逸机仿真真值。

### B4. 奖励函数（MAPPO 实际使用 = `decision_reward`）

**重要**：`environment.json` 里的 `reward.terms` **不是** MAPPO 决策奖励；训练以 `radar5_contract.decision_reward` 为准。

\[
R = 0.1\,(0.995\,\Phi' - \Phi) - 0.1\cdot \bar d/10 + 6\cdot\mathbf{1}_{\mathrm{Cap}} - 8\cdot\mathbf{1}_{\mathrm{Coll}}
\]

（代码：`TEAM_WEIGHT=0.1`，`GAMMA=0.995`，`DISTANCE_COEF=0.1`，`DISTANCE_SCALE=10`，`CAPTURE_BONUS=6`，`COLLISION_PENALTY=8`，`TIME_PENALTY=0`）

势 \(\Phi\)（`team_potential`）近似：

- 接近项：`APPROACH_WEIGHT=4` × 对距离的指数接近  
- 围捕项：`COOPERATIVE_WEIGHT=3` × enclosure × approach（≥2 机存活）  
- 间隔项：`SEPARATION_WEIGHT=0.5`  
- 障碍间隙项：`OBSTACLE_WEIGHT=0.5`  

终局时 \(\Phi'=0\)。`Coll` 为该决策周期内追捕机障碍/队友接触聚合标志。

### B5. 网络与训练流程

| 模块 | 结构要点 |
| --- | --- |
| HeteroEncoder | 三类 EntityAttention（hidden=128，2 heads）+ self 投影；fuse MLP `4×128→128` |
| flat 消融 | 扁平 MLP 替换 hetero |
| Actor | 输出 4 维 mean + log_std（MAPPO） |
| Critic | 联合价值 |
| EPN | 历史 10 步，预测未来 5 步相对位移（15 维），hidden 64；监督用未来真值，执行期只读历史 |
| MAPPO 更新 | rollout 32，minibatch 1024，每更新最多 4 epoch；clip=0.08；entropy=0.01；lr=3e-4；GAE γ=0.995, λ=0.95；grad clip 1.0 |
| ref-KL | 对冻结 BC 的 Normal KL，`kl_coef=0.5`；前 20% RL 步权重 1，其后线性→0 |
| KL 早停监控 | approx KL > `kl_target=0.03` 连续 2 次则提前结束本轮更新 |

**流程**：ORCA 采集 → BC 训练 → `--from-bc` 加载 Actor 并复制冻结参考 → RL（AEG 调度难度）→ 确认评测选 ckpt → 冻结终评。

### B6. 其它机制

| 机制 | 是否使用 |
| --- | --- |
| 课程学习 | **是**（Discrete AEG：medium/hard/severe） |
| 奖励塑形 | **是**（势差分） |
| 专家示范 / 模仿 | **是**（ORCA-BC；对照线 APF-BC） |
| 域随机化 | **布局采样/出生扰动**（LayoutCurriculum：约 70% 回放未碰布局 +≤1.5 m 扰动，30% 新布局）；非视觉域随机 |
| 通信学习 | **否**（队友位姿假设可靠共享） |
| 双方同时训练 | **否** |

### B7. 并行与预算（主线 run 元数据）

来自 `results/mappo-bc-rl/run_*.json`（seed=41，`from_bc=bc-orca-300`）：

| 项 | 值 |
| --- | --- |
| 并行环境 | **128** |
| RL 决策步预算 | **5,000,000** |
| rollout_steps | 32 |
| 训练 seed | **41**（主线） |
| 场景 | `full`（16 静柱 + 3 动障） |
| 感知 | mid360 |
| 代码 revision（记录） | `df1e1226...` |

MATD3 同：128 envs，5e6 steps，seed 41，`results/matd3-bc-rl/`。

BC：`results/bc-orca-300/bc_report.json` — 301/43 训练/验证回合；验证 normalized MSE **0.0756338**。

### B8. Isaac vs Gazebo 模型/传感器/控制

| | Isaac（训练+主评测） | Gazebo SITL（部署演示） |
| --- | --- | --- |
| 版本线索 | **Isaac Sim 4.1 + OmniDrones**（`activate-omnidrones41.sh`） | **Gazebo Harmonic** + PX4 SITL |
| 机体 | Hummingbird | PX4 `x500` |
| 感知 | MID-360 几何航迹代理 | 里程计桥接 / 简化航迹（**不等价**） |
| 控制 | Lee → OmniDrones | ROS 2 Offboard 速度 → PX4 |
| 障碍 | 16 圆柱 + 3 **动态圆盘**语义 | `sage_cylinders`：16+3 **可见柱** |
| 策略 | `.pt` 在环 | TorchScript `policy_mean_command.ts` |
| 用途 | 统计主表 | 链路验证；**非主表** |

---

## C. 实验设置

### C1. Isaac / 硬件 / 软件

| 项 | 记录 |
| --- | --- |
| OS | Ubuntu 22.04（内核 6.8，主机 wb-server） |
| GPU（当前机） | **NVIDIA RTX 4090 24GB**（训练当时同卡池；精确历史占用未入库） |
| Isaac | 4.1 + OmniDrones（激活脚本命名） |
| 并行环境 | 训练 128；终评脚本常用 env-width≈100 |
| 总交互 | 主线 5e6 **决策步**（每步含 10 物理子步） |
| 主线 seed | 41 |
| 训练时长 | **仓库未系统记录 wall-clock**（勿编造小时数） |
| 场景 | full PEG；`one_side` 出生；终评关 AEG，三档固定 |
| 测训差别 | 终评固定难度档与种子序列；布局仍按场景采样。**非**完全固定同一布局重放 |

### C2. Gazebo

| 项 | 值 |
| --- | --- |
| 版本 | Gazebo Harmonic（`gz-physics-dartsim`） |
| OS | 同上 Linux |
| 模型 | PX4 `x500` ×4 |
| 通信 | XRCE-DDS / ROS 2 Humble，`/px4_N/fmu/...`；QGC UDP 14550 |
| 真机/半实物 | **未做** |

### C3. 主评测协议

- 每方法 × 每难度 **200** 局  
- `seed_start = 4_000_000`  
- 统一安全层（除非消融关闭）  
- 原始表：`results/final-all-algo-200-pre-rebuild/table.csv`

---

## D. 对比实验（8 方法）

### D1. 方法来源与是否重训

| 方法 | 经典来源（概念） | 本仓库实现 | 权重来源 |
| --- | --- | --- | --- |
| APF | 经典势场 | `radar5_guidance.apf_velocity` | 规则，无训练 |
| FRPN | 比例导引族 | `frpn_velocity` | 规则 |
| ORCA | van den Berg et al., 2011 | `orca_velocity` | 规则 |
| CBF-QP | Ames et al., TAC 2017 | `cbf_qp` | 规则 |
| MPC | 滚动时域控制 | `mpc_velocity` ~1.6 s | 规则 |
| BC-ORCA | 模仿学习 | `bc_orca.py` | `bc-orca-300/bc_orca.pt` |
| MAPPO | Yu et al., NeurIPS 2022；PPO Schulman 2017 | `training/mappo.py` | `mappo-bc-rl/mappo_eval.pt`（主表冻结评测） |
| MATD3 | TD3 Fujimoto + 多智体扩展 | `training/matd3.py` | `matd3-bc-rl/matd3_eval.pt` |

规则方法：**仓库内重实现**，非加载外部公开模型。学习方法：本仓库训练。

### D2. 统一条件

同场景、同 MID-360、同出生、同刹车层、同终局、同 200 局、同 seed_start。

### D3. 评价指标（主表已有定义）

| 指标 | 定义 |
| --- | --- |
| capture_rate | 捕获局数 / 200 |
| goal_rate | 逃逸成功局数 / 200 |
| timeout_rate | 超时 / 200 |
| collision_rate | 逃逸侧静/动碰撞等相关终局比例（见表字段） |
| pursuer_obstacle_collision_rate | 过程中追捕机碰障局比例 |
| peer_collision_rate | 过程队友接触局比例 |
| safety_completion_rate | 捕获且无过程碰障/队友碰/边界/物理失效 |
| mean_capture_steps | 捕获局平均决策步（×0.2 s → 秒） |

**未作为主表系统报告**：控制能耗、轨迹长度、推理时延分布、训练曲线汇总图（有 `history.json` 原始日志，但无统一出图规范）。

### D4. 主表原始结果（无跨训练种子标准差）

完整 CSV：`results/final-all-algo-200-pre-rebuild/table.csv`  
摘要 JSON：`summary.pre-matd3-rebuild-20261127-174505.json`

**捕获率（唯一主结果）**

| method | medium | hard | severe | avg |
| --- | ---: | ---: | ---: | ---: |
| apf | 0.665 | 0.780 | 0.785 | 0.743 |
| frpn | 0.280 | 0.250 | 0.280 | 0.270 |
| orca | 0.675 | 0.655 | 0.605 | 0.645 |
| cbf | 0.655 | 0.555 | 0.665 | 0.625 |
| mpc | 0.640 | 0.745 | 0.615 | 0.667 |
| bc_orca | 0.585 | 0.670 | 0.425 | 0.560 |
| **mappo** | **0.795** | **0.830** | **0.805** | **0.810** |
| matd3 | 0.565 | 0.680 | 0.420 | 0.555 |

**MAPPO 终局计数（可核对）**

| level | captures | goals | timeouts | dyn_coll | oob | static | phys |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | 159 | 12 | 27 | 1 | 1 | 0 | 0 |
| hard | 166 | 17 | 15 | 2 | 0 | 0 | 0 |
| severe | 161 | 16 | 19 | 3 | 1 | 0 | 0 |

**均值±标准差**：主表是**单检查点 × 200 局比例**，**没有**独立训练种子的 mean±std。  
可选补充（**非主表**）：多种子重训 term-v2 评测 avg — seed41基线 0.778，seed42 0.720，seed43 0.762，seed44 0.692（`results/mappo-multiseed-compare/`）。写作时若引用必须标明非主表。

### D5. 图与日志

| 资产 | 路径 | 说明 |
| --- | --- | --- |
| 捕获率柱状图 | `docs/figures/capture_rate_by_difficulty_zh.png` | 横轴难度，纵轴捕获率 0–1；方法见图例；**无平滑**；统计=200 局比例 |
| 碰撞率图 | `docs/figures/collision_rate_by_difficulty_*.png` | 同上协议 |
| PEG 场景图 | `docs/figures/figure1_peg_cylinders.png` | 示意 |
| Gazebo 截图 | `docs/figures/gazebo/*.jpg` | SITL 演示 |
| 训练 history | `results/mappo-bc-rl/history.json` | 逐步日志，非论文主图 |
| 自包含 Word | `docs/SAGE_Pursuit_paper_handoff_with_figures.docx` | 文+图 |

希望突出的优势：跨三档稳定高捕获 + severe 低 goal；相对纯 BC 的 RL 增益；安全层对过程接触/坠毁的作用。

---

## E. 消融实验

### E1. 变体定义（删除/替换了什么）

| 变体 | 改动 | 验证假设 |
| --- | --- | --- |
| full | 全模块（hetero+EPN+AEG+safety+BC锚） | 系统上限（论文中绝对率锚定主表 MAPPO） |
| no_bc | 去掉 `--from-bc` 与 KL 锚（随机/非 BC 热启） | 专家先验对捕获关键 |
| no_hetero | flat MLP 替换类型注意力编码器 | 类型感知表征有贡献 |
| no_epn | 关闭预测特征 | EPN 条件性增益 |
| no_aeg | 训练难度固定（关 AEG） | AEG 是分布调度非单调增益器 |
| pure | 同时 no_epn + no_aeg + 无 BC | 去先验+去课程+去预测的下界 |
| no_safety | 训练与执行绕过安全层 | 安全层主要影响过程接触/坠毁 |
| full_safety_off | **同一 full 权重**，仅评测关安全 | 执行层对过程指标的影响 |

**不是**「去掉某一奖励项 / 去掉通信 / 去掉域随机化」的消融（仓库无这些独立开关实验）。

### E2. 原始消融评测表（批次内相对分析）

路径：`results/mappo-ablation-eval-term-v2-200-frozen/table.csv`  
协议：200 局/变体/难度，seed_start=4e6。

| variant | med | hard | sev | avg(捕获) |
| --- | ---: | ---: | ---: | ---: |
| full（该批次） | 0.795 | 0.710 | 0.665 | 0.723 |
| no_aeg | 0.795 | 0.780 | 0.705 | 0.760 |
| no_epn | 0.685 | 0.785 | 0.685 | 0.718 |
| no_hetero | 0.545 | 0.545 | 0.460 | 0.517 |
| no_bc | 0.360 | 0.420 | 0.400 | 0.393 |
| pure | 0.385 | 0.390 | 0.385 | 0.387 |
| no_safety | 0.750 | 0.755 | 0.715 | 0.740 |
| full_safety_off | 0.730 | 0.710 | 0.750 | 0.730 |

过程指标见同 CSV 的 `pursuer_obstacle_collision_rate`、`all_pursuers_crashed`。

### E3. 论文写作口径（避免两套 full）

- 正文报告系统性能时：**full = 主表 MAPPO 0.795/0.830/0.805/0.810**  
- 论证模块贡献时：用上表变体相对关系；可写「相对统一口径 full」的百分点差  
- **不要**把 0.723 与 0.810 并列为两套正式全模型主结果

### E4. 论证链建议

1. **BC**：no_bc/pure → 捕获↓ goal↑ → 先验必要  
2. **Hetero**：no_hetero ↓约 29 pp（相对 0.810）→ 类型分流有用  
3. **EPN**：no_epn 中等下降、hard 可更高 → 条件性  
4. **AEG**：no_aeg 不崩溃 → 调度器非单点刷分器  
5. **Safety**：捕获未必↓，障碍接触与全体坠毁↑ → 保全机制

---

## F. 教师对照（补充，非主表）

CSV：`results/teacher-compare-orca-vs-apf-200-frozen/table.csv`  
**绝对率勿与主表混用。**

要点数值（捕获率）：

| method | med | hard | sev | avg |
| --- | ---: | ---: | ---: | ---: |
| bc_orca | 0.620 | 0.635 | 0.515 | 0.590 |
| bc_apf | 0.710 | 0.645 | 0.670 | 0.675 |
| mappo (ORCA) | 0.725 | 0.730 | 0.775 | 0.743 |
| mappo_apf | 0.680 | 0.610 | 0.540 | 0.610 |
| matd3_apf | 0.120 | 0.160 | 0.160 | 0.147 |

---

## G. 明确「仓库未提供 / 勿编造」清单

1. 主表跨训练种子的 **mean±std**（无）  
2. 系统记录的 **训练 wall-clock 小时数**（无）  
3. 统一的 **训练曲线论文图**（仅有 raw history.json）  
4. **真机 / 半实物**结果（无）  
5. Gazebo 上的 **200×3 统计主表**（无；仅有演示录像）  
6. BC-init **without KL** 因子分解实验（无）  
7. 推理时间 / 能耗 / 轨迹长度主表（无）  
8. 捕获定义勿写成「必须两机同时进入 1 m 球」作为终局条件——终局捕获是 **扫掠接触（任一存活机）**；`dual_capture` 是辅助函数，不是 `resolve_termination` 主路径

---

## H. 原始文件速查

```
results/final-all-algo-200-pre-rebuild/table.csv          # 主表
results/final-all-algo-200-pre-rebuild/summary.pre-matd3-rebuild-20261127-174505.json
results/mappo-ablation-eval-term-v2-200-frozen/table.csv  # 消融原始
results/teacher-compare-orca-vs-apf-200-frozen/table.csv
results/bc-orca-300/bc_report.json
results/mappo-bc-rl/eval.json + history.json + run_*.json
results/matd3-bc-rl/eval.json + run_*.json
results/sitl-mappo-gazebo-video-20261211/                 # Gazebo 录像
docs/figures/…                                            # 图
docs/SAGE_Pursuit_paper_handoff_with_figures.docx         # 自包含 Word
docs/SAGE_Pursuit_paper_revised.md                        # 中文草稿
```
