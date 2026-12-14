# SAGE-Pursuit：部分可观测三维环境下专家先验引导的多无人机协同追逃策略学习

*SAGE-Pursuit: Expert-Prior-Guided Multi-UAV Cooperative Pursuit–Evasion under Partial Observability*

作者与单位待补充。

## 摘  要

局部观测、三维动态障碍和受限飞行动力学同时存在时，多无人机协同追捕需要在不确定目标状态下形成团队分工，并将高层意图转换为可执行的速度指令。本文研究固定脚本逃逸机下的三追一三维协同追捕任务，采用专家先验引导的集中训练、分散执行框架：以 ORCA 生成的名义意图动作训练行为克隆策略，在 MAPPO 或 MATD3 中从该策略初始化，并使用冻结参考策略约束、类型感知实体表示、EPN 和统一的局部动作过滤器。仓库中的冻结评测（唯一主结果口径 `final-all-algo-200-pre-rebuild`）在 medium、hard 和 severe 三档逃逸速度下对 8 种方法各运行 200 局，MAPPO 捕获率为 79.5%、83.0% 和 80.5%，等权平均为 81.0%；ORCA 为 67.5%、65.5% 和 60.5%，等权平均为 64.5%。在相同预算与执行层下的教师来源对照中，ORCA→MAPPO 保持跨难度拦截优势，而 APF→BC 虽可达到约 0.675 的等权捕获率，但后续 MAPPO/MATD3 未能继续拉开，并在 hard/severe 上出现捕获下降与 goal 上升。模块消融进一步表明：去掉 BC 锚与异构编码会显著降低捕获率，关闭安全层则主要恶化过程接触与团队坠毁而非捕获率本身。此外，本文将同一 MAPPO 策略导出为 TorchScript，在 Gazebo Harmonic + PX4 SITL + ROS 2 Offboard 多机链路中完成软件在环演示（`sage_cylinders` 世界，3 追捕 + 1 逃逸），用于说明控制接口可迁移，但不替代 Isaac 终评统计。主表来自固定评测种子与检查点；安全层刹车参数为待飞行试验验证的工程假设，本文不作形式化安全或真机外推。

关键词：多无人机系统；协同追逃；集中训练、分散执行；部分可观测；行为克隆；MAPPO；动作过滤

## I. 引  言

三维多无人机追捕同时受到局部感知、团队空间分工和飞行动力学的约束。每架追捕机只能获得有限范围内的目标和障碍信息，还需要利用队友状态形成拦截构型；高层动作经过安全过滤、内环控制器和仿真植物后，才会产生捕获、逃逸或碰撞等任务事件。因此，单纯提高策略网络的表达能力不能替代对信息接口、动作语义和终局定义的严格约束。

几何制导、速度障碍和模型预测方法可以显式利用视线、碰撞间隙或有限时域约束，在局部几何条件明确时具有可解释性。多智能体强化学习则能够直接优化团队回报，但在局部观测下会受到状态别名、早期探索和多主体非平稳性的影响。已有多无人机追逃研究已经使用目标运动预测、注意力表示、自适应逃逸难度和物理约束；因此，本文不把这些组件本身视为原创贡献。专家示范可以改善初始化，但已有示范正则化强化学习也研究了行为克隆参考策略与 KL 约束。本文需要回答的不是“是否把多个已知模块放在一起”，而是这些模块在统一执行接口和固定任务协议下能否形成可重复的性能差异。

本文围绕一个核心问题展开：**在局部观测的三维多无人机协同控制任务中，专家意图示范和参考策略正则化能否缓解强化学习初始化困难，同时在统一执行约束下保留后续回报优化能力？** 该问题通过三个研究问题具体化：

- **RQ1：** 在相同观测、训练预算和执行层下，专家示范组合相对于从零训练是否具有可重复收益？行为克隆初始化和参考策略正则化各自的作用能否分离？
- **RQ2：** 类型感知实体表示相对于参数规模可比的替代编码器是否改善当前任务表现？短时目标预测是否具有独立的任务收益？
- **RQ3：** 局部动作过滤器如何影响捕获、团队失效和过程接触？其效果边界是什么？

本文的贡献限定为四点。第一，给出一个面向局部观测协同追捕的专家先验学习接口，明确示范动作、策略意图和执行动作之间的区别，并把参考策略约束作为待验证的组成部分。第二，建立类型感知的局部实体表示，将目标、队友和障碍按对象类型编码，并单独评估短时预测模块；不把已有 LSTM 或注意力机制本身宣称为新算法。第三，在统一 Isaac 物理仿真、终局规则和执行层下比较规则方法、学习方法及模块变体，同时报告任务终局和团队存活指标，并以单次冻结主表作为唯一绝对性能口径。第四，给出 Gazebo/PX4 SITL 软件在环链路，验证 Offboard 速度指令与圆柱场景下的策略部署接口。由于 BC-only、BC-init without KL 的因子分解尚未完成，本文不把上述组合解释为已被证明的因果机制或跨任务泛化能力。

## II. 相关工作

### A. 多无人机协同追逃与部分观测

比例导引、人工势场、速度障碍、控制屏障函数和模型预测控制分别提供了视线跟踪、局部势场、互惠避碰、约束投影和有限时域优化机制。它们适合用作当前任务的规则对照，但不同方法的传感、动力学和终局定义必须在同一协议下比较。Chen 等的 OPEN 工作已包含目标预测、注意力表示、自适应逃逸难度、物理约束和真实四旋翼验证；本文将 EPN、注意力和 AEG 视为相关路线中的继承或适配部分，而把专家示范接口和统一执行协议作为待验证的差异。Peng 等提出了有限视场城市空域中的多无人机追逃方法，其 normalizing-flow actor 和 graph-attention critic 与本文的观测假设和网络结构不等同，不能将其简单归入“普通 MAPPO”。

### B. 关系与时间表征

循环网络可利用历史观测缓解状态别名，注意力可对不同实体进行加权聚合。本文使用目标历史构造短时预测，并对目标、队友和障碍采用类型分支；若目标分支在实际实现中只有一个有效 token，则不能把其描述为对多个目标的自适应选择。注意力掩码的归一化方式、隐藏维度、头数、参数量和缺失实体处理均需由代码核对，当前未核实项见附录 C。

### C. 示范引导与参考策略正则化

行为克隆直接拟合专家动作，DAgger 在学习者访问状态上继续请求专家标签，示范增强策略梯度把示范数据并入强化学习，策略正则化则限制当前策略偏离参考策略。Tiapkin 等已经研究了 BC 参考策略和 KL 正则化，因此本文的 BC 初始化、冻结参考和衰减 KL 不能不加限定地作为通用算法创新。本文只主张在当前三维追捕任务中检验一种具体的动作接口和训练组合，并在补齐 BC-only 与 BC-init without KL 后判断其作用。

### D. 执行约束与安全学习

动作过滤、控制屏障函数和可行域投影都可能改变策略实际作用于环境的动作分布。为减少执行层差异，本文将同一局部半空间动作过滤器用于规则和学习方法，并分别记录逃逸机终局碰撞、追捕机过程接触和全体追捕机失效。有限次循环投影不是精确二次规划解，也不自动满足控制不变性；本文使用“动作过滤”或“局部执行约束”，不使用“形式化安全保证”。

### E. 近邻工作的定位矩阵

| 比较维度 | OPEN（Chen 等） | NAGC（Peng 等） | Demonstration-Regularized RL | SAGE-Pursuit |
| --- | --- | --- | --- | --- |
| 研究对象 | 多无人机追逃 | 有限视场多无人机追逃 | 通用示范正则化强化学习 | 固定脚本逃逸策略下的三追一协同控制 |
| 目标历史预测 | 已报告 | 待核实 | 非直接对应 | EPN，独立收益待核实 |
| 自适应环境生成 | 已报告 | 待核实 | 非直接对应 | AEG，继承关系与实现差异待核实 |
| BC 参考与 KL | 待核实 | 待核实 | 已报告 | 有，需与已有方法逐项比较 |
| 传感与控制接口 | 需逐项核对 | 需逐项核对 | 非直接对应 | 几何航迹代理、分层速度执行 |
| 真实飞行验证 | 有 | 待核实 | 非直接对应 | 暂无 |

## III. 问题建模

### A. 任务与假设

评测环境由仓库的 `radar5` 设置构造。工作空间水平半范围为 $(10.5,13.0)$ m，逃逸机和追捕机机体半径均为 $0.3$ m。PEG full 场景包含 16 个静态圆柱和 3 个动态圆盘；静态圆柱半径在 $[0.2,0.55]$ m 内采样，动态障碍半径从 $\{0.125,0.25,0.375,0.5\}$ m 中取值，速度范围为 $[0.5,1.5]$ m/s，并在出生点局部活动区域内朝采样目标直线运动。训练和终评使用自由三维模式，代码将物理步长设为 $0.02$ s、目标高度设为 5.0 m，并将工程失效阈值设为高度 $[0.5,14.0]$ m、水平速度不超过 4.0 m/s；默认 JSON 中的 planar 设置不用于本评测。

`one_side` 出生在逃逸机朝向目标一侧放置可见三角队形。三架追捕机位于逃逸机同侧，初始三维距离约为 8–10 m，并要求在开局通过 MID-360 几何可见性检查（圆柱遮挡）；候选高度偏移为 $0,\pm0.35$ m，位置高度限制为 1–12 m。目标从南侧出生、目标点在北侧，具体采样由场景随机数生成器和评测种子决定。训练期完整 PEG 场景为 16 个静态圆柱和 3 个动态障碍；BC 数据采集固定使用 medium 档。

逃逸机采用 `goal_avoid` 脚本，不参与学习。medium、hard、severe 三档的水平/垂直速度上限分别为 $(1.46,0.84)$、$(1.52,0.88)$ 和 $(1.72,1.00)$ m/s。动态障碍按 $0.02$ s 物理步朝局部目标更新，达到阈值 0.5 m 后重新采样目标。当前任务假设是固定脚本对手，而不是双方同时学习的博弈。

### B. 分层控制与动作接口

从控制科学视角，闭环写为意图—安全—内环—植物四层串接。高层策略或规则方法输出世界坐标系下的名义动作

$$
a^{nom}=(v_x,v_y,v_z,\dot\psi)\in\mathcal A_{\mathrm{lim}},
\quad
\|v_{xy}\|\le V_h^{P},\ |v_z|\le V_v^{P},\ |\dot\psi|\le\dot\psi_{\max},
$$

其中追捕机限幅约为 $V_h^{P}=1.48$ m/s、$V_v^{P}=0.8$ m/s、$\dot\psi_{\max}=1.4$ rad/s。动作在每个 $\Delta t_{\mathrm{dec}}=0.2$ s 决策周期内保持，并由 $\Delta t_{\mathrm{phys}}=0.02$ s 物理步推进 $N_s=10$ 次：

$$
a^{exe}_t=S(a^{nom}_t;\mathcal G_t),\qquad
x_{t+1}=f_{\mathrm{Isaac}}\big(x_t,\mathrm{Lee}(a^{exe}_t)\big).
$$

Lee 位置控制器跟踪当前坐标位置与世界系速度；四维指令不锁定高度。局部半空间刹车层参数为刹车加速度 1.5 m/s$^2$、滞后 0.25 s、硬静态间隙 0.1 m、边界余量 0.25 m：对静态圆柱半空间做 12 次循环投影，并施加北侧边界与速度圆盘约束，输出残差；残差大于 $10^{-3}$ 或恢复超时标记为未解约束。源码明确这些参数是待 Hummingbird 飞行试验验证的工程假设，不构成不变性证明。

行为克隆和策略概率对齐的是 $a^{nom}$，而不是 $a^{exe}$。MAPPO 的 rollout 记录名义动作的 tanh-Gaussian log probability，环境推进使用过滤后的动作。训练阶段通过 `hold_decision` 将 10 个物理子步的事件聚合为一个决策奖励；该动作—奖励接口需与评测阶段的终局统计区分。

### C. 局部观测与信息可用性

执行端不直接访问逃逸机仿真真值。MID-360 的实现范围为 0.2–16 m，水平视场 360°，垂直视场 $[-7°,52°]$，扫描频率 10 Hz，检测概率 0.95，位置噪声标准差为 $0.08+0.005d$ m。航迹速度使用 $\alpha=0.35$ 的平滑，并将水平和垂直速度分别限制在 2.2 m/s 和 1.2 m/s；航迹在 0.8 s 内保持、超过 2.5 s 丢弃。圆柱遮挡通过水平投影判断，单次回波用最大圆柱半径 0.55 m 外推圆心。未检测到目标时，如果其他追捕机仍有新鲜航迹，则共享最新航迹；否则该机的目标节点置为无效，图编码器把相对位置填为 -5，并将目标速度和预测置零。队友位置和速度通过共享接口获得，属于可靠通信假设。

Actor 的图观测维度为 $10+22+2\times7+3\times6=64$：自身节点 10 维，目标节点 22 维（相对位置、目标速度、15 维 EPN 预测和有效标记），两个队友节点各 7 维（相对位置、速度和存活标记），三个障碍节点各 6 维（相对水平位置、间隙、半径、动静类型和有效标记）。自身节点还包含归一化速度、偏航角、高度、存活标记、目标检测标记和 3 维角色 one-hot。目标相对位置尺度为 $(20,20,12)$，目标速度尺度为 $(1.52,1.52,0.88)$；EPN 预测位置尺度为 $(21,21,12)$。

每类实体使用一个 128 维、2 头的注意力分支，查询来自自身节点，掩码先作用于 logits，softmax 后再乘掩码并重新归一化；如果整类实体均不可见，输出置零。Actor 使用该编码器和线性动作头，联合 Critic 在训练期读取三架追捕机的 64 维图观测并展平为 192 维；它不直接读取逃逸机真值、动态障碍真值或任务目标点。当前评测的 MID-360 不是端到端点云网络，而是带噪声、遮挡、丢检和航迹共享的几何代理。

| 信息项 | Actor 执行期 | 专家 | EPN 训练标签 | Critic（训练期） | 动作过滤器 | 评估器 |
| --- | --- | --- | --- | --- | --- | --- |
| 目标局部航迹 | 允许 | 允许 | 输入 | 可用联合状态 | 不直接使用真值 | 可用真值 |
| 目标真值 | 禁止 | 由规则教师通过环境几何使用，需与教师接口区分 | 只作未来位置标签 | 禁止，Critic 输入为三机图观测 | 禁止 | 允许 |
| 队友位置/速度 | 共享允许 | 允许 | 作为历史中的相对队友项 | 允许 | 允许可见几何 | 允许 |
| 障碍几何 | 每架自己的雷达航迹 | 允许局部几何 | 不适用 | 允许 | 只用可见障碍 | 允许 |
| 任务目标点 | 不进入图观测 | 规则逃逸机和瞄准点生成使用 | 不适用 | 不进入 MAPPO 图观测 Critic | 不直接使用目标真值 | 允许 |
| 未来目标位置 | 禁止 | 禁止 | 训练期监督 | 不作为执行输入 | 禁止 | 允许 |

### D. 事件、终局与 Dec-POMDP

任务在每个 0.02 s 物理步上进行扫掠几何检测。捕获条件是任一仍存活追捕机与逃逸机的三维相对轨迹段最小中心距不大于 $2r=0.6$ m；该条件是仿真机体接触事件，不是双机协同捕获，也不等同于真实抓捕能力。逃逸成功定义为逃逸机进入半径 $R_g=0.75$ m、中心高度为 5.0 m 的三维目标球且未同时发生碰撞或物理失效。

逃逸机静态圆柱接触、动态圆盘接触、越界、物理失效、捕获、目标成功和超时分别编码为 1–7，其中 0 表示进行中。事件结算顺序由 `resolve_termination` 按 `(captured, static_collision, dynamic_collision, boundary_collision, physical_failure, success, timeout)` 依次写入尚未结算的 outcome。追捕机碰撞、越界或失稳会被标记为 `disabled`，从后续捕获和队友统计中移除；当前实现没有把“全体追捕机失效”写入 outcome=8 的代码路径，评测脚本虽保留 `all_pursuers_crashed` 字段，但在现有状态机下该字段应为 0，不能作为已实现终局报告。

任务配置的最大长度为 3200 个物理步，即 320 个 0.2 s 决策周期。当前评测结果中的 `mean_capture_steps` 是从物理步数除以 10 后向上取整的决策步数。固定逃逸策略 $\pi_E$ 下，追捕团队构成 Dec-POMDP

$$
\mathcal M=\langle\mathcal I,\mathcal S,\{\mathcal A_i\},P,\{\mathcal O_i\},Z,R,\gamma\rangle,
$$

其中 $\mathcal I=\{1,2,3\}$，$\mathcal A_i$ 是名义意图动作空间，$\mathcal O_i$ 是局部历史增强观测。优化目标为协作策略 $\pi=\prod_i\pi_i(a_i\mid\tilde o_i)$ 的期望折现回报。若策略依赖更长历史，应写作 $\pi_i(a_i\mid h_i)$。本文解决的是固定脚本对手下的协作控制问题，不是双方同时学习的微分对策。

### E. 团队奖励

训练阶段的 `hold_decision` 在一个 0.2 s 决策周期结束后调用 `decision_reward`，而不是直接使用环境配置文件中的事件奖励。团队势函数综合接近、协同包围、机间间隔与障碍间隙：

$$
\Phi=4\bar\alpha+3e\bar\alpha+0.5\bar s+0.5\bar o,
$$

其中 $\alpha_i=\exp[-(d_i-0.6)_+/8]$，$e=1-\big\|\sum_i\alpha_i u_i/\sum_i\alpha_i\big\|$ 在多方向包围时升高，$\bar s$ 与 $\bar o$ 分别为机间间隔和障碍间隙的归一化项。单个决策周期的训练奖励为

$$
R_t=0.1(0.995\Phi_{t+1}-\Phi_t)-0.1\,\bar d_t/10+6\,\mathbf1_{\mathrm{Cap}}-8\,\mathbf1_{\mathrm{Coll}}.
$$

终局或截断时将下一状态势置零；`hold_decision` 中的 `Coll` 是该决策周期内追捕机障碍接触或队友接触的聚合标志。评测主表只使用终局和过程诊断，不用该奖励数值反推安全性质。环境配置文件还定义了另一套事件/进度奖励，但它由 `env.step` 计算后未作为 MAPPO 决策奖励返回；论文以训练入口中的 `decision_reward` 为准。

## IV. SAGE-Pursuit 方法：原理、流程与结构

本章按“统一执行契约 → 规则基线原理 → SAGE 学习栈 → 信息流结构 → 训练流程”展开。所有方法均输出名义意图 $a^{nom}$，再经同一半空间过滤器与 Lee 内环执行；比较的是意图生成机制，而不是执行端实现差异。

### A. 闭环分层与统一执行契约

从控制工程看，闭环串接为四层：

$$
a^{nom}_t=\pi(\tilde o_t)
\quad\rightarrow\quad
a^{exe}_t=S(a^{nom}_t;\mathcal G_t)
\quad\rightarrow\quad
u_t=\mathrm{Lee}(a^{exe}_t)
\quad\rightarrow\quad
x_{t+1}=f_{\mathrm{Isaac}}(x_t,u_t).
$$

其中 $\tilde o_t$ 为局部历史增强观测，$\mathcal G_t$ 为机载可见几何。一次高层决策保持 $\Delta t_{\mathrm{dec}}=0.2$ s，对应 $N_s=10$ 个 $\Delta t_{\mathrm{phys}}=0.02$ s 物理子步。该分层把任务级决策、局部可行化与飞行动力学跟踪解耦：更换 APF/ORCA/MAPPO 时，不更换 $S(\cdot)$ 与 Lee，从而把性能差归因于意图生成。模仿学习标签对齐 $a^{nom}$ 而非 $a^{exe}$，否则策略会学习过滤器本身。

**名义—执行分离的结构含义。** 记安全层修正量 $\Delta a=a^{exe}-a^{nom}$。在 ORCA-BC 数据中，约 64.2% 的有效示范在阈值 0.05 m/s 下满足 $\|\Delta a_{xyz}\|>0.05$，说明安全层频繁改写执行速度。因此：（1）策略概率与 BC 损失必须定义在名义动作上；（2）评测比较必须固定 $S$；（3）“安全完成率”描述的是闭环结果，不是策略网络单独决定的量。

### B. 规则基线的速度生成原理

规则方法共享同一拦截点构造，再按各自原理生成偏好速度。对追捕机 $i$，用局部航迹在匀速假设下求最短拦截时间 $t_i^*$，距离最远的一架转为航路封堵点，其余机追前置点并加小角度周向偏置：

$$
p_i^{\mathrm{aim}}=
\begin{cases}
p_E+\hat v_E\min(t_i^*,t_{\mathrm{cap}})+\epsilon_i, & \text{可达且非封堵机},\\
g-1.6\dfrac{g-p_E}{\|g-p_E\|}, & \text{封堵机},\\
g+R_{\mathrm{search}}u_i, & \text{无航迹时搜索}.
\end{cases}
$$

**APF（人工势场）。** 瞄准吸引与队友/柱面/边界排斥叠加后归一化到追捕速度上限：

$$
f_i=\frac{p_i^{\mathrm{aim}}-p_i}{\|p_i^{\mathrm{aim}}-p_i\|}+f_i^{\mathrm{peer}}+f_i^{\mathrm{cyl}}+f_i^{\mathrm{bound}},
\qquad
v_i^{\mathrm{APF}}=V_h^{P}\frac{f_i}{\|f_i\|}.
$$

APF 是局部反应场：计算简单，但对窄通道与高速逃逸缺乏速度空间推理，易出现短视方向选择。教师对照中 BC-APF 虽可较强，后续 RL 却难继续拉开，与该结构特性一致。

**FRPN（比例导引型）。** 以瞄准点视线 $\lambda=r/\|r\|$ 为基准，闭合速度 $V_c=\max(-(-v)\cdot\lambda,0)$，视线角速度 $\omega_\lambda=r\times(-v)/\|r\|^2$，加速度律为

$$
a=4\max(V_c,0.25)\,(\omega_\lambda\times\lambda)+1.1(V_h^{P}\lambda-v),
$$

再经模长限制并以 $\Delta t_{\mathrm{dec}}$ 积分得速度。FRPN 强调视线旋转抑制，对三维柱群与多机协同缺少专门建模。

**ORCA（速度障碍互惠半平面）。** 在水平速度空间对相对位置/速度与合成半径构造半平面约束；队友互惠各承担一半修正，静/动障由追捕机承担全部修正。将偏好速度 $v^{\mathrm{pref}}=V_h^{P}(p^{\mathrm{aim}}-p)/\|\cdot\|$ 投影到半平面交集：

$$
v^{\mathrm{ORCA}}=\arg\min_v\|v-v^{\mathrm{pref}}\|^2
\quad\mathrm{s.t.}\quad
n_\ell\cdot v\ge b_\ell,\ \forall\ell.
$$

实现为有限次半空间投影并截断到速度圆盘。ORCA 在速度空间编码“可通行接近”，适合作为 BC 意图示范；这也是主线教师选择 ORCA 而非 APF 的结构理由。

**CBF-QP。** 对间隙 $\delta$、缓冲 $m$、刹车加速度 $a_b$ 与滞后 $\tau$，允许内向接近速度上界为

$$
\bar v_{\mathrm{in}}=\sqrt{(a_b\tau)^2+2a_b(\delta-m)_+}-a_b\tau,
$$

再连同队友间隔与高度界求解 $\|v-v^{\mathrm{pref}}\|^2$ 的半空间二次规划。本文实现为工程化投影，不作 HOCBF 不变性证明。

**MPC。** 以 $\Delta t=0.2$ s、时域 $H=8$（1.6 s）滚动优化速度序列，代价含跟踪瞄准点、贴近偏好速度、速度平滑及障碍/队友间隙惩罚：

$$
J=\sum_{k=0}^{H-1}\Big(\|v_k-v^{\mathrm{pref}}\|^2+w_s\|v_k-v_{k-1}\|^2+w_a\|p_k-p^{\mathrm{aim}}\|^2+\Psi_{\mathrm{obs}}+\Psi_{\mathrm{peer}}\Big).
$$

仅首步 $v_0$ 下发。MPC 显式利用短时几何，但计算负担更高，且仍依赖局部航迹质量。

### C. SAGE-Pursuit 总体框架

SAGE-Pursuit 把上述执行契约与三类学习组件组合为 offline-to-online 流程（图示逻辑如下）：

```
[ORCA 闭环采集] → D_E=(õ, a^nom)
        ↓
   BC 拟合 π_BC        ┌── EPN(历史→Ŷ) ──┐
        ↓              ↓                  ↓
  冻结 π_ref ← π_BC   õ = Hetero(self,tgt+Ŷ,peer,obs)
        ↓              ↓
   MAPPO/MATD3 Actor → a^nom → S(·;G) → Lee → Isaac
        ↑                    │
   Critic(联合õ) ←───────────┘  (仅训练期)
   AEG 难度调度 / LayoutCurriculum
```

三个信息阶段必须分开：（1）**示范阶段**：教师可用规则几何生成 $a^{nom}$；（2）**训练阶段**：Critic 读三机联合图观测，EPN 用未来真值作监督；（3）**执行阶段**：Actor 只读局部航迹增强观测，禁止目标真值与未来标签。表 1 给出可用性边界，不能用 Critic/EPN 标签解释执行端能力。

### D. 类型感知表示与结构分析

图观测宽为 $10+22+2\times7+3\times6=64$。自身节点含归一化速度、偏航、高度、存活、检测标志与 3 维角色 one-hot；目标节点含相对位速、15 维 EPN 预测与有效标记；队友/障碍节点按距离取最近槽位并带有效掩码。缺失目标相对位置填 $-5$，与“目标贴身”区分。

**编码器不是带边消息的 HGAT**，而是三个独立的 `EntityAttention` 分支。令自身投影 $h_{\mathrm{self}}=W_s o_{\mathrm{self}}$，对实体类 $c\in\{\mathrm{tgt},\mathrm{peer},\mathrm{obs}\}$：

$$
\alpha_{hj}=\mathrm{softmax}_j\Big(\frac{(W_q h_{\mathrm{self}})_h\cdot(W_k e_j)_h}{\sqrt{d_h}}\Big)m_j,
\qquad
c_c=W_o\Big[\mathrm{Concat}_h\big(\sum_j\alpha_{hj}(W_v e_j)_h\big)\Big],
$$

无效实体在 logits 上填 $-10^4$，softmax 后再乘掩码并重新归一化；整类不可见时输出置零。融合为

$$
h=h_{\mathrm{self}}+\mathrm{Fuse}([h_{\mathrm{self}},c_{\mathrm{tgt}},c_{\mathrm{peer}},c_{\mathrm{obs}}]),
$$

其中 $\mathrm{Fuse}$ 为两层 MLP（$4\times128\to128$）。每类分支隐藏维 128、2 头。**结构边界：** 目标分支只有一个 token，不能据此声称“多目标自适应选择”；注意力掩码处理的是可见性，不是图论意义的边类型传递。消融中 `no_hetero`（扁平 MLP）平均捕获率相对统一口径下的 `full`（主表 MAPPO，等权 81.0%）下降约 29 个百分点，表明类型分流对当前任务有稳定贡献，但贡献应表述为表示归纳偏置，而非新图网络算法。

### E. EPN：短时运动前馈

EPN 用 $H=10$ 决策帧（2.0 s）预测未来 $F=5$ 帧（1.0 s）。每帧输入维 $d_{\mathrm{in}}=1+3+3+3N_p=16$（进度、目标相对位置/速度、其余追捕机相对位置）；历史缺失填 $-1$。网络为单层 LSTM（隐藏 64）+ 线性头：

$$
(h_\tau,c_\tau)=\mathrm{LSTM}(x_\tau,h_{\tau-1},c_{\tau-1}),
\qquad
\hat Y=\tanh(W_o h_H+b_o)\in[-1,1]^{15}.
$$

训练标签是未来真值相对当前追捕机位置的差，按 $(21,21,12)$ m 归一化并裁剪；要求连续 $F$ 步属于同一 episode。执行期只读历史航迹，把 $\hat Y$ 拼入目标节点。**控制含义：** 在测量滞后与遮挡下提供局部前馈，而不是全局轨迹规划。消融中 `no_epn` 等权平均为 0.718，相对统一口径 `full`（0.810）下降约 9.2 个百分点，且 medium 掉得更明显，故 EPN 应解释为条件性、中等增益，而非充分条件。

### F. 专家意图学习与参考策略正则

ORCA 教师在 medium 档采集成功或接近成功回合（近成功：未捕获但最小三维距离 $\le1.5$ m）。冻结 BC 报告：301/43 训练/验证回合，243 成功 + 101 近成功，19,170/2,545 行；每 8 个保留回合取 1 个验证。标签为过滤前四维意图。验证归一化 MSE 为 0.0756338，分量 RMSE 为水平 0.3803 m/s、垂直 0.0617 m/s、偏航 0.5651 rad/s。

行为克隆损失为

$$
\mathcal L_{\mathrm{BC}}=\mathbb E_{(o,a^{nom})\sim\mathcal D_E}\big\|\hat\pi_\theta(o)-\mathrm{unit}(a^{nom})\big\|_2^2,
$$

Adam 学习率 $10^{-3}$，最多 40 epoch，验证误差连续 5 epoch 不改善则早停。`--from-bc` 加载 Actor 后复制冻结参考 $\pi_{\mathrm{ref}}\leftarrow\pi_{\mathrm{BC}}$。MAPPO 参考项为两 Normal 的逐维 KL，系数 $\kappa=0.5$，日程

$$
\lambda_t=
\begin{cases}
1,& p\le0.2,\\
1-(p-0.2)/0.8,& 0.2<p\le1,\\
0,& p>1,
\end{cases}
\qquad p=\frac{t-t_{\mathrm{RL}}}{T_{\mathrm{RL}}}.
$$

**原理：** 早期用专家流形抑制危险探索，后期放松锚点以优化团队捕获回报。主线评测 `teacher=none`，执行动作为学习者均值经安全层。仓库尚无 BC-only / BC-init without KL 终评，故不能把初始化与 KL 分开归因；教师对照说明示范结构（ORCA vs APF）比“有没有 BC”更关键。

### G. CTDE 优化：MAPPO 与 MATD3

**MAPPO。** 共享 HeteroEncoder Actor；联合 Critic 输入 $3\times64=192$ 维图观测（不读逃逸机真值）。Actor 输出四维 tanh-Gaussian，映射为名义速度；log-prob 含 tanh 雅可比。对概率比 $\rho_t$，

$$
L^{\mathrm{CLIP}}=\mathbb E\big[\min(\rho_t A_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)\big],\quad\epsilon=0.08,
$$

$$
L_{\mathrm{actor}}=-L^{\mathrm{CLIP}}-\beta_H H[\pi_\theta]+\lambda_t\kappa\,\mathrm{KL}(\pi_\theta\|\pi_{\mathrm{ref}}),
$$

其中 $\beta_H=0.01$，GAE 取 $\gamma=0.995$、$\lambda=0.95$。rollout 长 32，minibatch 1024，每更新最多 4 epoch，Actor/Critic 分开反传，梯度范数裁剪 1.0。默认预算 $5\times10^6$ 决策步、128 并行环境。

**MATD3。** 同观测与编码器；共享确定性 Actor；Twin Critic 输入联合观测与联合动作（3×256 LayerNorm-ReLU）。目标网络、目标动作噪声、延迟 Actor 更新、TD3-BC 价值项与冻结 Actor 的 MSE 锚定与 MAPPO 不同。主表只能作同协议对照，不能把差异仅归因于 PPO/TD3 名称。

### H. AEG 课程与布局课程

AEG 在 medium/hard/severe 间按滑动窗口（长 50）捕获率选下一局：优先补齐样本不足档（每档至少 5）；其次从中等带 $[0.5,0.9]$ 采样；全局过高偏难、过低偏易。冷启动为 medium。LayoutCurriculum：70% 从未碰撞布局池重放并加至多 1.5 m 出生扰动，30% 采新布局。终评关闭 AEG，三档固定。消融中 `no_aeg` 相对主表口径 `full` 仅小幅下降，说明 AEG 更接近训练分布调度，而非捕获率单调增益器。

### I. 半空间刹车安全执行

对可见圆柱 $j$，间隙 $\delta_j$、外法向 $n_j$、内向速度 $v_{\mathrm{in}}$，滞后 $\tau=0.25$ s、刹车加速度 $a_b=1.5$ m/s$^2$、硬间隙 $m_{\mathrm{hard}}=0.1$ m：

$$
b_j=\tau v_{\mathrm{in}}+\frac{v_{\mathrm{in}}^2}{2a_b},\qquad
\underline u_j=-2(\delta_j-m_{\mathrm{hard}}-b_j)_+
\quad\text{（再截断到速度界）}.
$$

连同北侧边界与速度圆盘，经 12 次循环投影

$$
v\leftarrow\Pi_{\mathrm{disk}}\circ\Pi_{\mathrm{boundary}}\circ\Pi_{\mathrm{halfplanes}}(v),
$$

并输出残差 $\rho$；$\rho>10^{-3}$ 或逃离超时标记为未解约束。侵入时以有界逃离速度返回进入侧。**该层是局部可行化控制器，不是 Lyapunov/CBF 不变集证明。** 消融表明关闭安全层时捕获率未必下降，但过程障碍接触与全体坠毁显著恶化——安全层主要改善团队保全，而非抬高捕获率。

### J. 模块耦合与信息流结构分析

可将 SAGE 组件按控制角色归纳为四类：

| 角色 | 模块 | 作用对象 | 主要效应（相对证据） |
| --- | --- | --- | --- |
| 意图先验 | ORCA→BC + $\lambda_t$KL | Actor 参数流形 | 去掉后捕获↓、goal↑（消融） |
| 局部表征 | HeteroEncoder | 观测→隐状态 | 扁平化后捕获明显下降 |
| 时序前馈 | EPN | 目标节点特征 | 条件性、中等；非充分条件 |
| 分布调度 | AEG / Layout | 训练场景分布 | 影响难度均衡，非单点拔高 |
| 执行契约 | Safety $S$ | $a^{nom}\to a^{exe}$ | 主要降过程接触/坠毁 |

**耦合关系。** （1）BC 与 KL 耦合：当前主线同时启用，缺少因子分解。（2）EPN 与 Hetero 耦合：预测只作为目标节点通道，收益依赖编码器是否保留该通道语义。（3）AEG 与教师结构耦合：硬档放跑问题在 APF 教师线上更突出，AEG 不能单独补救错误先验。（4）安全层与策略解耦于比较协议：训练可绕过（`no_safety`），但终评主表统一开启。上述结构分析限定在当前 Dec-POMDP 与固定 `goal_avoid` 对手，不外推为通用 MARL 架构结论。

### K. 训练与评测流程

**算法 1（SAGE-Pursuit / MAPPO 主线）**

1. **示范采集：** medium 档 ORCA 闭环，保留成功/近成功回合，按回合划分 $\mathcal D_E^{\mathrm{train/val}}$；标签为 $a^{nom}$。
2. **行为克隆：** 最小化 $\mathcal L_{\mathrm{BC}}$ 得 $\pi_{\mathrm{BC}}$；同步可预热 EPN。
3. **RL 初始化：** Actor←$\pi_{\mathrm{BC}}$，冻结 $\pi_{\mathrm{ref}}$；`--from-bc` 主线不在动作中混入教师。
4. **在线采集：** AEG 选难度、LayoutCurriculum 选布局；EPN 读历史得 $\hat Y$；Hetero 编码 $\tilde o$；Actor 采样 $a^{nom}$；安全层得 $a^{exe}$；`hold_decision` 聚合 10 子步并结算 $R_t$。
5. **更新：** GAE/PPO 更新 Actor–Critic；按 $\lambda_t$ 施加 KL；用同 episode 未来真值更新 EPN；记录诊断。
6. **存优与终评：** 按确认评测保存检查点；关闭 AEG，在 8 方法×3 难度×200 局、共同种子与同一 $S$ 下冻结终评。

MATD3 主线替换步骤 5 的更新器（Twin Critic、延迟 Actor、MSE 锚定），观测与执行契约不变。BC-ORCA 作为独立基线跳过步骤 3–5，直接评测 $\pi_{\mathrm{BC}}$。
## V. 实验与分析

### A. 实验设置、基线与指标

冻结终评以 `results/final-all-algo-200-pre-rebuild/` 为**唯一主结果口径**（`summary.pre-matd3-rebuild-20261127-174505.json`、`table.csv`、`table.md`）。后续同协议重评、term-v2 复评或多训练种子重训存在波动，本文不改写主表，以免同一系统出现多套绝对捕获率。每种方法、每个难度运行 200 局，环境并行度为 100，种子从 4,000,000 连续取值；物理步长为 0.02 s，决策周期为 0.2 s，最大回合长度为 3200 个物理步。场景为 PEG full（16 个静态圆柱和 3 个动态圆盘），感知为 MID-360，出生为 `one_side`，所有规则和学习方法都使用同一半空间刹车层。学习检查点对应当时冻结的 `bc-orca-300/bc_orca.pt`、`mappo-bc-rl/mappo_eval.pt` 和 `matd3-bc-rl/matd3_eval.pt`。

比较方法包括 APF、FRPN、ORCA、CBF-QP、MPC、BC-ORCA、MAPPO 和 MATD3。终局指标包括捕获率、goal 率、超时率、静态/动态终局碰撞、越界、物理失效和平均捕获决策步数。过程指标包括追捕机障碍接触率、队友接触率和安全完成率。安全完成定义为捕获回合中没有追捕机障碍接触、队友接触、边界事件或物理失效；它不是形式化安全概率。主表是固定检查点上的单次冻结评测，不应解释为跨训练随机性的置信区间。

#### 对照算法说明（写作终稿时应保留的定义）

以下 8 种方法共享同一观测接口（MID-360 航迹 + 可见圆柱）、同一半空间刹车执行层与同一终局定义；差异仅在**名义速度意图**如何生成。

| 方法 | 类型 | 名义意图如何生成 | 写作注意 |
| --- | --- | --- | --- |
| APF | 规则 | 目标吸引 + 队友/圆柱/边界排斥的势场合力，归一后乘水平速度上限 | 局部反应场，易短视 |
| FRPN | 规则 | 比例导引式视线旋转率项 + 速度跟踪修正（有限加速度） | 更偏跟踪，弱于结构化避障封堵 |
| ORCA | 规则 | 在偏好速度附近求互惠速度障碍半平面可行速度 | 本文 ORCA-BC 的教师 |
| CBF-QP | 规则 | \(\min\|v-v_{\mathrm{pref}}\|^2\)，约束为障碍/队友/高度半空间（刹车距离形式的 CBF） | 单步 QP 投影，非长时域规划 |
| MPC | 规则 | 短时域（约 1.6 s）滚动速度优化，二次代价 + 半空间约束 | 比 CBF 更重，仍非学习 |
| BC-ORCA | 模仿 | 冻结行为克隆策略，拟合过滤前 ORCA 意图；评测时不再 RL | 衡量“纯 BC”上限 |
| MAPPO | CTDE-RL | ORCA-BC 初始化 + 衰减 KL 锚 + HeteroEncoder/EPN/AEG；clipped PPO | **主方法**；非 TRPO |
| MATD3 | CTDE-RL | 同观测与 BC 初始化；确定性 Actor + Twin Critic + MSE 锚定 | 同协议对照，勿归因于名称差异 |

图：主表捕获率柱状图见 `docs/figures/capture_rate_by_difficulty_zh.png`（与下表数值一致）。

### B. 主结果

| 方法 | medium 捕获率/% | hard 捕获率/% | severe 捕获率/% | 等权平均/% |
| --- | ---: | ---: | ---: | ---: |
| APF | 66.5 | 78.0 | 78.5 | 74.3 |
| FRPN | 28.0 | 25.0 | 28.0 | 27.0 |
| ORCA | 67.5 | 65.5 | 60.5 | 64.5 |
| CBF-QP | 65.5 | 55.5 | 66.5 | 62.5 |
| MPC | 64.0 | 74.5 | 61.5 | 66.7 |
| BC-ORCA | 58.5 | 67.0 | 42.5 | 56.0 |
| MAPPO | 79.5 | 83.0 | 80.5 | 81.0 |
| MATD3 | 56.5 | 68.0 | 42.0 | 55.5 |

**结果读法（给终稿写作的要点）。**  
（1）**MAPPO 全面最高**：三档均为表内最高；相对同档最强规则基线分别高 12.0（vs ORCA medium）、5.0（vs APF hard）、2.0（vs APF severe）个百分点；等权平均较 ORCA 高 16.5 个百分点。  
（2）**规则基线并非无效**：APF 在 hard/severe 上很强（78.0%/78.5%），MPC 在 hard 达 74.5%，说明统一安全层下经典方法仍有竞争力；MAPPO 的优势应表述为“跨三档更稳的拦截”，而不是“规则方法失败”。  
（3）**BC-ORCA 暴露模仿上限**：等权仅 56.0%，severe 掉到 42.5% 且 goal 高，说明纯拟合 ORCA 意图不足以在高速逃逸下完成封堵；MAPPO 相对 BC-ORCA 在 severe 提升 38.0 个百分点，是 offline-to-online 增益的主要证据。  
（4）**MATD3 同初始化但不稳**：hard 尚可（68.0%），severe 崩到 42.0%、goal 54.0%，与 MAPPO 同档 goal 8.0% 形成对照——差异来自优化器/锚定形式，不能写成“TD3 必然更差”的通论。  
（5）**FRPN 最弱**（约 27%），主要起“弱制导对照”作用。  
（6）MAPPO severe：goal 8.0%、超时 9.5%；过程障碍接触 12.5%，安全完成率 74.0%。这些是同一协议下的描述性差异，不是显著性检验结果。

### C. 终局构成与状态机核查

当前冻结结果的每一行终局计数均可由 `summary.json` 合计为 200 局。以 MAPPO 为例，medium 为捕获 159、goal 12、超时 27、动态碰撞 1、越界 1；hard 为捕获 166、goal 17、超时 15、动态碰撞 2；severe 为捕获 161、goal 16、超时 19、动态碰撞 3、越界 1。静态碰撞和物理失效在这三行均为 0。BC-ORCA 与 MATD3 的 severe 捕获率分别为 42.5% 和 42.0%，不能沿用旧稿把 MATD3 写成 56.5%。

评测脚本还输出 `all_pursuers_crashed`，但当前 `resolve_termination` 只生成 outcome 0–7，没有 outcome=8 的赋值路径；因此该字段在现有结果中恒为 0。单架追捕机发生障碍、队友接触、越界或物理失效后会被禁用，回合继续；若所有追捕机均被禁用，当前实现不会专门终止，只能继续到其他终局或超时。论文不再把“全体追捕机失效”列为已经实现的独立终局。

### D. 专家先验与缺失对照

现有仓库提供 ORCA-BC 的独立报告和 BC-ORCA 冻结评测，但没有 BC-only 与 BC-init without KL 的 MAPPO/MATD3 对照。BC-ORCA 在三档捕获率为 58.5%、67.0% 和 42.5%，等权平均为 56.0%；该结果只能描述纯行为克隆策略在当前协议下的表现。BC 报告还显示训练/验证回合、筛选规则、标签动作语义、动作差异率和验证误差，支持将 ORCA 标签定义为过滤前意图。

MAPPO 与 MATD3 主线从同一 ORCA-BC Actor 初始化，并在训练期使用冻结参考约束，但仓库没有能分离 BC 初始化、参考 KL/锚定和后续 RL 的独立冻结结果。因而当前证据支持“BC→RL 组合与表中性能相关”，不支持仅凭主表把收益单独归因于 BC 初始化或 KL。独立训练种子汇总仍待补充。教师来源（ORCA 与 APF）的对照已完成，见下一小节；该对照回答的是“示范来自哪种规则教师”，而不是“去掉 KL 后还剩多少收益”。

### E. 教师来源对照：ORCA 与 APF

为检验专家先验的结构是否影响后续 offline-to-online 增益，本文在同一观测接口、同一训练预算（$5\times10^6$ RL 步、128 并行环境）、同一 AEG 课程与同一半空间执行层下，另训一套 APF 教师链路，并与 ORCA 教师链路做并排终评。APF 链路产物为 `bc-apf-300`、`mappo-bc-apf`、`matd3-bc-apf`；对照终评冻结于 `results/teacher-compare-orca-vs-apf-200/`（归档副本 `results/teacher-compare-orca-vs-apf-200-frozen/`）。协议与主表一致：PEG full、MID-360、`one_side`、统一安全层、每方法每难度 200 局、`seed_start=4,000,000`。需要强调：该表与第 V.B 节冻结主表来自不同评测批次（场景/植物实现可能随仓库重建变化），**绝对捕获率不可与主表逐格混用**；本节只讨论同一对照表内的相对关系。

| 方法 | medium | hard | severe | 等权平均 | severe goal 率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ORCA | 0.615 | 0.655 | 0.580 | 0.617 | 0.405 |
| APF | 0.610 | 0.690 | 0.590 | 0.630 | 0.285 |
| BC-ORCA | 0.620 | 0.635 | 0.515 | 0.590 | 0.275 |
| BC-APF | 0.710 | 0.645 | 0.670 | 0.675 | 0.180 |
| MAPPO（ORCA 教师） | 0.725 | 0.730 | 0.775 | 0.743 | 0.065 |
| MAPPO-APF | 0.680 | 0.610 | 0.540 | 0.610 | 0.365 |
| MATD3（ORCA 教师） | 0.595 | 0.660 | 0.650 | 0.635 | 0.180 |
| MATD3-APF | 0.120 | 0.160 | 0.160 | 0.147 | 0.445 |

表注：捕获率为 200 局比例；goal 列为 severe 档逃逸成功比例，用于刻画“放跑”失败形态。

**1）BC-APF 可以较强，但不等于可迁移的拦截先验。**  
对照表中 BC-APF 等权平均为 0.675，高于 BC-ORCA 的 0.590，也高于规则 APF 本身（0.630）。BC 报告显示：APF 示范验证归一化 MSE 为 0.1059，高于 ORCA 的 0.0756；闭环短评中 student/teacher 捕获率约为 0.66/0.69。这表明行为克隆能够平滑 APF 的局部势场意图，并在中等难度附近形成可用追逐策略。APF 教师在 hard 档本身具有竞争力（0.690），因此“BC-APF 不错”首先反映的是**反应式势场在本协议局部几何下的可模仿性**，而不是已经学到跨速度档稳定的协同封堵。

**2）ORCA→MAPPO 拉开差距，APF→MAPPO 未能拉开甚至在硬档回退。**  
ORCA 教师线上，MAPPO 相对 BC-ORCA 在 medium/hard/severe 分别提升约 10.5、9.5 和 26.0 个百分点，severe 捕获率达到 0.775，且 severe goal 率降至 0.065，呈现“更主动拦截、更少放跑”的终局形态。APF 教师线上，MAPPO-APF 相对 BC-APF 在 medium 略降（0.710→0.680），hard 下降（0.645→0.610），severe 明显下降（0.670→0.540）；同时 severe goal 率由 0.180 升至 0.365。也就是说，同一套 MAPPO+AEG+衰减 KL 日程下，**示范来源决定了强化学习更容易优化到哪类终局**：ORCA 先验更易导向拦截，APF 先验在难度升高后更易退回“跟一段后放跑”。

**3）机理解释：局部势场盆地与速度空间半平面先验不对称。**  
ORCA 在速度空间构造互惠避碰半平面，示范动作编码了可通行速度与接近几何，适合作为后续回报优化的结构化起点。APF 输出的是瞄准吸引与障碍/队友排斥的合力方向，属于局部反应场；在窄通道与高速逃逸下更容易陷入短视方向选择，而不是多机封堵航路。训练中策略又以冻结 BC 为 KL 锚：早期被约束在教师行为流形附近，锚衰减后继续搜索。若该流形本身缺乏可迁移的拦截结构，则 online 阶段难以自发长出 ORCA-MAPPO 那种低 goal 策略。对照还显示 APF 标签拟合残差更大，Actor 初始化更噪，也会削弱 PPO 在硬档上的稳定改进。

**4）MATD3-APF 进一步暴露“错误先验 + 锚衰减”的脆弱性。**  
MATD3-APF 三档捕获率仅约 0.12–0.16，severe goal 率达 0.445；其训练期确认最好捕获率曾到约 0.62，但最终落盘评测崩溃到约 0.10。这与 ORCA 教师的 MATD3（平均约 0.635）形成对比，说明 offline-to-online 对教师结构敏感：当 BC 正则随进度降到零时，APF 先验更难稳住价值学习。

**5）对 RQ1 的限定回答。**  
教师对照支持如下描述性结论：在当前协议与预算下，**专家示范的结构质量比“有没有 BC”更关键**；ORCA 意图示范与 MAPPO 组合可观察到稳定的跨难度拦截增益，而 APF 意图示范虽能得到较强的 BC 策略，却不能保证后续 RL 继续提升，甚至在 hard/severe 上出现捕获下降与 goal 上升。该结果仍不能替代 BC-only 与 BC-init without KL 的因子分解实验，也不能外推为任意势场教师都无效。

### F. 模块消融

MAPPO 模块消融的训练与变体终评冻结于 `results/mappo-ablation-eval-term-v2-200/`（归档 `results/mappo-ablation-eval-term-v2-200-frozen/`）。协议为 PEG full、MID-360、`one_side`、每变体每难度 200 局、`seed_start=4,000,000`；训练预算与全模型对齐（$5\times10^6$ RL 步）。变体定义为：`full` 全模型；`no_bc` 去掉 BC 热启动与 KL 锚；`no_epn` 关闭预测特征；`no_hetero` 以扁平 MLP 替换类型感知编码器；`no_aeg` 训练难度固定 medium；`pure` 同时去掉 BC/EPN/AEG；`no_safety` 训练与执行绕过安全层；`full_safety_off` 使用同一 `full` 权重仅在评测时关闭安全层。

为消除“同一全模型出现两套绝对捕获率”，本节将 `full` **统一锚定为第 V.B 节主表 MAPPO**（0.795 / 0.830 / 0.805，等权 0.810）；其余变体仍用消融批次评测，只作相对模块贡献解读，不再另报一套全模型主结果。

| 变体 | medium | hard | severe | 等权平均 | 平均 goal 率 | 平均过程障碍接触率 | 平均全体坠毁率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full（主表口径） | 0.795 | 0.830 | 0.805 | 0.810 | 0.075 | 0.137 | 0.000 |
| no_aeg | 0.795 | 0.780 | 0.705 | 0.760 | 0.067 | 0.117 | 0.000 |
| no_epn | 0.685 | 0.785 | 0.685 | 0.718 | 0.082 | 0.160 | 0.000 |
| no_hetero | 0.545 | 0.545 | 0.460 | 0.517 | 0.142 | 0.162 | 0.000 |
| no_bc | 0.360 | 0.420 | 0.400 | 0.393 | 0.480 | 0.113 | 0.000 |
| pure | 0.385 | 0.390 | 0.385 | 0.387 | 0.398 | 0.140 | 0.000 |
| no_safety | 0.750 | 0.755 | 0.715 | 0.740 | 0.032 | 0.640 | 0.182 |
| full_safety_off | 0.730 | 0.710 | 0.750 | 0.730 | 0.008 | 0.693 | 0.245 |

表注：`full` 的捕获/goal/过程障碍接触来自主表冻结评测；其余变体的全体坠毁率为 `all_pursuers_crashed/200` 的三档平均。过程障碍接触率与终局碰撞需分开解读。

**相对结论如下。**  
（1）**专家先验最关键**：`no_bc` 与 `pure` 平均捕获率约 0.39，相对 `full` 下降约 42 个百分点，且平均 goal 率升至约 0.40–0.48，说明去掉 BC 热启动与 KL 锚后，策略更易退化为放跑/跟丢，而不是稳定拦截。  
（2）**类型感知表征有稳定贡献**：`no_hetero` 平均捕获率约 0.517，相对 `full` 下降约 29.3 个百分点，三档均明显变差。  
（3）**EPN 为条件性、中等增益**：`no_epn` 平均 0.718，相对 `full` 下降约 9.2 个百分点；medium 下降更明显（0.795→0.685），hard 甚至略高，符合“短时预测改善局部时机、但非充分条件”的预期。  
（4）**AEG 主要影响难度均衡而非单点拔高**：`no_aeg` 等权平均 0.760，相对主表口径 `full` 低约 5.0 个百分点，但 hard 仍接近；其训练固定 medium，不能据此把 AEG 写成捕获率单调增益器，更应理解为训练分布调度。  
（5）**安全层主要改善团队存活与过程接触，而不是抬高捕获率**：`no_safety` / `full_safety_off` 平均捕获率仍约 0.73–0.74，但过程障碍接触率升至约 0.64–0.69，全体坠毁率约 0.18–0.25；`full` 对应坠毁率为 0。因此，把安全层解释为“提高捕获率的关键模块”并不准确；它更接近统一执行契约下的可行性与团队保全机制。

上述消融支持 RQ1/RQ2/RQ3 的限定回答：专家先验与类型化表征对捕获最敏感；安全执行对过程接触与团队坠毁最敏感；EPN/AEG 需按难度条件解释。消融变体缺少与主表完全同批的多种子重复，不能给出显著性区间。

### G. 安全、行为和效率分析

当前主表提供了完整的过程指标。MAPPO 的追捕机障碍接触率在 medium、hard、severe 分别为 14.5%、14.0% 和 12.5%，队友接触率均为 0；安全完成率分别为 73.5%、76.0% 和 74.0%。ORCA 的对应安全完成率为 64.5%、60.5% 和 58.0%，但这些指标是固定评测场景中的回合比例，不是安全保证。MAPPO 的平均捕获决策步数为 54.2、59.5 和 58.3，分别约为 10.84、11.90 和 11.66 s。高层推理耗时、动作过滤修正幅度和约束残差没有在冻结主表中汇总，不能从捕获率推断计算效率或过滤器收益。

终局碰撞与过程接触必须分开。MAPPO 三档动态终局碰撞为 1、2 和 3 局/200 局，静态终局碰撞均为 0；过程障碍接触率高于终局碰撞率，说明两者统计的是不同事件。安全层代码同时报告恢复和未解约束诊断，但当前主表未保存这些逐回合分布。典型行为和失败案例需要基于原始轨迹另行补充，单条轨迹不能证明协作机制。

### H. 适用边界

当前评估固定了逃逸脚本、16 个静态圆柱、3 个动态圆盘、MID-360 几何航迹代理、队友位置/速度共享、三机规模、one_side 出生和 Hummingbird 仿真植物。尚未验证感知噪声以外的传感器失效模式、通信丢包、不同逃逸策略、场景外泛化、双方同时学习、真机飞行或形式化安全性质。环境配置中的 planar 默认值也不代表本终评；主表由代码显式切换到 free_3d。上述条件是任务边界，不应外推为通信受限鲁棒性、对抗泛化或真实飞行安全。

### I. Gazebo / PX4 SITL 软件在环（控制链路迁移）

Isaac 终评负责**算法语义保真**（并行 PEG、MID-360 几何航迹、统一终局统计）。为衔接实机软件栈，仓库另实现 **Gazebo Harmonic + PX4 SITL + ROS 2** 软件在环路径，用于验证：Offboard 解锁/起飞、速度指令下发、圆柱世界碰撞体、多机命名空间与策略节点部署。**不在 Gazebo 中重训策略，也不把 SITL 录像统计替换主表。**

**栈与场景。**  
- 世界：`configurable-pursuit/ros2_bridge/gazebo/sage_cylinders.sdf`（与训练布局对齐的 16 静态圆柱 + 3 动态柱；物理引擎 DART）。  
- 飞控：PX4 SITL 多实例（`px4_1/2/3` 追捕，`px4_0` 逃逸），MAVLink / XRCE-DDS，话题 `/px4_N/fmu/...`。  
- 策略：将 Isaac 训练得到的 MAPPO 导出为 TorchScript（`results/mappo-bc-rl/export/policy_mean_command.ts`），由 `multi_policy_offboard_node` / Offboard 节点以名义速度意图驱动；地面站可用 QGroundControl（UDP 14550）。  
- 已验证阶段：单机 Offboard + TorchScript（见 `docs/SITL_SINGLE_UAV_PASSED.md`）；多机圆柱世界 + MAPPO 在环演示与录像（2026-12-11，`results/sitl-mappo-gazebo-video-20261211/`）。

**代表性终局。** 侧上方视角完整回合录像 `gazebo_mappo_side_top_full.mp4`（约 60 s）日志记录 `EPISODE END reason=captured outcome=1 capture_id=2`，表明至少一局多机 SITL 在环捕获成功。备选整窗录像 `gazebo_mappo_full_episode.mp4` 存在 `all_pursuers_crashed` 终局，说明该链路仍会出现团队失效，**不能**据此声称 SITL 已达到 Isaac 主表捕获水平。

**图注建议（终稿插图）。**

![Gazebo sage_cylinders 世界与静态圆柱实体树](figures/gazebo/frame_t5.jpg)

图 I-1. Gazebo `sage_cylinders`：圆柱障碍与 Entity Tree（`static_*`）；单机/多机 SITL 共用该世界。来源：录像帧 `frame_t5.jpg`。

![侧上方视角：四旋翼在圆柱间机动](figures/gazebo/side_t12.jpg)

图 I-2. 侧上方视角下的飞行与圆柱间隙（`side_t12.jpg`，截自 `gazebo_mappo_side_top_full.mp4`）。

![多机在环：追捕机与圆柱场景](figures/gazebo/ep_t40.jpg)

图 I-3. 多机在环画面（`ep_t40.jpg`）；可见多架 x500 与圆柱。QGC 可用于航迹监视。

![追捕构型示意（俯视偏侧）](figures/gazebo/preview_t25.jpg)

图 I-4. 俯视偏侧：圆柱场中的多机相对位置（`preview_t25.jpg`）。

**写作边界（必须写进终稿）。**  
1. Gazebo/SITL 证明的是**部署与控制链路**，不是第二套 200×3 主表。  
2. 感知在 SITL 中可为里程计桥接 / 简化航迹，与 Isaac MID-360 几何代理不完全等价。  
3. 动态障碍在 Gazebo 中为可见柱体碰撞模型；Isaac 训练侧动态物为圆盘语义——表述时写“布局对齐的圆柱世界”，勿写“感知与植物字节级一致”。  
4. 实飞仍需校准刹车参数、禁飞区与 failsafe；本文不外推真机成功率。

## VI. 结  论

本文研究固定脚本逃逸机下、局部观测三维多无人机协同追捕中的专家先验学习问题，构建了从名义意图、半空间动作过滤到 Lee 内环执行的统一接口。冻结主表（`final-all-algo-200-pre-rebuild`）在三档速度下包含 8 种方法、每档 200 局；MAPPO 捕获率为 79.5%、83.0% 和 80.5%（等权 81.0%），高于同协议规则基线和 BC-ORCA/MATD3。教师来源对照表明：ORCA 意图示范能够支撑 MAPPO 形成跨难度拦截增益，而 APF 意图示范虽可得到较强 BC，却不能保证后续 RL 继续提升。模块消融显示：去掉 BC 锚与异构编码对捕获最敏感；关闭安全层主要恶化过程接触与团队坠毁。Gazebo + PX4 SITL 多机软件在环进一步表明，导出的 MAPPO 策略可经 Offboard 速度接口在圆柱世界中运行并观测到捕获终局，但该链路不替代 Isaac 统计主表。现有证据仍不能把 BC 初始化与 KL 正则完全因子分解，也不能把 EPN/AEG 解释为无条件单调增益。结论限于 free_3d Isaac 终评、MID-360 几何代理、可靠队友共享、固定 `goal_avoid` 对手，以及控制栈层面的 SITL 演示。

## 附录 A  复现与统计待补清单

1. 补充 MAPPO/MATD3 实际训练输出目录中的代码提交、运行参数、训练随机种子和检查点哈希；当前冻结主表只保存外部路径元数据。
2. 若需报告训练不确定性，可另行给出多种子均值/区间；正文主表仍固定采用 `final-all-algo-200-pre-rebuild` 单次冻结结果，不与后续重训/复评混写。
3. 补充 BC-init without KL（保留 BC 初始化但去掉参考 KL）以及 EPN 预测误差曲线。APF-teacher 对照已归档于 `results/teacher-compare-orca-vs-apf-200-frozen/`；MAPPO 模块消融已归档于 `results/mappo-ablation-eval-term-v2-200-frozen/`（`full` 与主表统一）。
4. 补充完整终局状态机说明，尤其说明 outcome=8 未在当前 `resolve_termination` 中生成，以及全体追捕机禁用时的实际行为。
5. 补充安全层逐回合恢复、未解约束、动作修正幅度和残差分布。
6. 补充 `mappo_eval.pt` 与 `matd3_eval.pt` 的可定位仓库路径、提交号、数据版本和许可证；当前仓库仅保存 `eval.json` 和主表摘要。

## 附录 B  公式—实现对应表（内部审计材料）

| 公式/模块 | 实现位置 | 当前核对结果 |
| --- | --- | --- |
| 自由三维设置 | `training/mappo.py:_radar5_settings` | dt=0.02 s，目标高度 5 m，失效高度 0.5–14 m，最大水平速度 4 m/s |
| 逃逸机速度档 | `training/aeg.py:LEVEL_SPEED` | medium=(1.46,0.84)，hard=(1.52,0.88)，severe=(1.72,1.00) m/s |
| MID-360 视场与航迹 | `env/mid360.py` | 0.2–16 m，360°，-7°–52°，10 Hz，带噪声/丢检/遮挡/共享航迹 |
| 64 维图观测 | `training/hetero.py:graph_observation` | 10+22+2×7+3×6=64；三类 128 维、2 头注意力 |
| EPN 输入与标签 | `training/epn.py` | 10 步历史、16 维输入、5 步未来、15 维输出；未来真值只作训练监督 |
| BC 标签和误差 | `examples/bc_orca.py`、`results/bc-orca-300/bc_report.json` | 过滤前 ORCA 意图；验证 normalized MSE=0.0756338 |
| 捕获和终局 | `env/task.py`、`env/config_loader.py` | 0–7 状态码；任一存活追捕机三维扫掠接触；无 outcome=8 赋值 |
| 决策步推进 | `radar5_contract.py:physics_substeps`、`mappo.py:hold_decision` | 0.2 s 决策保持 10 个 0.02 s 子步 |
| 参考策略约束 | `training/mappo.py:reference_scale`、训练 loss | 前 20% 权重 1，随后线性降至 0；KL 系数 0.5 |
| AEG | `training/aeg.py:DiscreteAEG` | 窗口 50，中等带 [0.5,0.9]，每档至少 5 个样本 |
| 动作过滤 | `env/pursuer_safety.py:SafetyController` | 12 次静态半空间循环投影，残差显式报告，不保证可行性 |
| 冻结主表（唯一主结果） | `results/final-all-algo-200-pre-rebuild/` | 8 方法×3 难度×200 局；MAPPO 等权 81.0% |
| ORCA/APF 教师对照 | `results/teacher-compare-orca-vs-apf-200-frozen/` | 同协议并排终评；绝对率不与主表混用 |
| MAPPO 模块消融 | `results/mappo-ablation-eval-term-v2-200-frozen/` | 变体相对贡献；`full` 锚定主表 MAPPO |
| APF-BC 报告 | `results/bc-apf-300/bc_report.json` | 验证 normalized MSE=0.1059；闭环 student≈0.66 |
| Gazebo 世界 | `ros2_bridge/gazebo/sage_cylinders.sdf` | 16+3 柱；Harmonic + DART |
| SITL 录像/截帧 | `results/sitl-mappo-gazebo-video-20261211/`，`docs/figures/gazebo/` | 多机 Offboard 演示；非主表统计 |
| 终稿交接包 | `docs/PAPER_WRITING_HANDOFF.md` | 口径、算法、图表、禁止写法 |

## 附录 C  证据边界与相关工作定位

本文不把 EPN、注意力、AEG、MAPPO、ORCA 或动作过滤器本身宣称为原创算法。Chen 等（IEEE RA-L, 2025）与本文在局部观测多无人机追逃、目标预测和注意力表示上存在重叠；Peng 等（IEEE/CAA JAS, 2025）与本文在有限视场协同追逃任务上存在重叠；Tiapkin 等（ICLR, 2024）已讨论 BC 参考策略与 KL 正则化。本文的可检验差异是具体的专家动作接口、冻结参考策略、训练—执行分层和统一评测协议，但其独立贡献仍依赖多种子、缺失对照和源码版本审计。当前仓库的冻结主表支持 8 方法协议内的描述性比较，不支持将组合模块拆分为已证实的独立因果贡献。

## 参考文献

[1] van den Berg J, Guy S J, Lin M, Manocha D. Reciprocal n-body collision avoidance. In: *Robotics Research*. Springer, 2011.

[2] Schulman J, Wolski F, Dhariwal P, Radford A, Klimov O. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.

[3] Yu C, Velu A, Vinitsky E, et al. The surprising effectiveness of PPO in cooperative multi-agent games. *NeurIPS*, 2022.

[4] Lowe R, Wu Y I, Tamar A, et al. Multi-agent actor-critic for mixed cooperative-competitive environments. *NeurIPS*, 2017.

[5] Fujimoto S, van Hoof H, Meger D. Addressing function approximation error in actor-critic methods. *ICML*, 2018.

[6] Ross S, Gordon G, Bagnell D. A reduction of imitation learning and structured prediction to no-regret online learning. *AISTATS*, 2011.

[7] Ho J, Ermon S. Generative adversarial imitation learning. *NeurIPS*, 2016.

[8] Nair A, McGrew B, Andrychowicz M, et al. Overcoming exploration in reinforcement learning with demonstrations. *ICRA*, 2018.

[9] Fujimoto S, Gu S S. A minimalist approach to offline reinforcement learning. *NeurIPS*, 2021.

[10] Ames A D, Xu X, Grizzle J W, Tabuada P. Control barrier function based quadratic programs for safety critical systems. *IEEE Transactions on Automatic Control*, 2017.

[11] Hochreiter S, Schmidhuber J. Long short-term memory. *Neural Computation*, 1997, 9:1735–1780.

[12] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need. *NeurIPS*, 2017.

[13] Kipf T N, Welling M. Semi-supervised classification with graph convolutional networks. *ICLR*, 2017.

[14] Veličković P, Cucurull G, Casanova A, et al. Graph attention networks. *ICLR*, 2018.

[15] Tiapkin D, et al. Demonstration-Regularized RL. *ICLR*, 2024.

[16] Chen J, et al. Online Planning for Multi-UAV Pursuit-Evasion in Unknown Environments Using Deep Reinforcement Learning. *IEEE Robotics and Automation Letters*, 2025. DOI: 10.1109/LRA.2025.3583620.

[17] Peng Z, et al. Multi-UAV Cooperative Pursuit Strategy With Limited Visual Field in Urban Airspace: A Multi-Agent Reinforcement Learning Approach. *IEEE/CAA Journal of Automatica Sinica*, 2025. DOI: 10.1109/JAS.2024.124965.

[18] Agarwal R, et al. Deep reinforcement learning at the edge of the statistical precipice. *NeurIPS*, 2021.

[19] 项目代码、配置、数据和冻结评测记录：当前仓库 `configurable-pursuit/`、`results/final-all-algo-200-pre-rebuild/`（唯一主结果）、`results/bc-orca-300/bc_report.json`、`results/bc-apf-300/bc_report.json`、`results/teacher-compare-orca-vs-apf-200-frozen/`、`results/mappo-ablation-eval-term-v2-200-frozen/`、`results/sitl-mappo-gazebo-video-20261211/` 与 `docs/PAPER_WRITING_HANDOFF.md`；远程仓库地址、提交号、数据版本和许可证待补。


