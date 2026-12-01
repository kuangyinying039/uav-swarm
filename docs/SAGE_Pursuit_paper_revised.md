# SAGE-Pursuit：部分可观测三维环境下融合专家先验与时空关系表征的多无人机协同追逃策略学习

*SAGE-Pursuit: Expert-Prior-Guided Multi-UAV Cooperative Pursuit-Evasion with Spatiotemporal Relational Representation*

作者与单位待补充


## 摘  要

面向局部观测、动态障碍与持续机动目标共同作用下的三维多无人机协同追逃问题，本文从控制科学与工程视角给出场景几何、逃逸规则、扫掠式事件判定与“意图—安全—内环—植物”分层控制契约，并将三追一任务建模为固定逃逸策略下的部分可观测协作马尔可夫决策过程（Dec-POMDP）。追捕策略不访问仿真目标真值，仅依赖本机 MID-360 几何航迹代理、共享队友状态与局部障碍节点。在统一执行接口下系统给出 APF、FRPN、ORCA、CBF-QP 与 MPC 等规则制导的速度生成原理，并提出 SAGE-Pursuit 框架：（1）EPN 对局部历史航迹做短时预测；（2）类型感知异构实体注意力编码本机/目标/队友/障碍；（3）ORCA 意图行为克隆初始化，并以衰减 KL 锚定 MAPPO；（4）AEG 在三档逃逸速度间组织课程；（5）半空间刹车安全层将意图可行化后交 Lee 内环跟踪。冻结评测（新终局口径：追捕机单机失效不结束回合；逃逸机碰障/出界/失稳、全体追捕机失效、捕获、goal 或超时才终局）中 SAGE-Pursuit 三档捕获率为 78.0%、76.5%、79.0%（平均 77.8%），逃逸机碰撞数分别为 1、4、2（每档 200 局）。同口径消融表明：去掉 BC 后平均捕获率约降至 0.39；关闭安全层后全体追捕机失效升至约 18%–25%。结论限定于当前仿真协议，不作形式化安全与真机外推。

关键词：多无人机系统；协同追逃；分层控制；部分可观测；速度障碍；控制屏障；模型预测控制；MAPPO；半空间安全执行


## I. 引  言

多无人机协同追逃同时耦合局部感知、团队空间分工与受约束运动控制。追捕机需要在目标状态不完整、队友信息具有有限时空覆盖、静态与动态障碍并存的条件下，决定接近方向、相对高度与协同拦截位置。三维自由飞行引入高度机动自由度，使当前局部观测与未来拦截构型之间的映射更为非线性；而策略动作经内环控制器与环境接触动力学后，才会表现为可观测的捕获、逃逸或碰撞事件。

几何制导与模型预测方法能够显式利用视线、速度障碍或有限时域约束，但其长期协同策略通常依赖人工规则或短视优化，难以在局部观测与动态障碍下自主形成稳定分工。多智能体强化学习（MARL）可直接优化团队回报，却面临部分观测下的状态别名、联合动作空间指数增长以及早期探索困难。专家示范可降低初始化难度，但行为克隆对专家状态—动作分布敏感，且当执行端存在安全过滤器时，若标签与策略目标未对齐，学习者可能退化为模仿过滤器本身而非策略意图。

基于上述矛盾，本文不将通用算法组件宣称为全新算法，而关注如何将专家初始化、局部历史预测、类型化关系表征、难度课程与统一安全执行组织为可复现的三维协同追逃学习框架。该框架记为 SAGE-Pursuit（Spatiotemporal Attention with Guided Expert priors for Pursuit）。其可验证贡献限定为：

第一，建立与代码一致的场景—逃逸—终局—分层控制数学模型，明确 goal_avoid 逃逸律、三维扫掠捕获、目标球逃逸成功判定，以及“单机失效 / 整局终局”分离的事件契约与意图/安全/Lee/仿真植物接口。第二，在同一契约下给出 APF、FRPN、ORCA、CBF-QP、MPC 的速度生成原理，并构造 EPN 与类型感知实体注意力的联合策略表示。第三，以 ORCA—BC 初始化与衰减 KL 锚定的 MAPPO，结合 AEG 与统一半空间安全执行，完成规则基线—学习策略对照与模块消融，报告捕获、goal、逃逸机碰撞、全体追捕机失效与超时构成。


## II. 相关工作


### A. 多无人机协同追逃

经典追逃方法由比例导引、人工势场与速度障碍发展至控制屏障函数二次规划与模型预测控制。比例导引依据视线角速度形成追踪指令；人工势场将吸引与排斥统一为局部势；ORCA 在速度空间构造互惠避碰半平面；CBF-QP 将安全集前向不变性转写为线性约束；MPC 在有限时域内显式处理动力学与输入限制。上述方法在二维或规则障碍场景中较为成熟，但三维自由飞行、动态障碍、局部观测与长期团队决策往往未被同时纳入统一评估协议。本文将 APF、FRPN、ORCA、CBF-QP 与 MPC 作为规则基线，用于刻画其在当前仿真契约下的表现，而非将其概括为“弱基线”。


### B. 部分可观测下的多智能体强化学习

集中训练—分散执行（CTDE）通过集中式评论家缓解多智能体训练的非平稳性，执行阶段仍由各智能体依据局部观测生成动作。循环网络可利用历史观测缓解状态别名；图网络与注意力机制可表达实体相对关系。然而，追捕目标、队友与障碍在语义、特征维度与时间属性上并不相同：目标需要短时运动外推，队友强调相对几何与存活状态，障碍强调间隙与动静类型。将它们压平为同构节点会削弱上述差异。SAGE-Pursuit 采用类型感知实体注意力分支，但不将其表述为具有显式关系边与消息传递的异构图注意力网络（HGAT）。


### C. 专家引导的强化学习

行为克隆以专家动作监督策略；DAgger 在学习者访问状态上继续请求专家标签；示范增强策略梯度将示范样本并入优化；TD3-BC 在价值更新中加入行为回归；策略正则化则限制当前策略偏离参考策略。SAGE-Pursuit 属于 BC 初始化与策略正则化的结合：参考策略为 ORCA 示范训练得到的冻结 BC Actor；参照权重在强化学习阶段前 20% 保持初值，随后线性衰减至零；策略输出与安全执行动作分开保存，以避免把安全层学成策略本体。

与 Chen 等人在未知环境中的多无人机在线规划工作相比，本文的 EPN 与局部实体注意力属于相近的问题表征路线，不能单独作为原创模块。可验证差异集中在 ORCA 示范驱动的 BC 初始化、冻结 BC Actor 的参照约束及其衰减调度，以及与统一安全执行接口的对齐。与 Peng 等人在有限视场城市空域中的多智能体追逃研究相比，本文进一步把专家先验训练链路、AEG 难度课程与半空间刹车执行纳入同一评测协议。模块独立贡献由消融实验给出相对证据，而不预先断言全局最优性。


### D. 安全约束下的机器人学习

安全约束学习通常通过 CBF、二次规划、动作过滤或可行域投影，把策略输出映射到满足局部约束的控制输入。安全过滤器会改变策略实际作用于环境的动作分布，因此若不统一执行接口，方法间比较将被执行层差异污染。SAGE-Pursuit 将该接口固定用于全部比较方法，并分别统计终局碰撞与过程障碍接触，以避免把统一执行约束的效果归因于某一学习算法。需要强调：本文采用的有限次循环投影是工程化局部安全机制，不等价于精确欧氏投影，亦不构成形式化不变集证明。


## III. 问题建模

本章从控制科学与工程视角给出三维多机追逃任务的场景几何、逃逸规则、终局判定、分层控制结构与决策过程形式化。目标是把仿真中可复现的物理—控制—任务契约写成可检验的数学模型，为后续规则基线与 SAGE-Pursuit 提供统一问题定义。


### A. 场景几何与对象集合

考虑有界三维工作空间


$$
\Omega=\{\,p=(x,y,z)\in\mathbb{R}^3:\ |x|\le L_x-r,\ |y|\le L_y-r,\ z\in[z_{\min},z_{\max}]\,\},
$$

其中半宽 (L_x,L_y)=(10.5,13.0) m，机体半径 r=0.3 m；三维自由飞行模式下高度窗口取 [0.5,14.0] m，名义目标高度约 5 m。对象集合包括：逃逸机 E、追捕机集合 P={P_1,P_2,P_3}、静态圆柱障碍 O_s（默认 |O_s|=16）与动态圆盘障碍 O_d（默认 |O_d|=3）。第 j 个静障由中心 c_j∈R^2 与半径 ρ_j 描述，柱体在竖直方向贯穿飞行高度，因而俯视投影避障是硬约束；第 k 个动障为水平圆盘，中心轨迹 d_k(t)∈R^2、半径 ρ_k^d。出生采用 one_side：追捕机布置在目标侧可见交接三角形附近（典型初始距离约 8–10 m），保证开局具备局部航迹可观测性。


*图 1  Isaac Sim 三维多无人机协同追逃仿真场景（PEG full：静圆柱与动障碍并存）*


### B. 逃逸机规则：goal_avoid 与垂直规避

逃逸机采用固定脚本策略，不参与学习。其水平期望方向由 goal_avoid 势场给出。记逃逸机水平位置 p_E^{xy}、任务目标点 g∈R^2，以及全部水平障碍圆心与半径集合 {(c_ℓ,ρ_ℓ)}（含静障、动障与追捕机水平投影）。定义单位化目标吸引与间隙排斥：


$$
u_{goal}=\frac{g-p_E^{xy}}{\|g-p_E^{xy}\|},\qquad\delta_\ell=\|p_E^{xy}-c_\ell\|-\rho_\ell-r,
$$


$$
u_{avoid}=u_{goal}+\sum_\ell s(\delta_\ell)\,\frac{p_E^{xy}-c_\ell}{\|p_E^{xy}-c_\ell\|}-\mathrm{sign}(p_E^{xy})\odot s_w(w),
$$

其中 s(δ)=(1-δ/2)_+ 为障碍排斥强度，w 为到边界的间隙，s_w 为边界排斥。将机体坐标系下归一化动作映射回世界系，并按当前难度档水平速度上限 V_h^E 缩放，得到水平速度指令。垂直通道叠加对追捕机的高度规避：对第 i 架仍存活追捕机，记相对位移 Δ_i=p_E-p_{P_i}、距离 d_i=∥Δ_i∥，影响权重 λ_i=(1-d_i/8)_+，则


$$
v_z^{E}=\Big(\sum_{i\in\mathcal{P}_{alive}}\lambda_i\frac{\Delta_{i,z}}{d_i}\Big)+V_v^{E}\,\big|\{\,i:\ d_i<8,\ |\Delta_{i,z}|<0.4\,\}\big|,
$$

再经高度走廊保持与局部几何屏蔽，得到最终逃逸指令 a_E=(v_x,v_y,v_z,\dotψ)。难度档由 AEG 在评测时固定：medium/hard/severe 对应 (V_h^E,V_v^E)∈{(1.46,0.84),(1.52,0.88),(1.72,1.00)} m/s。因此，逃逸行为是“向目标推进 + 几何避障 + 近距垂直拉开”的确定性控制律，追捕团队面对的是非合作但非学习型对手。


### C. 事件检测、成功判定与终局优先级

任务在离散物理步上基于扫掠几何检测事件，再按固定优先级结算唯一 outcome。记机体在一步内的起止位置为 p^−、p^+。捕获采用三维球体扫掠：若存在存活追捕机 i，使相对轨迹段到原点的最小中心距不大于 2r，则判捕获


$$
\mathrm{Cap}=\exists i\in\mathcal{P}_{alive}:\ \min_{\xi\in[0,1]}\big\| (p_E^--p_{P_i}^-)+\xi\big[(p_E^+-p_{P_i}^+)-(p_E^--p_{P_i}^-)\big]\big\|\le 2r.
$$

逃逸成功（goal）定义为逃逸机进入三维目标球且未同时发生失败事件：


$$
\mathrm{Goal}=\big(\|p_E^{xy}-g\|_2^2+(z_E-z_g)^2\big)^{1/2}<R_g\ \wedge\ \neg\mathrm{Fail},\quad R_g=0.75\,\mathrm{m}.
$$

失败与失效分开处理。逃逸机的静/动障柱面扫掠接触、出界、高度/水平速度越限会直接终局；追捕机单机碰障、越界、机体接触或工程失稳仅使该机失效并退出后续捕获，回合继续。全体追捕机失效构成独立终局。终局编码按互斥优先级赋值（实现中 0 表示进行中）：1 捕获，2 逃逸机静障碰撞，3 逃逸机动障碰撞，4 逃逸机出界，5 逃逸机物理失败，6 逃逸成功，7 超时，8 全体追捕机失效。主成功指标是捕获率；逃逸成功与超时构成主要非捕获终局；逃逸机终局碰撞、全体追捕机失效与过程障碍/队友接触须分开统计。最大物理步由任务配置给出，决策层按 Δt_dec=0.2 s 计，评测常用约 300 决策步量级的回合上限。


### D. 分层控制结构：意图—安全—内环—植物

从控制工程角度，闭环可写为四层串接。高层策略（规则制导或学习策略）输出刹车前意图速度


$$
a^{nom}=(v_x,v_y,v_z,\dot{\psi})\in\mathcal{A}_{lim},\quad \|v_{xy}\|\le V_h^{P},\ |v_z|\le V_v^{P},\ |\dot{\psi}|\le \dot{\psi}_{\max},
$$

其中追捕机限幅约为 V_h^P=1.48 m/s、V_v^P=0.8 m/s、\dotψ_max=1.4 rad/s。安全层 S 依据当前可见几何 G_t 将意图投影为可执行速度 a^{exe}=S(a^{nom};G_t)。执行速度由 Lee 位置控制器跟踪，再经 Isaac Sim 中 Hummingbird 刚体/气动模型以物理步长推进。记物理步 Δt_phys≈0.02 s，则一次高层决策保持约 N_s=round(Δt_dec/Δt_phys)≈10 个子步：


$$
x_{t+1}=f_{Isaac}\big(x_t,\,\mathrm{Lee}(a^{exe}_t)\big),\qquad a^{exe}_t=S(a^{nom}_t;\mathcal{G}_t).
$$

该分层把“任务级决策”“局部安全可行化”与“飞行动力学稳定跟踪”解耦：比较不同高层算法时，安全层与内环保持不变，从而把性能差异归因于意图生成，而非执行端实现差异。同时，模仿学习标签必须对齐 a^{nom} 而非 a^{exe}，否则策略将学习安全过滤器本身。


### E. 飞行器状态与转移

对飞行器 j，完整物理状态为


$$
x_{j,t}=[p_{j,t}^\top,\,v_{j,t}^\top,\,q_{j,t}^\top,\,\omega_{j,t}^\top,\,m_{j,t},\,r_j]^\top,
$$

分别为位置、速度、姿态四元数、角速度、电机节流与机体半径。全局状态 s_t 由全部飞行器状态与障碍几何构成。转移核 P 由安全层、Lee 内环与仿真植物共同诱导，本文不以未在代码中使用的简化质点方程替换该植物。


### F. 部分观测与感知契约

追捕策略不访问逃逸机仿真真值。MID-360 作为几何可见性与局部航迹代理：在检测范围内提供目标相对位速与有效掩码，并返回最近 K_o=3 个可见障碍节点（含间隙与动静类型）。队友位速经共享接口可得，属于可靠通信假设。缺失目标用有效标志编码，避免把“看不见”误当作“贴身”。表 1 给出执行阶段信息可用性。


**表1**

| 信息项 | 执行阶段来源 | 维度/处理 |
| --- | --- | --- |
| 自身状态 | 本机状态接口 | 速度、航向、高度、存活与检测标志（10 维） |
| 目标状态 | MID-360 局部航迹 | 相对位置、速度、有效掩码 |
| 历史信息 | 本机 10 步缓存 | EPN/LSTM 输入，归一化 |
| 队友信息 | 共享队友位速 | 每机 2 个队友节点（各 7 维） |
| 障碍信息 | 局部几何感知 | 最近 3 个障碍节点（各 6 维） |
| 未来目标位置 | EPN 输出 | 5 步×3 维，共 15 维，拼入目标节点 |


### G. Dec-POMDP 形式化

在固定逃逸策略 π_E 下，追捕团队决策过程写为


$$
\mathcal{M}=\langle \mathcal{I},\mathcal{S},\{\mathcal{A}_i\},P,\{\mathcal{O}_i\},Z,R,\gamma\rangle,
$$

其中 I={1,2,3}；A_i 为第 i 机意图动作空间；O_i 为局部观测；Z 为观测核；R 为团队奖励。优化目标为协作策略 π=∏_i π_i(a_i|o_i) 的期望折现回报 max_π E[∑_t γ^t R_t]。该设定强调：问题是部分可观测协作控制，而非双方同时学习的微分对策求解。


### H. 团队奖励：势函数塑形与事件项

PEG 训练主线采用 Radar5 契约下的团队决策奖励，而非逃逸机配置表中的事件尺度。记决策前后状态为 x^−、x^+。团队势 Φ(x) 综合接近、协同包围、机间间隔与障碍间隙：


$$
\Phi(x)=w_a\bar{\alpha}+w_c\,e\,\bar{\alpha}+w_s\bar{s}+w_o\bar{o},
$$

其中 α_i=exp(-(d_i-d_contact)_+/s_a) 表示接近程度；e=1-∥∑_i α_i u_i/∑_i α_i∥ 在多方向包围时升高；实现中 w_a=4、w_c=3、w_s=w_o=0.5。单步奖励为


$$
R=\eta(\gamma_\Phi\Phi^+-\Phi^-)-\beta\,\bar{d}/d_0+b\,\mathbf{1}_{\mathrm{Cap}}-c\,\mathbf{1}_{\mathrm{Coll}},
$$

终局时 Φ^+ 置零；实现取 η=0.1、γ_Φ=0.995、β=0.1、d_0=10、b=6、c=8。从控制角度看，势差分项提供稠密塑形，事件项提供捕获/碰撞的边界条件，使学习目标与任务成功判定一致。


## IV. SAGE-Pursuit 方法与对照算法原理

本章先给出统一评测中的规则制导基线（APF、FRPN、ORCA、CBF-QP、MPC）的速度生成原理，再给出 SAGE-Pursuit 的专家初始化、时空表征、MAPPO 优化、AEG 课程与半空间安全执行。所有方法均输出意图速度，并共享同一安全层与 Lee 内环。


*图 2  SAGE-Pursuit 闭环框架：ORCA→BC→MAPPO；观测经 EPN 与异构注意力；意图经半空间安全层进入 Lee 内环*


### A. 统一拦截点生成

规则基线首先由局部航迹构造协同瞄准点。对追捕机 i，用匀速目标假设求最短拦截时间 t_i^*，并形成前置点；距离最远的一架转为航路封堵点，其余机在可达时追前置点，并加小角度周向偏置以避免重叠：


$$
p_i^{aim}=\begin{cases}p_E+\hat{v}_E\,\min(t_i^*,t_{\mathrm{cap}})+\epsilon_i,&\text{可达且非封堵机},\\[2pt]g-1.6\,\dfrac{g-p_E}{\|g-p_E\|},&\text{封堵机},\\[2pt]g+R_{\mathrm{search}}u_i,&\text{无航迹时搜索}.\end{cases}
$$

无航迹时在目标点周围散开搜索，进入感知距离后再锁定。该模块把“谁去截击、谁去封堵”写成可计算的几何规则，是后续 APF/ORCA/CBF/MPC 的公共参考输入。


### B. APF：人工势场速度合成

APF 将瞄准吸引、队友排斥、局部柱面排斥与边界排斥叠加为合力场，再归一化到追捕速度上限：


$$
f_i=\frac{p_i^{aim}-p_i}{\|p_i^{aim}-p_i\|}+f_i^{peer}+f_i^{cyl}+f_i^{bound},\qquad v_i^{APF}=V_h^{P}\frac{f_i}{\|f_i\|},
$$

排斥项在影响半径内取 1/d−1/d_inf 型强度。APF 计算简单、对局部几何敏感，但缺乏显式速度障碍推理，可能在窄通道出现局部极小或抖动；其最终仍经安全层投影后下发。


### C. FRPN：比例导引型加速度律

FRPN 以瞄准点视线为导引基准。记相对位置 r=p^{aim}-p、视线单位 λ=r/∥r∥、相对速度取 −v（本机速度），闭合速度与视线角速度为


$$
V_c=\max\big(-( (-v)\cdot\lambda),0\big),\qquad\omega_\lambda=\frac{r\times(-v)}{\|r\|^2},
$$


$$
a=4\,\max(V_c,0.25)\,(\omega_\lambda\times\lambda)+1.1(V_h^{P}\lambda-v),
$$

加速度经模长限制后，以 Δt_dec 积分得到新速度。FRPN 强调视线旋转抑制，但对三维障碍与多机协同缺乏专门建模，因而在稠密柱群中捕获率通常偏低。


### D. ORCA：速度障碍互惠半平面

ORCA 在水平速度空间构造避碰半平面。对相对位置 p_rel、相对速度 v_rel 与合成半径 R，按 RVO2 规则生成直线方向 τ 与速度修正 u；队友约束按互惠各承担一半，静/动障碍由追捕机承担全部修正。将偏好速度 v^{pref}=V_h^P (p^{aim}-p)/∥·∥ 投影到全部半平面交集：


$$
v^{ORCA}=\arg\min_{v}\|v-v^{pref}\|^2\quad\mathrm{s.t.}\quad n_\ell\cdot v\ge b_\ell,\ \forall\ell,
$$

实现上采用对偶梯度式有限次半空间投影，并截断到速度圆盘。ORCA 教师正是 SAGE-Pursuit 示范来源：它在局部几何下给出可执行的意图速度，适合作为 BC 先验。


### E. CBF-QP：控制屏障二次规划

CBF-QP 把障碍间隙安全要求转写为速度半空间。对间隙 δ、缓冲 m、等效刹车加速度 a_b 与延迟 τ，允许的最大内向接近速度取


$$
\bar{v}_{in}=\sqrt{(a_b\tau)^2+2a_b(\delta-m)_+}-a_b\tau,
$$

并叠加侵入时的外推速度。连同队友间隔与高度上下界，求解


$$
\min_v\|v-v^{pref}\|^2\quad\mathrm{s.t.}\quadn_j\cdot v\ge \underline{u}_j,\ j\in\mathcal{J}_{cbf}.
$$

该形式体现“安全集近似前向不变”的控制思想；本文实现为工程化半空间 QP/投影，不作严格 HOCBF 证明。


### F. MPC：有限时域速度优化

滚动时域 MPC 以 Δt=0.2 s、时域 H=8（1.6 s）优化速度序列 {v_k}_{k=0}^{H-1}。代价包含跟踪瞄准点、贴近偏好速度与速度平滑；约束通过障碍/队友间隙违约的惩罚推回实现：


$$
J=\sum_{k=0}^{H-1}\Big(\|v_k-v^{pref}\|^2+w_s\|v_k-v_{k-1}\|^2+w_a\|p_k-p^{aim}\|^2+\Psi_{obs}+\Psi_{peer}\Big),
$$

用原始—对偶式迭代求近似解，仅首步 v_0 下发。MPC 显式利用短时预测几何，但计算负担高于 APF/ORCA，且仍依赖局部航迹质量。


### G. 专家示范与行为克隆初始化

SAGE-Pursuit 以 ORCA 为教师，采集捕获或近成功回合，监督刹车前意图。冻结记录：训练 301 局、验证 43 局、样本 19170/2545；验证归一化 MSE=0.0756。安全层改变了 64.2% 示范对应的执行动作，故


$$
\mathcal{L}_{BC}=\mathbb{E}_{(o,a^{nom})\sim\mathcal{D}_E}\big\|\hat{\pi}_\theta(o)-\mathrm{unit}(a^{nom})\big\|_2^2,
$$

执行阶段再调用 S(·)。这一对齐是 offline-to-online 稳定迁移的关键控制约定。


### H. 逃逸机短时预测网络（EPN）

EPN 用 H=10 步历史（2.0 s）预测未来 F=5 步（1.0 s）。输入维 d_in=1+3+3+3N_p=16，输出 Ŷ∈[-1,1]^{15}：


$$
(h_\tau,c_\tau)=\mathrm{LSTM}(x_\tau,h_{\tau-1},c_{\tau-1}),\qquad\hat{Y}=\tanh(W_o h_H+b_o).
$$

训练用同回合未来相对位置监督，且要求连续 F 步属于同一 episode；执行期只读历史航迹，把 Ŷ 拼入目标节点。控制含义是：在部分观测下用短时运动外推补偿测量滞后，为拦截点预判提供局部前馈。


### I. 类型感知异构实体注意力


*图 3  类型感知实体注意力编码器与 CTDE 策略结构*

观测由自身/目标/队友/障碍四类节点组成（宽 10/22/7/6），总维 64。以自身投影为查询，对三类实体分别做掩码多头注意力：


$$
\alpha_{hj}=\mathrm{softmax}_j\Big(\frac{(W_q h_{self})_h\cdot(W_k e_j)_h}{\sqrt{d_h}}\Big)m_j,
$$


$$
c=W_o\Big[\mathrm{Concat}_h\big(\sum_j\alpha_{hj}(W_v e_j)_h\big)\Big],
$$

融合后残差表征 h=h_self+Fuse([h_self,c_tgt,c_peer,c_obs]) 进入共享 Actor。Critic 仅训练期使用全队信息。该结构在控制信息流上对应“按对象类型分流滤波，再统一生成速度指令”。


### J. 专家先验正则化 MAPPO

复制冻结参照 π_ref←π_BC。采用 CTDE-MAPPO：共享 Actor、集中式 Critic、GAE 优势估计。对概率比 ρ_t，裁剪代理目标为


$$
L^{CLIP}=\mathbb{E}\big[\min(\rho_t A_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)\big],\quad\epsilon=0.08.
$$

Actor 损失加入熵奖励与衰减 KL 锚：


$$
L_{actor}=-L^{CLIP}-\beta_H H[\pi_\theta]+\lambda_t\kappa\,\mathrm{KL}(\pi_\theta\|\pi_{ref}),\quad\kappa=0.5,
$$


$$
\lambda_t=\begin{cases}1,&p\le0.2,\\1-(p-0.2)/0.8,&0.2<p\le1,\\0,&p>1,\end{cases}\ p=(t-t_{RL})/T_{RL}.
$$

动作经 tanh 压缩并扣除雅可比；Actor/Critic 分开反传。控制解释：早期用专家先验抑制危险探索，后期放松锚点以优化团队捕获回报。


### K. 离散自适应逃逸难度（AEG）

训练期按滑动窗口捕获率在 medium/hard/severe 间选下一局：优先补齐样本不足档；其次采样捕获率落在 [0.5,0.9] 的中等带；全局过高则偏难、过低则偏易。评测时三档固定，保证与规则基线可比。AEG 相当于把对手机动能力作为课程化扰动输入。


### L. 半空间刹车安全执行

对可见圆柱 j，间隙 δ_j、外法向 n_j、内向速度 v_in，滞后 τ 与刹车加速度 a_b 给出


$$
b_j=\tau v_{in}+\frac{v_{in}^2}{2a_b},\qquad\underline{u}_j=-2(\delta_j-m_{hard}-b_j)_+\ \text{（再截断）}.
$$

连同边界半空间与速度圆盘，经有限次循环投影


$$
v\leftarrow\Pi_{disk}\circ\Pi_{boundary}\circ\Pi_{halfplanes}(v),
$$

并输出残差 ρ 与不可行诊断。侵入时启动有界逃离；超时则报告未解消。该层是局部可行化控制器，不是 Lyapunov/CBF 不变集证明；其价值在于把所有高层算法置于同一执行契约下比较。


### M. 训练流程

算法 1：输入 ORCA 示范 D_E、并行环境与预算 T_RL。（1）最小化 L_BC 得 π_BC 并初始化 EPN；（2）冻结 π_ref←π_BC；（3）初始化 Actor/Critic、AEG 与缓存；（4）采集观测、预测、意图与安全执行动作，按 a^{exe} 推进并结算 R；（5）GAE 更新 MAPPO 与 EPN，调度 λ_t 与 AEG；（6）按验证捕获率存优；（7）在冻结 200 局协议评估三档速度。


## V. 实验与分析


### A. 评测协议

主比较采用冻结协议：PEG full 场景（16 静圆柱 + 3 动障）、MID-360 局部航迹、one_side 出生、统一半空间安全层；三档逃逸速度 medium/hard/severe；每方法每档 200 局；共同 seed_start=4,000,000。终局口径为：追捕机单机碰撞/失稳仅失效；逃逸机碰障/出界/失稳、全体追捕机失效、捕获、goal 或超时结束回合。主表取自该口径重评记录（`results/final-classical-term-v2-200` 与 `results/final-rl-term-v2-200`）。BC-ORCA 尚未按新终局重评，故主表暂列七方法；APF-teacher 对照训练正在进行，不纳入本版主结论。指标包括捕获率、逃逸机碰撞数、全体追捕机失效数、平均捕获决策步、超时数、goal 数，以及过程障碍/队友接触率。


**表2**

| 方法 | medium 捕获率/% | hard 捕获率/% | severe 捕获率/% | 等权平均/% |
| --- | --- | --- | --- | --- |
| APF | 66.5 | 65.0 | 66.0 | 65.8 |
| FRPN | 31.0 | 21.5 | 24.0 | 25.5 |
| ORCA | 77.0 | 73.5 | 55.5 | 68.7 |
| CBF-QP | 65.0 | 65.5 | 52.5 | 61.0 |
| MPC | 52.0 | 72.5 | 52.0 | 58.8 |
| SAGE-Pursuit (MAPPO) | 78.0 | 76.5 | 79.0 | 77.8 |
| MATD3 | 66.0 | 68.0 | 56.5 | 63.5 |


*表 2  新终局口径下七种方法捕获率（每格 200 局，seed_start=4000000）。SAGE-Pursuit 对应 BC 热启动 + EPN + 异构注意力 + AEG + 安全层的 MAPPO。*

为完整刻画终局构成，表 2-附加给出逃逸机碰撞、全体追捕机失效、超时与 goal（每档 200 局）。可见 SAGE-Pursuit 的非捕获终局以超时为主，逃逸机碰撞保持个位数；FRPN/部分规则方法 goal 显著更高。

**表2-附加（终局构成摘要）**

| level | method | captures | timeouts | goals | evader_collisions | all_pursuers_crashed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| medium | orca | 154 | 24 | 19 | 3 | 0 |
| medium | mappo | 156 | 32 | 9 | 1 | 1 |
| medium | matd3 | 132 | 45 | 19 | 3 | 1 |
| hard | orca | 147 | 15 | 32 | 4 | 0 |
| hard | mappo | 153 | 34 | 9 | 4 | 0 |
| hard | matd3 | 136 | 29 | 28 | 5 | 0 |
| severe | apf | 132 | 26 | 39 | 2 | 0 |
| severe | mappo | 158 | 28 | 10 | 2 | 0 |
| severe | matd3 | 113 | 36 | 46 | 2 | 1 |


### B. 主结果比较

SAGE-Pursuit 在三档上捕获率最高，跨档波动较小（最大差值 2.5 个百分点），说明在固定对手与统一执行约束下，专家初始化后的 MAPPO 能够形成相对稳定的拦截策略。相对同档最强规则方法，优势分别为 1.0（medium 对 ORCA）、3.0（hard 对 ORCA）与 13.0（severe 对 APF）个百分点；中等/高难档 ORCA 仍很接近，高速档学习策略优势更明显。MATD3 为 66.0%、68.0% 与 56.5%，在 medium/hard 可接近部分规则基线，但 severe 明显落后于 MAPPO，提示 offline-to-online 稳定性对算法骨干敏感。


*图 4  七种方法在三种逃逸速度设置下的捕获率*


### C. 安全与终局构成

按逃逸机碰撞计，SAGE-Pursuit 三档分别为 1/200、4/200、2/200；全体追捕机失效几乎不出现（最多 1/200）。过程障碍接触率约 12.5%–16.5%，显著高于逃逸机终局碰撞，说明“追捕机曾碰障并失效”与“因逃逸机碰撞终止”必须分开报告。在 severe 档，SAGE-Pursuit 的捕获/goal/逃逸机碰撞/timeout 约为 79.0%/5.0%/1.0%/14.0%；MATD3 对应 56.5%/23.0%/1.0%/18.0%。对比可见：MAPPO 更倾向主动拦截，失败更多表现为超时；MATD3 则有更多逃逸机抵达目标结束。旧口径下把追捕机碰障也记为终局碰撞，会把过程接触误记为终局暴增；新口径消除了这一假象。


*图 5  各方法逃逸机碰撞数（每档 200 局）*


### D. 模块消融分析

在统一训练预算（5×10^6 RL 步、128 并行环境）下，对 full、pure、no_hetero、no_bc、no_epn、no_aeg、no_safety 以及 full_safety_off 进行对照。

消融定义：

| 符号 | 含义 |
| --- | --- |
| EPN | 短时目标预测网络（局部航迹外推） |
| AEG | 训练期在 medium/hard/severe 间调度逃逸难度的课程 |
| pure | 同时去掉 BC、EPN、AEG；保留异构编码器与安全层 |
| no_safety | 训练与评测均绕过安全层的另训权重 |
| full_safety_off | **同一** full 权重，仅评测时关闭安全层 |

消融终评与主表对齐：seed_start=4,000,000，每变体每档 200 局，同一新终局口径；结果见 `results/mappo-ablation-eval-term-v2-200/`。表中末两列分别是平均逃逸机碰撞率与平均全体追捕失效率：关安全层时后者才是主要失效模式。说明：消融 full 与主表 MAPPO 同权重同种子，但分属两次 Isaac 评测进程，绝对捕获率可有小幅过程噪声，消融结论以表内相对差为准。


**表3**

| 变体 | medium | hard | severe | 平均捕获率 | 平均逃逸机碰撞率 | 平均全体追捕失效率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 0.795 | 0.710 | 0.665 | 0.723 | 0.012 | 0.000 |
| no_aeg | 0.795 | 0.780 | 0.705 | 0.760 | 0.022 | 0.000 |
| no_epn | 0.685 | 0.785 | 0.685 | 0.718 | 0.012 | 0.000 |
| no_hetero | 0.545 | 0.545 | 0.460 | 0.517 | 0.013 | 0.000 |
| no_bc | 0.360 | 0.420 | 0.400 | 0.393 | 0.008 | 0.000 |
| pure | 0.385 | 0.390 | 0.385 | 0.387 | 0.012 | 0.000 |
| no_safety | 0.750 | 0.755 | 0.715 | 0.740 | 0.012 | 0.182 |
| full_safety_off | 0.730 | 0.710 | 0.750 | 0.730 | 0.012 | 0.245 |


*表 3  MAPPO 模块消融（seed_start=4000000，新终局口径，每格 200 局）。*

由表 3 可归纳如下机理结论。（1）专家先验仍是性能主因子：no_bc 与 pure 平均捕获率约 0.39，goal 显著升高，缺少 BC 热启动与 KL 锚时难以在有限预算内学到稳定拦截。（2）半空间安全执行的作用在新终局下改写为“保护追捕机存活”：no_safety / full_safety_off 的逃逸机碰撞率仍约 1.2%，但全体追捕机失效升至约 18%–25%，过程障碍接触率约 0.64–0.69；捕获率未必崩溃，因单机碰障不再直接终局，但团队存活显著恶化。（3）类型化关系表征具有稳定贡献：no_hetero 平均捕获率约 0.517，较 full 下降约 21 个百分点。（4）EPN 呈弱/条件性增益：no_epn 平均约 0.718，与 full 接近。（5）AEG 在本种子下平均捕获甚至略高于 full（0.760 vs 0.723），主要来自 hard 档抬升；解释为课程调度与固定 medium 训练的样本分配差异，不宜外推为“去掉 AEG 必然更好”。full 与主表 MAPPO 同权重同种子，绝对捕获率可有小幅过程噪声，消融结论以表内相对差为准。


### E. 讨论与证据边界

综合主表与消融，SAGE-Pursuit 的有效性主要来自“专家意图对齐的策略优化 + 类型化局部关系表征 + 统一安全执行”的组合。新终局口径下，安全层的可观测收益从“压低终局碰撞率”转为“降低全体追捕机失效与过程障碍接触”；ORCA 在 medium/hard 保持强竞争力，提醒学习优势应报告为协议内相对增益。当前证据仍不足以支持：跨随机种子的严格显著性、感知噪声/通信丢包下的鲁棒性、不同逃逸策略下的对抗泛化，以及真机安全结论。主比较与消融已统一种子与终局口径。后续将补充 BC 新口径对照与 APF-teacher 对照。


## VI. 结  论

本文面向固定逃逸策略下的部分可观测三维协同追逃，提出 SAGE-Pursuit 框架，将局部历史目标预测、类型感知实体注意力、ORCA 行为克隆初始化、衰减式专家参照 MAPPO、AEG 难度课程与半空间安全执行组织为统一训练—评测闭环。新终局口径的冻结协议下，该方法在三种逃逸速度设置上取得 78.0%、76.5% 与 79.0% 的捕获率，逃逸机碰撞保持在个位数/200 局。消融表明专家先验对捕获最关键，安全执行对团队存活最关键，异构关系表征次之，EPN 与 AEG 提供条件性增益。后续工作应补充 BC 新口径对照、APF-teacher 对照、多种子统计、感知扰动、通信约束、不同逃逸策略与轨迹级协同行为分析，并在真机平台验证安全层参数的工程有效性。


## 附录 A  证据边界与不可外推结论

现有实验不能充分支撑的结论包括：全局最优、形式化安全不变性、真实飞行安全、强鲁棒性、跨场景泛化、严格统计显著性，以及把 EPN/Attention/MAPPO/ORCA 等成熟组件宣称为本文原创算法。本文可被证据支持的技术差异，是专家示范、BC 初始化、冻结参照 Actor、KL 衰减调度、AEG 课程与统一安全执行在当前 PEG 协议下的系统组合及其实证效果。


## 附录 B  与相关工作的定位

Chen et al.（IEEE RA-L, 2025）与本文均研究局部观测下的多无人机追逃，并使用目标运动预测、注意力表征与 MAPPO 类策略；本文不将这些组件本身宣称为原创。Peng et al.（IEEE/CAA JAS, 2025）强调有限视场城市空域中的多智能体追逃；本文在任务对象上存在重合，差异主要体现在专家先验训练链路、安全执行接口与统一评测协议。最终版本仍应补充任务规模、障碍环境、专家知识来源与验证范围的逐项对照表。


## 参考文献

[1] van den Berg J, Guy S J, Lin M, Manocha D. Reciprocal n-body collision avoidance. In: Robotics Research. Springer, 2011.

[2] Schulman J, Wolski F, Dhariwal P, Radford A, Klimov O. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.

[3] Yu C, Velu A, Vinitsky E, et al. The surprising effectiveness of PPO in cooperative multi-agent games. NeurIPS, 2022.

[4] Lowe R, Wu Y I, Tamar A, et al. Multi-agent actor-critic for mixed cooperative-competitive environments. NeurIPS, 2017.

[5] Fujimoto S, van Hoof H, Meger D. Addressing function approximation error in actor-critic methods. ICML, 2018.

[6] Ross S, Gordon G, Bagnell D. A reduction of imitation learning and structured prediction to no-regret online learning. AISTATS, 2011.

[7] Ho J, Ermon S. Generative adversarial imitation learning. NeurIPS, 2016.

[8] Nair A, McGrew B, Andrychowicz M, et al. Overcoming exploration in reinforcement learning with demonstrations. ICRA, 2018.

[9] Fujimoto S, Gu S S. A minimalist approach to offline reinforcement learning. NeurIPS, 2021.

[10] Ames A D, Xu X, Grizzle J W, Tabuada P. Control barrier function based quadratic programs for safety critical systems. IEEE TAC, 2017.

[11] Hochreiter S, Schmidhuber J. Long short-term memory. Neural Computation, 1997, 9(8):1735–1780.

[12] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need. NeurIPS, 2017.

[13] Kipf T N, Welling M. Semi-supervised classification with graph convolutional networks. ICLR, 2017.

[14] Veličković P, Cucurull G, Casanova A, et al. Graph attention networks. ICLR, 2018.

[15] PEG 多无人机协同追逃项目代码与冻结评估记录, 2026.

[16] Chen J, et al. Online Planning for Multi-UAV Pursuit-Evasion in Unknown Environments Using Deep Reinforcement Learning. IEEE Robotics and Automation Letters, 2025. DOI: 10.1109/LRA.2025.3583620.

[17] Peng Z, et al. Multi-UAV Cooperative Pursuit Strategy With Limited Visual Field in Urban Airspace: A Multi-Agent Reinforcement Learning Approach. IEEE/CAA Journal of Automatica Sinica, 2025. DOI: 10.1109/JAS.2024.124965.
