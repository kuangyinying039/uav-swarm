#!/usr/bin/env python3
"""Generate revised SAGE-Pursuit academic paper (Markdown + DOCX)."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT_DIR = Path(__file__).resolve().parent
MD_PATH = OUT_DIR / "SAGE_Pursuit_paper_revised.md"
DOCX_PATH = OUT_DIR / "SAGE_Pursuit_paper_revised.docx"

from paper_sections_iii_iv import section_iii_iv


def blocks() -> list[tuple[str, str]]:
    """Return (style, text) blocks. style in {title,h1,h2,h3,body,abstract,caption,formula,table}."""
    return [
        ("title", "SAGE-Pursuit：部分可观测三维环境下融合专家先验与时空关系表征的多无人机协同追逃策略学习"),
        ("subtitle", "SAGE-Pursuit: Expert-Prior-Guided Multi-UAV Cooperative Pursuit-Evasion with Spatiotemporal Relational Representation"),
        ("body", "作者与单位待补充"),
        ("h1", "摘  要"),
        ("abstract",
         "面向局部观测、动态障碍与持续机动目标共同作用下的三维多无人机协同追逃问题，本文从控制科学与工程视角给出场景几何、逃逸规则、扫掠式事件判定与“意图—安全—内环—植物”分层控制契约，并将三追一任务建模为固定逃逸策略下的部分可观测协作马尔可夫决策过程（Dec-POMDP）。"
         "追捕策略不访问仿真目标真值，仅依赖本机 MID-360 几何航迹代理、共享队友状态与局部障碍节点。"
         "在统一执行接口下系统给出 APF、FRPN、ORCA、CBF-QP 与 MPC 等规则制导的速度生成原理，并提出 SAGE-Pursuit 框架："
         "（1）EPN 对局部历史航迹做短时预测；（2）类型感知异构实体注意力编码本机/目标/队友/障碍；"
         "（3）ORCA 意图行为克隆初始化，并以衰减 KL 锚定 MAPPO；（4）AEG 在三档逃逸速度间组织课程；"
         "（5）半空间刹车安全层将意图可行化后交 Lee 内环跟踪。"
         "冻结评测中 SAGE-Pursuit 三档捕获率为 79.5%、83.0%、80.5%（平均 81.0%），终局碰撞率 0.5%、1.0%、1.5%。"
         "消融表明专家先验与安全执行贡献最显著。结论限定于当前仿真协议，不作形式化安全与真机外推。"),
        ("body", "关键词：多无人机系统；协同追逃；分层控制；部分可观测；速度障碍；控制屏障；模型预测控制；MAPPO；半空间安全执行"),
        ("h1", "I. 引  言"),
        ("body",
         "多无人机协同追逃同时耦合局部感知、团队空间分工与受约束运动控制。追捕机需要在目标状态不完整、队友信息具有有限时空覆盖、静态与动态障碍并存的条件下，决定接近方向、相对高度与协同拦截位置。"
         "三维自由飞行引入高度机动自由度，使当前局部观测与未来拦截构型之间的映射更为非线性；而策略动作经内环控制器与环境接触动力学后，才会表现为可观测的捕获、逃逸或碰撞事件。"),
        ("body",
         "几何制导与模型预测方法能够显式利用视线、速度障碍或有限时域约束，但其长期协同策略通常依赖人工规则或短视优化，难以在局部观测与动态障碍下自主形成稳定分工。"
         "多智能体强化学习（MARL）可直接优化团队回报，却面临部分观测下的状态别名、联合动作空间指数增长以及早期探索困难。"
         "专家示范可降低初始化难度，但行为克隆对专家状态—动作分布敏感，且当执行端存在安全过滤器时，若标签与策略目标未对齐，学习者可能退化为模仿过滤器本身而非策略意图。"),
        ("body",
         "基于上述矛盾，本文不将通用算法组件宣称为全新算法，而关注如何将专家初始化、局部历史预测、类型化关系表征、难度课程与统一安全执行组织为可复现的三维协同追逃学习框架。"
         "该框架记为 SAGE-Pursuit（Spatiotemporal Attention with Guided Expert priors for Pursuit）。其可验证贡献限定为："),
        ("body",
         "第一，建立与代码一致的场景—逃逸—终局—分层控制数学模型，明确 goal_avoid 逃逸律、三维扫掠捕获与目标球逃逸成功判定，以及意图/安全/Lee/仿真植物的接口契约。"
         "第二，在同一契约下给出 APF、FRPN、ORCA、CBF-QP、MPC 的实现原理，并构造 EPN 与类型感知实体注意力的联合策略表示。"
         "第三，以 ORCA—BC 初始化与衰减 KL 锚定的 MAPPO，结合 AEG 与统一半空间安全执行，完成八方法对照与模块消融，报告捕获、goal、碰撞与超时构成。"),
        ("h1", "II. 相关工作"),
        ("h2", "A. 多无人机协同追逃"),
        ("body",
         "经典追逃方法由比例导引、人工势场与速度障碍发展至控制屏障函数二次规划与模型预测控制。"
         "比例导引依据视线角速度形成追踪指令；人工势场将吸引与排斥统一为局部势；ORCA 在速度空间构造互惠避碰半平面；CBF-QP 将安全集前向不变性转写为线性约束；MPC 在有限时域内显式处理动力学与输入限制。"
         "上述方法在二维或规则障碍场景中较为成熟，但三维自由飞行、动态障碍、局部观测与长期团队决策往往未被同时纳入统一评估协议。"
         "本文将 APF、FRPN、ORCA、CBF-QP 与 MPC 作为规则基线，用于刻画其在当前仿真契约下的表现，而非将其概括为“弱基线”。"),
        ("h2", "B. 部分可观测下的多智能体强化学习"),
        ("body",
         "集中训练—分散执行（CTDE）通过集中式评论家缓解多智能体训练的非平稳性，执行阶段仍由各智能体依据局部观测生成动作。"
         "循环网络可利用历史观测缓解状态别名；图网络与注意力机制可表达实体相对关系。"
         "然而，追捕目标、队友与障碍在语义、特征维度与时间属性上并不相同：目标需要短时运动外推，队友强调相对几何与存活状态，障碍强调间隙与动静类型。"
         "将它们压平为同构节点会削弱上述差异。SAGE-Pursuit 采用类型感知实体注意力分支，但不将其表述为具有显式关系边与消息传递的异构图注意力网络（HGAT）。"),
        ("h2", "C. 专家引导的强化学习"),
        ("body",
         "行为克隆以专家动作监督策略；DAgger 在学习者访问状态上继续请求专家标签；示范增强策略梯度将示范样本并入优化；TD3-BC 在价值更新中加入行为回归；策略正则化则限制当前策略偏离参考策略。"
         "SAGE-Pursuit 属于 BC 初始化与策略正则化的结合：参考策略为 ORCA 示范训练得到的冻结 BC Actor；参照权重在强化学习阶段前 20% 保持初值，随后线性衰减至零；策略输出与安全执行动作分开保存，以避免把安全层学成策略本体。"),
        ("body",
         "与 Chen 等人在未知环境中的多无人机在线规划工作相比，本文的 EPN 与局部实体注意力属于相近的问题表征路线，不能单独作为原创模块。"
         "可验证差异集中在 ORCA 示范驱动的 BC 初始化、冻结 BC Actor 的参照约束及其衰减调度，以及与统一安全执行接口的对齐。"
         "与 Peng 等人在有限视场城市空域中的多智能体追逃研究相比，本文进一步把专家先验训练链路、AEG 难度课程与半空间刹车执行纳入同一评测协议。"
         "模块独立贡献由消融实验给出相对证据，而不预先断言全局最优性。"),
        ("h2", "D. 安全约束下的机器人学习"),
        ("body",
         "安全约束学习通常通过 CBF、二次规划、动作过滤或可行域投影，把策略输出映射到满足局部约束的控制输入。"
         "安全过滤器会改变策略实际作用于环境的动作分布，因此若不统一执行接口，方法间比较将被执行层差异污染。"
         "SAGE-Pursuit 将该接口固定用于全部比较方法，并分别统计终局碰撞与过程障碍接触，以避免把统一执行约束的效果归因于某一学习算法。"
         "需要强调：本文采用的有限次循环投影是工程化局部安全机制，不等价于精确欧氏投影，亦不构成形式化不变集证明。"),
        *section_iii_iv(),
        ("h1", "V. 实验与分析"),
        ("h2", "A. 评测协议"),
        ("body",
         "主比较采用冻结协议：PEG full 场景（16 静圆柱 + 3 动障）、MID-360 局部航迹、one_side 出生、统一半空间安全层；"
         "三档逃逸速度 medium/hard/severe；每方法每档 200 局；共同 seed_start=4,000,000。"
         "主表结果取自该协议下已冻结的终评记录（与仓库文档一致）。"
         "指标包括捕获率、终局碰撞率、平均捕获决策步、超时数、goal 数，以及过程障碍/队友接触率。"),
        ("table",
         "表2|方法|medium 捕获率/%|hard 捕获率/%|severe 捕获率/%|等权平均/%\n"
         "APF|66.5|78.0|78.5|74.3\n"
         "FRPN|28.0|25.0|28.0|27.0\n"
         "ORCA|67.5|65.5|60.5|64.5\n"
         "CBF-QP|65.5|55.5|66.5|62.5\n"
         "MPC|64.0|74.5|61.5|66.7\n"
         "BC-ORCA|58.5|67.0|42.5|56.0\n"
         "SAGE-Pursuit (MAPPO)|79.5|83.0|80.5|81.0\n"
         "MATD3|56.5|68.0|42.0|55.5"),
        ("caption", "表 2  冻结协议下八种方法捕获率（每格 200 局）。SAGE-Pursuit 对应 BC 热启动 + EPN + 异构注意力 + AEG + 安全层的 MAPPO。"),
        ("h2", "B. 主结果比较"),
        ("body",
         "SAGE-Pursuit 在三档上捕获率最高，且跨档波动较小（最大差值 3.5 个百分点），说明在固定对手与统一执行约束下，专家初始化后的 MAPPO 能够形成相对稳定的拦截策略。"
         "相对同档最强规则方法，优势分别为 12.0（对 ORCA）、5.0（对 APF）与 2.0（对 APF）个百分点；高速档优势收窄，表明规则制导在高机动下仍具竞争力。"
         "相对 BC-ORCA，MAPPO 分别提升 21.0、16.0 与 38.0 个百分点，说明在线回报优化有效缓解了纯模仿在 severe 档的分布偏移失败。"
         "MATD3 为 56.5%、68.0% 与 42.0%，未能相对 BC 形成一致增益，提示 offline-to-online 稳定性对算法骨干敏感。"),
        ("caption", "图 4  八种方法在三种逃逸速度设置下的捕获率"),
        ("h2", "C. 安全与终局构成"),
        ("body",
         "SAGE-Pursuit 终局碰撞率分别为 0.5%、1.0% 与 1.5%。由于全部方法共用安全接口，该指标主要反映统一执行约束下的终局结果，不能单独归因于学习算法。"
         "过程障碍接触率（约 12.5%–14.5%）显著高于终局碰撞率，说明“曾接近障碍”与“因碰撞终止”必须分开报告。"
         "在 severe 档，SAGE-Pursuit 的捕获/goal/碰撞/timeout 约为 80.5%/8.0%/1.5%/9.5%；"
         "BC-ORCA 对应 42.5%/53.0%/1.5%/2.5%，MATD3 对应 42.0%/54.0%/1.5%/2.0%。"
         "对比可见：MAPPO 更倾向主动拦截，失败更多表现为超时；BC 与 MATD3 则大量以逃逸机抵达目标结束，暴露出高速档下模仿策略的拦截时机不足。"),
        ("caption", "图 5  八种方法的终局碰撞率"),
        ("h2", "D. 模块消融分析"),
        ("body",
         "在统一训练预算（5×10^6 RL 步、128 并行环境）下，对 full、pure（去 BC/EPN/AEG）、no_hetero、no_bc、no_epn、no_aeg、no_safety"
         "以及 full_safety_off（同一 full 权重仅评测时关闭安全层）进行对照。"
         "消融终评使用 seed_start=4,100,000，每变体每档 200 局。因随机种子与主表不同，消融表用于相对贡献分析，不与表 2 绝对捕获率逐格等同。"),
        ("table",
         "表3|变体|medium|hard|severe|平均捕获率|平均终局碰撞率\n"
         "full|0.630|0.695|0.580|0.635|0.188\n"
         "no_aeg|0.715|0.615|0.555|0.628|0.208\n"
         "no_epn|0.555|0.655|0.575|0.595|0.203\n"
         "no_hetero|0.435|0.470|0.460|0.455|0.265\n"
         "no_bc|0.325|0.350|0.350|0.342|0.177\n"
         "pure|0.345|0.360|0.315|0.340|0.167\n"
         "no_safety|0.275|0.305|0.305|0.295|0.693\n"
         "full_safety_off|0.200|0.225|0.235|0.220|0.732"),
        ("caption", "表 3  MAPPO 模块消融（捕获率/碰撞率；seed_start=4100000，每格 200 局）"),
        ("body",
         "由表 3 可归纳如下机理结论。"
         "（1）专家先验是性能主因子：no_bc 与 pure 的平均捕获率降至约 0.34，且 goal 显著升高，表明缺少 BC 热启动与 KL 锚时，策略难以在有限预算内学到稳定拦截。"
         "（2）半空间安全执行是可行性主因子：no_safety 与 full_safety_off 的终局碰撞率升至约 0.69–0.73，捕获率同步崩溃，说明在稠密柱群场景中，学习策略依赖执行层约束才能把意图转化为可完成回合。"
         "（3）类型化关系表征具有稳定贡献：no_hetero 平均捕获率约 0.455，较 full 下降约 18 个百分点，并伴随更高障碍接触，说明扁平 MLP 难以同等利用目标/队友/障碍的语义差异。"
         "（4）EPN 呈中等、条件性增益：no_epn 平均捕获率约 0.595，相对 full 下降约 4 个百分点，在 medium 档落差更大，符合“短时外推改善局部拦截时机、但非唯一充分条件”的预期。"
         "（5）AEG 的作用是跨难度均衡而非单点拔高：no_aeg 在 medium 上甚至高于 full（0.715 vs 0.630），但 hard/severe 下滑，导致平均略低；这与“固定 medium 训练更拟合中等速度、削弱高速迁移”的课程学习解释一致。"),
        ("h2", "E. 讨论与证据边界"),
        ("body",
         "综合主表与消融，SAGE-Pursuit 的有效性主要来自“专家意图对齐的策略优化 + 类型化局部关系表征 + 统一安全执行”的组合，而非单一网络模块。"
         "APF 在高速档保持强竞争力，提醒学习方法的优势应报告为协议内相对增益，而不是对经典制导的绝对否定。"
         "当前证据仍不足以支持：跨随机种子的严格显著性、感知噪声/通信丢包下的鲁棒性、不同逃逸策略下的对抗泛化，以及真机安全结论。"
         "此外，主比较表与消融表因种子与实验批次不同，绝对数值不可混用；论文结论以前者刻画方法排序，以后者刻画模块相对贡献。"),
        ("h1", "VI. 结  论"),
        ("body",
         "本文面向固定逃逸策略下的部分可观测三维协同追逃，提出 SAGE-Pursuit 框架，将局部历史目标预测、类型感知实体注意力、ORCA 行为克隆初始化、衰减式专家参照 MAPPO、AEG 难度课程与半空间安全执行组织为统一训练—评测闭环。"
         "冻结协议下，该方法在三种逃逸速度设置上取得 79.5%、83.0% 与 80.5% 的捕获率，并保持较低终局碰撞率。"
         "消融表明专家先验与安全执行最为关键，异构关系表征次之，EPN 与 AEG 提供条件性增益。"
         "后续工作应补充多种子统计、感知扰动、通信约束、不同逃逸策略与轨迹级协同行为分析，并在真机平台验证安全层参数的工程有效性。"),
        ("h1", "附录 A  证据边界与不可外推结论"),
        ("body",
         "现有实验不能充分支撑的结论包括：全局最优、形式化安全不变性、真实飞行安全、强鲁棒性、跨场景泛化、严格统计显著性，以及把 EPN/Attention/MAPPO/ORCA 等成熟组件宣称为本文原创算法。"
         "本文可被证据支持的技术差异，是专家示范、BC 初始化、冻结参照 Actor、KL 衰减调度、AEG 课程与统一安全执行在当前 PEG 协议下的系统组合及其实证效果。"),
        ("h1", "附录 B  与相关工作的定位"),
        ("body",
         "Chen et al.（IEEE RA-L, 2025）与本文均研究局部观测下的多无人机追逃，并使用目标运动预测、注意力表征与 MAPPO 类策略；本文不将这些组件本身宣称为原创。"
         "Peng et al.（IEEE/CAA JAS, 2025）强调有限视场城市空域中的多智能体追逃；本文在任务对象上存在重合，差异主要体现在专家先验训练链路、安全执行接口与统一八方法评测协议。"
         "最终版本仍应补充任务规模、障碍环境、专家知识来源与验证范围的逐项对照表。"),
        ("h1", "参考文献"),
        ("body", "[1] van den Berg J, Guy S J, Lin M, Manocha D. Reciprocal n-body collision avoidance. In: Robotics Research. Springer, 2011."),
        ("body", "[2] Schulman J, Wolski F, Dhariwal P, Radford A, Klimov O. Proximal policy optimization algorithms. arXiv:1707.06347, 2017."),
        ("body", "[3] Yu C, Velu A, Vinitsky E, et al. The surprising effectiveness of PPO in cooperative multi-agent games. NeurIPS, 2022."),
        ("body", "[4] Lowe R, Wu Y I, Tamar A, et al. Multi-agent actor-critic for mixed cooperative-competitive environments. NeurIPS, 2017."),
        ("body", "[5] Fujimoto S, van Hoof H, Meger D. Addressing function approximation error in actor-critic methods. ICML, 2018."),
        ("body", "[6] Ross S, Gordon G, Bagnell D. A reduction of imitation learning and structured prediction to no-regret online learning. AISTATS, 2011."),
        ("body", "[7] Ho J, Ermon S. Generative adversarial imitation learning. NeurIPS, 2016."),
        ("body", "[8] Nair A, McGrew B, Andrychowicz M, et al. Overcoming exploration in reinforcement learning with demonstrations. ICRA, 2018."),
        ("body", "[9] Fujimoto S, Gu S S. A minimalist approach to offline reinforcement learning. NeurIPS, 2021."),
        ("body", "[10] Ames A D, Xu X, Grizzle J W, Tabuada P. Control barrier function based quadratic programs for safety critical systems. IEEE TAC, 2017."),
        ("body", "[11] Hochreiter S, Schmidhuber J. Long short-term memory. Neural Computation, 1997, 9(8):1735–1780."),
        ("body", "[12] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need. NeurIPS, 2017."),
        ("body", "[13] Kipf T N, Welling M. Semi-supervised classification with graph convolutional networks. ICLR, 2017."),
        ("body", "[14] Veličković P, Cucurull G, Casanova A, et al. Graph attention networks. ICLR, 2018."),
        ("body", "[15] PEG 多无人机协同追逃项目代码与冻结评估记录, 2026."),
        ("body", "[16] Chen J, et al. Online Planning for Multi-UAV Pursuit-Evasion in Unknown Environments Using Deep Reinforcement Learning. IEEE Robotics and Automation Letters, 2025. DOI: 10.1109/LRA.2025.3583620."),
        ("body", "[17] Peng Z, et al. Multi-UAV Cooperative Pursuit Strategy With Limited Visual Field in Urban Airspace: A Multi-Agent Reinforcement Learning Approach. IEEE/CAA Journal of Automatica Sinica, 2025. DOI: 10.1109/JAS.2024.124965."),
    ]


def write_markdown(items: list[tuple[str, str]]) -> None:
    lines: list[str] = []
    for style, text in items:
        if style == "title":
            lines += [f"# {text}", ""]
        elif style == "subtitle":
            lines += [f"*{text}*", ""]
        elif style == "h1":
            lines += ["", f"## {text}", ""]
        elif style == "h2":
            lines += ["", f"### {text}", ""]
        elif style == "h3":
            lines += ["", f"#### {text}", ""]
        elif style == "formula":
            lines += ["", "$$", text, "$$", ""]
        elif style == "table":
            rows = text.split("\n")
            header = rows[0].split("|")
            # header[0] is caption-ish label like 表1
            caption = header[0]
            cols = header[1:]
            lines += ["", f"**{caption}**", "", "| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
            for row in rows[1:]:
                cells = row.split("|")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        elif style == "caption":
            lines += ["", f"*{text}*", ""]
        elif style == "abstract":
            lines += [text, ""]
        else:
            lines += [text, ""]
    MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def set_run_font(run, size_pt: float, bold: bool = False, name_cn: str = "宋体", name_en: str = "Times New Roman"):
    run.bold = bold
    run.font.size = Pt(size_pt)
    run.font.name = name_en
    r = run._element
    rPr = r.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn("w:eastAsia"), name_cn)


def add_paragraph(doc: Document, text: str, *, style: str) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(6)
    if style == "title":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Pt(12)
        pf.space_after = Pt(12)
        run = p.add_run(text)
        set_run_font(run, 16, bold=True, name_cn="黑体")
    elif style == "subtitle":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_run_font(run, 11, bold=False)
    elif style == "h1":
        pf.space_before = Pt(14)
        run = p.add_run(text)
        set_run_font(run, 14, bold=True, name_cn="黑体")
    elif style == "h2":
        pf.space_before = Pt(10)
        run = p.add_run(text)
        set_run_font(run, 12, bold=True, name_cn="黑体")
    elif style == "caption":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_run_font(run, 10.5)
    elif style == "formula":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_run_font(run, 11)
    elif style == "table":
        rows = text.split("\n")
        header = rows[0].split("|")
        caption = header[0]
        cols = header[1:]
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cr = cap.add_run(caption)
        set_run_font(cr, 10.5, bold=True)
        table = doc.add_table(rows=1 + len(rows) - 1, cols=len(cols))
        table.style = "Table Grid"
        for j, c in enumerate(cols):
            cell = table.rows[0].cells[j]
            cell.text = ""
            rp = cell.paragraphs[0]
            rr = rp.add_run(c)
            set_run_font(rr, 9, bold=True)
        for i, row in enumerate(rows[1:], start=1):
            cells = row.split("|")
            for j, c in enumerate(cells):
                cell = table.rows[i].cells[j]
                cell.text = ""
                rp = cell.paragraphs[0]
                rr = rp.add_run(c)
                set_run_font(rr, 9)
        # spacer paragraph after table
        doc.add_paragraph()
        return
    else:  # body / abstract
        pf.first_line_indent = Cm(0.74)
        run = p.add_run(text)
        set_run_font(run, 12)


def write_docx(items: list[tuple[str, str]]) -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)
    for style, text in items:
        add_paragraph(doc, text, style=style)
    doc.save(DOCX_PATH)


def main() -> None:
    items = blocks()
    write_markdown(items)
    write_docx(items)
    print(f"wrote {MD_PATH}")
    print(f"wrote {DOCX_PATH}")


if __name__ == "__main__":
    main()
