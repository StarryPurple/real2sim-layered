#set document(
  title: [仿真你能辩护的部分：面向单目 4D 交互 Real2Sim 的证据门控选择性物理],
  author: "匿名作者",
)
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(font: ("Libertinus Serif", "Droid Sans Fallback"), size: 10.5pt, lang: "zh")
#set par(justify: true, leading: 0.72em, spacing: 1.0em)
#set heading(numbering: "1.1")
#show heading: set block(above: 1.4em, below: 0.75em)
#show heading.where(level: 1): set text(size: 13pt)
#show heading.where(level: 2): set text(size: 11pt)
#show heading.where(level: 3): set text(size: 10.5pt, style: "italic")
#set math.equation(numbering: "(1)")
#set enum(numbering: "1.a.")
#set table(stroke: none, inset: (x: 4pt, y: 3.2pt))
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: "algorithm"): set figure.caption(position: top)
#show figure.caption: set text(size: 9pt)
#show link: set text(fill: rgb("#1f4e79"))
#show raw.where(block: false): set text(size: 0.92em)

// ---------------------------------------------------------------------------
// 环境
// ---------------------------------------------------------------------------
#let accent-def = rgb("#1f4e79")
#let accent-prop = rgb("#7a3b00")
#let accent-lem = rgb("#2e6b30")
#let accent-rem = rgb("#555555")

#let envbox(kind, num, accent, title, body) = block(
  width: 100%,
  breakable: true,
  inset: (x: 10pt, y: 8pt),
  radius: 2pt,
  stroke: (left: 2.4pt + accent, rest: 0.4pt + accent.lighten(55%)),
  fill: accent.lighten(94%),
)[
  #text(fill: accent, weight: "bold")[#kind#if num != none [ #num]#if title != none [（#title）]] #h(0.3em)#body
]

#let definition(num, title: none, body) = envbox("定义", num, accent-def, title, body)
#let proposition(num, title: none, body) = envbox("命题", num, accent-prop, title, body)
#let theorem(num, title: none, body) = envbox("定理", num, accent-prop, title, body)
#let lemma(num, title: none, body) = envbox("引理", num, accent-lem, title, body)
#let corollary(num, title: none, body) = envbox("推论", num, accent-lem, title, body)
#let remark(title: none, body) = envbox("注", none, accent-rem, title, body)
#let proof(body) = block(width: 100%, breakable: true, inset: (left: 10pt, right: 4pt, top: 2pt, bottom: 4pt))[#strong[证明。] #body #h(1fr) $square$]

#let algorithm(caption, body) = figure(
  kind: "algorithm",
  supplement: [算法],
  caption: caption,
  block(
    width: 100%,
    inset: (x: 8pt, y: 6pt),
    stroke: (top: 0.8pt, bottom: 0.8pt),
    align(left, text(size: 9.5pt, body)),
  ),
)

#let toprule = table.hline(stroke: 0.8pt)
#let midrule = table.hline(stroke: 0.4pt)
#let bottomrule = table.hline(stroke: 0.8pt)

#let cY = sym.checkmark
#let cP = sym.tilde.op
#let cN = sym.times

#let argmin = math.op("arg min", limits: true)
#let argmax = math.op("arg max", limits: true)

// ---------------------------------------------------------------------------
// 标题
// ---------------------------------------------------------------------------
#align(center)[
  #text(size: 16pt, weight: "bold")[仿真你能辩护的部分：] \
  #v(0.15em)
  #text(size: 13pt, weight: "bold")[面向单目 4D 交互 Real2Sim 的证据门控选择性物理]
  #v(0.7em)
  #text(size: 10.5pt)[匿名作者] \
  #text(size: 9pt, style: "italic")[技术稿：形式化、理论保证与预注册评测协议]
]

#v(0.6em)
#block(inset: (x: 2.2em))[
  #align(center, text(weight: "bold")[摘要])
  #v(0.2em)
  #text(size: 9.5pt)[
    把手–物交互的单目视频转换为可执行的物理场景是一个不适定问题：人手作用力不可观测，深度沿相机射线存在歧义，物体会分裂或被包裹，而任何给定的模拟器都只覆盖物理世界的一部分。我们主张，Real2Sim 系统不应仿真其重建出的一切，而应以未参与拟合的证据为每一项自主物理决策#emph[辩护]。我们在完整的、双向观测的视频上形式化 *Selective Real2Sim*：对每个实体与每个交互阶段，系统在运动学回放、受驱回放与自主仿真之间作出选择，或以带类型的原因弃权；其中包括当场景所需能力超出当前后端时，向更高层级求解器发出的带类型升级。每次激活都受三重门控：(i) 在导出几何上执行、与求解器无关的可容许性检查；(ii) 从不把“未知”当作“一致”的三态观测证据；(iii) 在拟合时被掩去的视频帧上度量的预测增益。运动学证据经由具有显式保证的算子转化为动力学状态：逐实体、SDF 可行的射线求解，附带与质量无关的能量界与闭合形式的精度加权最优解；精确守恒质量、线动量、角动量与动能的平面分裂手术；以及两个一等高层级接口——面向带载荷弹性释放的 `ContinuumHandoverState` 与面向非平面切割和削皮的 `InterfaceSurgeryProtocol`，我们证明了二者的守恒性与可辨识性。视觉–语言模型只以排序假设的形式编译阶段与结构先验，物理可对其行使否决权。Lowering 与引擎无关且经过能力检查，MuJoCo 与 GPU 引擎 Newton 1.0（Warp、MuJoCo Warp、VBD）作为可互换的后端。我们把重建保真度与孪生可信度分开，并以解析探针与跨模拟器反事实探针上的风险–覆盖为后者评分，评测覆盖全部 30 个带真值的 MVOIK-4D case 以及 DexYCB、HOI4D 与 PhysTwin。本文确定形式化、证明与评测协议，不报告任何实验数值。
  ]
]

#v(0.4em)

// ---------------------------------------------------------------------------
= 引言 <sec:intro>
// ---------------------------------------------------------------------------

单目 4D 交互重建的目标是：从单段视频中得到一个可执行场景，视频中的手抓取、按压、切割、搬运并释放多个物体。默认的愿景是“先重建一切，再仿真一切”。对单目输入而言，这一愿景出于五个相互独立的原因而不适定：(i) 人类主体施加的力从未被观测；(ii) 深度沿每条相机射线存在歧义，因此几何上合理的摆放可能在 3D 中悬浮或相互穿透，却与每一帧 2D 轮廓都吻合；(iii) 物体经由切割、削皮或分离改变拓扑；(iv) 物体会被包裹或遮挡，因此证据缺失十分常见，且不得被解读为一致性的证据；(v) 任何模拟器都只覆盖场景中本构现象与拓扑现象的一个子集。

仿真孪生只在其自主物理可被辩护之处才有价值。在其他地方，对观测轨迹的运动学回放比必须猜测未观测力的模拟器更忠实。这一观察把 Real2Sim 重新表述为选择性分类 [14] 意义下的#emph[选择性预测]问题：系统可以拒绝仿真，此时质量必须与覆盖率联合报告。拒绝必须带类型，因为“后端缺少该能力”“证据为空”“证据与仿真矛盾”与“仿真相对回放没有增益”对下游用户和未来的求解器升级具有不同的后果。

这一观点与可工作的系统之间隔着四个技术障碍。第一，激活判决不得复用其拟合所用的证据，否则门控是循环的。第二，可容许性不得依赖产生推演的求解器，否则无法在同等条件下评判相互竞争的方法。第三，把物体从手交接给自主物理时，不得注入能量、不得把物体移出其标定射线，也不得依赖静默的碰撞。第四，可用求解器能力的集合有限但不断增长，因此一个当前超出后端能力的场景（带载荷弹性回弹、非平面削皮）必须现在就被完整表示，并在接入具备该能力的求解器时被干净地激活。

*贡献。* 每项贡献均按其证据所支持的范围陈述。

+ *Selective Real2Sim：形式化与判决过程（C1）。* 我们在“实体 $times$ 区间”上定义激活，其有序等级为 $"L3" succ "L2" succ "L1" succ "L0"$，并配有带类型的弃权码与升级码。该判决过程可证明是全的且单值的（命题 2），对轨迹级拟合量是非循环的（引理 5），其耦合复检单调且终止（命题 3）。其支撑集是承载闭包算子的最大不动点（引理 1），并随后端能力单调增长（引理 4），这使得向更高层级求解器的升级在构造上即是可靠的。
+ *带保证的状态转换算子与高层级接口（C2）。* $Phi_"bridge"$ 沿标定射线求解逐实体、连续、SDF 可行的深度，具有可靠且 $2 eta$-完备的可行集枚举（命题 5）、闭合形式的精度加权最优解（命题 6），以及与质量无关的能量跳变界。平面分裂手术精确守恒质量、线动量与角动量以及动能（命题 1）。`ContinuumHandoverState` 与 `InterfaceSurgeryProtocol` 把这两个算子推广到带载荷连续体与非平面手术，具有释放连续性（命题 7）、比刚度可辨识性（命题 8 与命题 9），以及带能量预算的划分守恒（定理 1）。
+ *防投机评测协议（C3）。* 重建保真度 $S_"recon"$ 与孪生可信度 $S_"twin"$ 相互分离；不可执行的实体记为 N/A 而非零分；孪生质量以解析探针与跨模拟器合成真值上的风险–覆盖（AURC）评分，其中合成真值由不同于执行方法的引擎生成。该协议覆盖全部 30 个带真值的 MVOIK-4D case、一个预先声明的困难样本分层，以及 DexYCB、HOI4D 与 PhysTwin。

因子化场景表示（所有权、受力、可观测性）是必要的基础，而非独立的贡献。阈值在与所有评测集不相交的合成校准子集上标定；本文不声称任何数值结果。

#let stage(body) = block(
  width: 1.08in,
  inset: 5pt,
  radius: 2pt,
  stroke: 0.5pt + luma(120),
  fill: luma(245),
  align(center, text(size: 7.5pt, body)),
)
#let arr = text(size: 10pt)[$arrow.r$]

#figure(
  stack(
    dir: ttb,
    spacing: 9pt,
    grid(
      columns: 9,
      align: horizon + center,
      column-gutter: 2pt,
      stage[*感知与提升* \ 轨迹、掩码、度量深度、水密资产],
      arr,
      stage[*VLM 编译器* \ PhaseSpec + 排序假设；不输出几何],
      arr,
      stage[*Factorized Scene IR* \ WF1--WF6，导出拓扑],
      arr,
      stage[*能力受限 lowering* \ $"supp"$、$"LB"$、带类型 ESCALATE / OOD],
      arr,
      stage[*证据门控* \ $Psi$、三态 $E_i (k)$、留出 $Delta_"phys"$],
    ),
    grid(
      columns: 7,
      align: horizon + center,
      column-gutter: 2pt,
      stage[*状态转换* \ $Phi_"bridge"$、平面分裂、连续体 / 手术接口],
      arr,
      stage[*有界精化器 + 单调复检* \ 物理对先验的否决],
      arr,
      stage[*后端* \ MuJoCo $|$ Newton 1.0（MJWarp、VBD）$|$ 更高层级],
      arr,
      stage[*评测* \ $S_"recon"$、$S_"twin"$、覆盖率、AURC],
    ),
  ),
  caption: [Selective Real2Sim 流水线。VLM 编译器之后的每一阶段在给定输入时都是确定性的；编译器只对离散假设排序，物理阶段可对其否决。],
) <fig:pipeline>

// ---------------------------------------------------------------------------
= 相关工作 <sec:related>
// ---------------------------------------------------------------------------

*单目 4D 交互重建。* Harness4D [1] 通过一个闭环智能体把多物体交互的单目 RGB 视频提升为可编辑场景，该智能体具备 BVH 碰撞与实体包含验证、回归门控回滚，以及面向切割、按压与抓取的交互专用内核，并在 MVOIK-4D 上评测。它是最接近的已有工作：同一基准族、闭环、几何验证。根据我们所能获得的摘要级阅读，我们没有发现关于是否运行自主动力学的逐实体判决，也没有发现带类型的弃权；它是否运行自主前向动力学尚待全文核实，我们所声称的增量也相应受限（见下文）。OVOW [9] 以运动学运动分类与支撑组装进行开放词汇发现，但不运行自主前向物理。4DCodeBench [11] 以包含断裂的合成真值评测单目到代码的 4D 重建。PSG-4D [13] 引入 4D 全景场景图，其节点与时间关系类似于我们的所有权与事件结构，但不涉及物理。

*物理落地的 Real2Sim 与数字孪生。* PhysTwin [5] 由稀疏多视角 RGB-D 逆向拟合弹簧–质点连续体，并评测未来预测。CRISP [7] 以接触引导补全与 RL 人形控制，从单目视频恢复人体与静态场景。Support2Sim [8] 估计静态场景的稳定支撑构型。PhysGraph [3] 与 PhysX-Omni [6] 借助视觉–语言模型为静态场景与生成资产推断物理属性。USDCraft [2] 以复检循环组合带类型的仿真就绪部件。OmniPhysGS [4] 把高斯表示与 MPM 本构族耦合以实现生成式动力学。这些工作都不逐实体、逐阶段地判断自主物理是否有据，也都不报告考虑弃权的孪生质量。

*运动学–动力学切换。* Zordan 等 [12] 在冲击发生时把动作捕捉角色从运动学播放切换到仿真，并在之后切回。我们的交接在三方面不同：待交接的状态来自单目输入，因而存在射线歧义；目标构型必须 SDF 可行；转换附带与质量无关的能量界。我们把 $Phi_"bridge"$ 定位为一个方法组件，而非一种范式。

*物理保真度评测与选择性预测。* GaussianBench [10] 以解析探针上的 PASS / FAIL / NA / INVALID 结果对物理合理性评分；我们在真实数据的反事实探针上沿用其结果分类。选择性分类 [14] 把弃权表述为风险–覆盖权衡；我们把这一框架迁移到孪生可信度上。

*模拟器。* MuJoCo [15] 提供采用互补式接触的 CPU 多体引擎。Newton 1.0 [16] 是构建于 NVIDIA Warp 之上的开源 GPU 引擎，以 MuJoCo Warp 承担刚体与铰接体、以 Vertex Block Descent（VBD）[17] 承担形变体；我们将其指定为与 MuJoCo 位于同一 lowering 边界之后的高性能与跨求解器层。

#figure(
  {
    set text(size: 7.4pt)
    set par(justify: false)
    table(
      columns: (1.25fr, 1.1fr, 1fr, 1.05fr, 0.95fr, 0.9fr, 0.9fr, 1.05fr),
      align: left + horizon,
      toprule,
      [*工作*], [*输入*], [*动态多物体视频*], [*自主前向动力学*], [*实体 $times$ 区间选择 / 弃权*], [*运动学 $arrow.r$ 动力学交接*], [*拓扑事件*], [*留出 / 反事实评测*],
      midrule,
      [Harness4D [1]], [单目 RGB], [#cY MVOIK-4D], [#cP 切割 / 按压 / 抓取内核；待核实], [#cN], [#cN], [#cY 切割内核], [#cP 违例指标],
      [USDCraft [2]], [扫描 / 图像 / 文本], [#cN 静态资产], [#cY 仿真就绪资产], [#cN], [#cN], [#cN], [#cN],
      [PhysGraph [3]], [多视角 RGB-D], [#cN 静态场景], [#cP 属性推断], [#cN], [#cN], [#cN], [#cN],
      [OmniPhysGS [4]], [文本 / 3DGS], [#cN 生成式], [#cY MPM], [#cN], [#cN], [#cP], [#cN],
      [PhysTwin [5]], [稀疏多视角 RGB-D], [#cP 单物体 + 手], [#cY 弹簧–质点], [#cN], [#cN], [#cN], [#cY 未来预测],
      [PhysX-Omni [6]], [图像], [#cN 生成式], [#cY 资产], [#cN], [#cN], [#cN], [#cP 基准],
      [CRISP [7]], [单目], [#cP 人体 + 静态场景], [#cY RL 人形控制], [#cN], [#cN], [#cN], [#cY 跟踪失败],
      [Support2Sim [8]], [视频 / 图像], [#cN 静态支撑], [#cP 稳定初态], [#cN], [#cN], [#cN], [#cP],
      [OVOW [9]], [单目], [#cY], [#cN 运动学 + 支撑], [#cP VLM 运动分类], [#cN], [#cN], [#cP],
      [GaussianBench [10]], [基准], [--], [--], [--], [--], [--], [#cY PASS / FAIL / NA / INVALID],
      [4DCodeBench [11]], [基准，单目 $arrow.r$ 代码], [#cY], [#cP], [#cN], [#cN], [#cY 断裂], [#cY 合成 GT],
      [Zordan 等 [12]], [动作捕捉], [人体], [#cY], [#cN], [#cY], [#cN], [#cN],
      [PSG-4D [13]], [RGB-D / 点云], [#cY], [#cN], [#cN], [#cN], [#cN], [#cN],
      midrule,
      [*本文*], [单目 RGB(A)], [#cY], [#cY 仅在激活处], [#cY 带类型], [#cY 射线上 + 能量界], [#cY 平面；非平面经升级], [#cY 风险–覆盖],
      bottomrule,
    )
  },
  caption: [定位比较。#cY：摘要支持；#cP：部分支持或需全文核实；#cN：摘要中未发现。条目反映截至 2026-12-11 的摘要级阅读。],
) <tab:compare>

*相对 Harness4D 的增量。* 可容许性检查器 $Psi$（@sec:psi）与 Harness4D 的 BVH 与包含检查属于同一类，不作为贡献声称；我们在 $Psi$ 内部的增量是排除手部接触帧的非弹道悬浮定义，以及与质量无关的能量跳变项。择优假设枚举同样不作为贡献声称。所声称的增量是：(a) 带类型弃权与升级的、可容许性优先的留出激活门控（C1）；(b) 带保证的状态转换算子（C2）；(c) 反事实风险–覆盖评测（C3）。若全文阅读表明 Harness4D 已执行选择性自主仿真，则 C1 收窄为非循环门控与带类型弃权语义。

// ---------------------------------------------------------------------------
= 因子化场景 IR 与能力受限 lowering <sec:ir>
// ---------------------------------------------------------------------------

== 问题设定 <sec:setting>

输入为一段完整的单目视频 $V_(1:T) = {I_1, dots, I_T}$（RGB；若提供 alpha 遮罩则为 RGBA），附带标定内参 $bold(K)_"cam"$ 与相机中心 $bold(c)$。重建是#emph[全视频且双向的]：时刻 $t$ 的估计可以使用 $t$ 之前与之后的帧，类似于平滑而非滤波。输出为一个可执行的混合场景
$ cal(S) = (cal(G)_"IR", cal(A)(t), Theta, X_(1:T), M) , $ <eq:scene>
其中 $cal(G)_"IR"$ 为因子化场景 IR，$cal(A)(t)$ 为分段常值、随事件演化的资产，$Theta$ 为物理参数，$X_(1:T)$ 为轨迹，$M$ 为每个“实体–区间”对指定模式与原因码。视频内的帧只为内部激活门控（@sec:gain）而从拟合中掩去；评测证据来自留出相机、真值点云与合成真值，从不来自输入帧。

== 因子化场景 IR <sec:irdef>

#definition(1, title: [Factorized Scene IR])[
  因子化场景 IR 是一个元组 $cal(G)_"IR" = (cal(E), cal(P), cal(R), cal(C)_"IR", cal(E)_"ev", cal(H), cal(W))$，其组成如下。
  - $cal(E)$ 是有限实体集。
  - $cal(P)$ 是有限部件集，带归属映射 $pi: cal(P) -> cal(E)$。每个部件 $p$ 带有本构类 $kappa(p) in bb(K) = {"rigid", "elastic_solid", "flexible_1d_2d", "plastic_or_fracture", "fluid_or_multiphysics"}$、界面类型 $iota(p) in {"solid", "hollow"}$、水密几何 $Omega_p$ 与参数 $theta_p$。
  - $cal(R)$ 是所有权映射 $"own": cal(E) -> {"indep"} union {"attached"(e', c)} union {"derived"(e', "ev")}$；其诱导的父子关系构成森林。
  - $cal(C)_"IR"$ 是约束集，约束 $c = ("kind", p_a, p_b, T_c, "params")$ 的生效区间为 $T_c = [tau_"on", tau_"off")$，且 $"kind" in {"bilateral_coupling", "cohesive_interface", "boundary_attachment", "revolute", "prismatic"}$。IR 不含接触排除原语；碰撞豁免只存在于交接算子内部（@sec:bridge）。空心壳碰撞体由 $iota$ 导出，而非声明。
  - $cal(E)_"ev"$ 是事件集，事件 $"ev" = ("kind", tau_"ev", "parents", "children")$ 满足 $"kind" in {"fission", "grasp_engage", "grasp_release", "occlusion_reveal", "field_entry"}$。
  - $cal(H)$（PhaseSpec）把 $[0, T]$ 划分为区间 $I_1, dots, I_n$，并附受力、可观测性与支撑三张表
  $ f: cal(E) times [n] -> bb(F), quad o: cal(E) times [n] -> bb(O), quad s: cal(E) times [n] -> {"observed", "disproved", "unknown"}, $
  其中 $bb(F) = {"autonomous", "agent_grasp", "tool_mediated", "self_actuated"}$，$bb(O) = {"fully_visible", "contact_occluded", "enclosed_unobserved"}$。
  - $cal(W)$ 是交接窗集合 $W_k = [t_k^(-), t_k^(+)]$，交接窗只设置在对某个实体 $i$ 满足 $f(i, k-1) != "autonomous"$ 且 $f(i, k) = "autonomous"$ 的边界上。
]

可观测性与界面类型正交：透明空心容器中的内容物为 `fully_visible`。支撑采用三态，使遮挡产生 `unknown`，从不产生 `disproved`。

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    toprule,
    [*条件*], [*陈述*],
    midrule,
    [WF1], [各区间互不相交、左闭右开，且 $union.sq.big_(k=1)^n I_k = [0, T]$。],
    [WF2], [每个事件时刻 $tau_"ev"$ 都是区间边界。],
    [WF3], [存活集 $A(tau)$：`derived` 子体只在 $tau >= tau_"ev"$ 时存在；在 $tau_"ev"$ 之前，其物质属于母体。],
    [WF4], [每个约束的两个端点在整个 $T_c$ 内都存活。],
    [WF5], [所有权关系 $cal(R)$ 无环。],
    [WF6], [每个交接窗 $W_k$ 恰好对应一个“受驱→自主”边界。],
    bottomrule,
  ),
  caption: [良构条件，由 schema 校验器强制执行。],
) <tab:wf>

*导出拓扑。* 拓扑不是输入。函数 $"top"(e)$ 按如下顺序返回第一个适用的标签：(1) 若 $e$ 是某分裂事件的母体，则为 `fission`；(2) 若有 revolute 或 prismatic 约束作用于 $e$，或 $e$ 有 `attached` 子体，则为 `articulated`；(3) 若 $e$ 上的某个耦合或内聚约束满足 $tau_"off" < infinity$，则为 `detachable`；(4) 若有 `grasp_engage` 事件作用于 $e$ 且其后无释放，则为 `merging`；(5) 否则为 `intact`。由于最后一个标签是兜底项且顺序固定，$"top"$ 是全的且确定的，拓扑不携带 $(cal(C)_"IR", cal(E)_"ev", cal(R))$ 之外的任何信息。

== 能力域与承载图 <sec:cap>

实体的本构需求为 $cal(K)(e) = {kappa(p) : pi(p) = e}$。其约束需求 $cal(U)(e)$ 包含：触及 $e$ 的所有约束类型；若 $e$ 有空心部件，则含 token `hollow_shell`；若 $e$ 有连续体部件且某个交接窗 $W_k$ 违反 @sec:continuum 的无载荷前提，则含 token `continuum_loaded_handover`；若 $e$ 是某分裂事件的母体且其分离曲面非平面，则含 token `nonplanar_cut`。后端 $cal(B)$ 声明能力 $(bb(K)_cal(B), bb(U)_cal(B))$，覆盖定义为谓词
$ "cov"_cal(B) (e) = [cal(K)(e) subset.eq bb(K)_cal(B)] and [cal(U)(e) subset.eq bb(U)_cal(B)] . $ <eq:cov>

#emph[承载]关系 $"LB" subset.eq cal(E)^2$ 在以下情形包含 $(e, a)$：(i) 某持久约束连接 $e$ 与 $a$；(ii) $e$ 与 $a$ 之间存在 `attached` 所有权；(iii) $a$ 占据 $e$ 的空心部件；(iv) $e$ 与 $a$ 之间存在 `derived` 所有权（双向均计），因为手术在二者之间转移物质。单纯的接触邻接不构成承载。

#definition(2, title: [能力受限可达子图])[
  对后端 $cal(B)$，令
  $ S_0 = {e in cal(E) : "cov"_cal(B) (e)}, quad S_(j+1) = {e in S_j : forall a, (e, a) in "LB" => a in S_j} . $ <eq:supp>
  该序列不增，其极限记为 $"supp"_cal(B)$。限制 $cal(G)|_("supp")$ 保留 $"supp"_cal(B)$ 中的实体及其部件、两端点均在 $"supp"_cal(B)$ 中的约束、被保留实体的交接窗，以及限制到被保留实体上的 $cal(H)$。
]

对 $S subset.eq S_0$，令 $F(S) = {e in S_0 : forall a, (e, a) in "LB" => a in S}$。$F$ 单调：$S subset.eq S'$ 蕴含 $F(S) subset.eq F(S')$。

#lemma(1, title: [最大不动点])[
  序列 @eq:supp 至多经过 $abs(S_0) <= abs(cal(E))$ 次严格下降后稳定，且 $"supp"_cal(B)$ 是 $F$ 的最大不动点。
]
#proof[
  由构造，$S_(j+1) = S_j inter F(S_j) subset.eq S_j$；$S_0$ 的子集构成的严格下降链长度至多为 $abs(S_0)$，因此序列在某个 $S^*$ 处稳定。我们对 $j$ 归纳证明 $F(S_j) subset.eq S_j$。$j = 0$ 时成立，因为 $F$ 映入 $S_0$。若 $F(S_j) subset.eq S_j$，则由单调性与 $S_(j+1) subset.eq S_j$ 得 $F(S_(j+1)) subset.eq F(S_j)$，从而 $F(S_(j+1)) subset.eq S_j inter F(S_j) = S_(j+1)$。在极限处，$S^* = S^* inter F(S^*)$ 给出 $S^* subset.eq F(S^*)$，而归纳给出 $F(S^*) subset.eq S^*$，故 $S^*$ 是不动点。关于最大性，设 $X subset.eq S_0$ 满足 $X subset.eq F(X)$。若 $X subset.eq S_j$，则 $X subset.eq F(X) subset.eq F(S_j)$，故 $X subset.eq S_(j+1)$。因此对每个后不动点 $X$ 都有 $X subset.eq S^*$，由 Knaster--Tarski 刻画，$S^*$ 是最大不动点。
]

#lemma(2, title: [可达性刻画])[
  令 $"Reach"(e)$ 为从 $e$ 出发沿有向 $"LB"$ 路径可达的实体集（含 $e$）。则 $e in "supp"_cal(B)$ 当且仅当 $"Reach"(e) subset.eq S_0$。
]
#proof[
  （$arrow.l.double$）令 $R = {e : "Reach"(e) subset.eq S_0}$。则 $R subset.eq S_0$，且对 $e in R$ 与 $(e, a) in "LB"$ 有 $"Reach"(a) subset.eq "Reach"(e) subset.eq S_0$，故 $a in R$；于是 $R subset.eq F(R)$，由引理 1 得 $R subset.eq "supp"_cal(B)$。（$arrow.r.double$）由于 $"supp"_cal(B) subset.eq F("supp"_cal(B))$，$"supp"_cal(B)$ 中元素的每个 $"LB"$ 后继都位于 $"supp"_cal(B)$ 中；对路径长度归纳得 $"Reach"(e) subset.eq "supp"_cal(B) subset.eq S_0$。
]

引理 2 精确地给出传播规则：弃权只沿承载关系传播。杯中的液体使杯子弃权；仅被手触碰的物体则不会。

#lemma(3, title: [限制保持良构性与覆盖])[
  若 $cal(G)_"IR"$ 满足 WF1--WF6，则 $cal(G)|_("supp")$ 满足 WF1--WF6，且对每个被保留实体 $"cov"_cal(B) (e)$ 成立。此外，没有 $"LB"$ 边离开 $"supp"_cal(B)$。
]
#proof[
  WF1 与 WF2 涉及区间划分，划分不变。WF3：被保留的 `derived` 子体的母体也被保留，因为 derived 所有权属于 $"LB"$，且引理 2 适用。WF4 成立，因为只保留两端点均被保留的约束。WF5：无环关系的子关系无环。WF6：被保留的交接窗是原交接窗的子集，且保持其边界。覆盖由 $"supp"_cal(B) subset.eq S_0$ 推出，对 $"LB"$ 的封闭性由 $"supp"_cal(B) subset.eq F("supp"_cal(B))$ 推出。
]

== 已弃权邻居 <sec:neighbors>

#definition(3, title: [已弃权邻居的边界语义])[
  设 $a in.not "supp"_cal(B)$ 与 $"supp"_cal(B)$ 接触邻接；由引理 3，该邻接不是承载关系。若 $a$ 有几何代理与运动学估计，则把它作为无穷有效质量的#emph[单向规定轨迹碰撞体] $chi_a (tau)$ 插入 lowering 后的场景，其位姿跟随回放轨迹。否则略去 $a$，并在诊断中记录这一省略。
]

此时被保留的子系统是一个具有时变 Lipschitz 边界的开放力学系统；与 $chi_a$ 交换的动量在子系统内不守恒，因此能量跳变检查（@sec:psi）不施加于碰撞体。耦合复检（@sec:recheck）降级某实体时也使用同一构造。

== 引擎无关的 lowering 与后端注册表 <sec:lowering>

Lowering $cal(L)_cal(B): cal(G)|_("supp") -> cal(S)_cal(B)$ 把受限 IR 映射为后端场景。由引理 3，它总是适用。所有求解器私有机制（接触参数、约束稳定化、诸如 CoACD [22] 的凸分解）都严格位于 $cal(L)_cal(B)$ 之下；其上的一切（包括可容许性检查器 $Psi$）只读取导出的位姿化网格与一个有限性标志。这就是 #emph[Lowering 隔离]不变量。

活动注册表 $frak(B)$ 包含 MuJoCo 3.x [15]（CPU；刚体、铰接体、经有界凸壳表示的空心体）与 Newton 1.0 [16]（GPU；MuJoCo Warp 承担刚体与铰接体，VBD [17] 承担形变体），并在更高层级（预应力连续体、界面手术）可用时将其纳入。一个耦合场景在单一后端上运行，后端按
$ cal(B)^* = argmax_(cal(B) in frak(B)) ( abs("supp"_cal(B)), - "cost"_cal(B) ) $ <eq:backend>
以词典序选取，平局按固定的注册表顺序打破。Newton 另外作为批量 GPU 引擎，执行 @sec:gain 的逐折推演与 @sec:eval 的反事实探针。

#lemma(4, title: [能力单调性])[
  若 $bb(K)_cal(B) subset.eq bb(K)_(cal(B)')$ 且 $bb(U)_cal(B) subset.eq bb(U)_(cal(B)')$，则 $"supp"_cal(B) subset.eq "supp"_(cal(B)')$。
]
#proof[
  覆盖关于所声明的能力单调，故 $S_0^cal(B) subset.eq S_0^(cal(B)')$，从而对每个 $S$ 有 $F_cal(B) (S) subset.eq F_(cal(B)') (S)$。于是后不动点 $X subset.eq F_cal(B) (X)$ 也是 $F_(cal(B)')$ 的后不动点，由引理 1 得 $"supp"_cal(B) subset.eq "supp"_(cal(B)')$。
]

#corollary(1, title: [干净升级])[
  注册一个能力扩展了 $cal(B)^*$ 的后端，绝不会把任何实体移出支撑集；唯一障碍是某个新被覆盖 token 的实体，无需对 $cal(G)_"IR"$ 作任何改动即可进入支撑集。
]

// ---------------------------------------------------------------------------
= 证据门控的选择性激活与可容许性 <sec:gate>
// ---------------------------------------------------------------------------

本节对每个实体 $i$ 与区间 $k$ 定义：用于判定模式的证据、判决函数本身，以及与之交互的两个循环（精化器与耦合复检）。@alg:overall 概括了整个过程。

#algorithm([在完整视频上的 Selective Real2Sim 编译])[
  *输入：* 完整视频 $V_(1:T)$、标定、活动后端注册表 $frak(B)$。 \
  *输出：* 带原因码的模式映射 $M$、孪生标志 $A$、可执行场景 $cal(S)$。
  + 经由外部预言机完成感知与提升（轨迹、掩码、度量深度、水密资产）。
  + VLM 编译器输出 PhaseSpec 提案与排序的结构假设（定义 6）。
  + 组装 $cal(G)_"IR"$，校验 WF1--WF6，导出拓扑。
  + 对每个 $cal(B) in frak(B)$ 计算 $"supp"_cal(B)$（定义 2）；按 @eq:backend 选取 $cal(B)^*$。
  + *对每个* 满足 $i in "supp"$、$f(i, k) = "autonomous"$ 且 $"N3"_i (k)$ 的 $(i, k)$ *执行*
    + 运行有界精化器（@alg:refiner），得到 $h^*$ 与 $Psi_i^"phys" (k)$。
    + 在 $O_i (k)$ 上构造分块折；计算 $hat(Delta)_i (k)$ 与 $hat("SE")_i (k)$（@sec:gain）。
    + 计算 $"obs_ok"_i (k)$ 与 $G_i (k)$。
  + 按定义 4 为所有 $(i, k)$ 指定 $M_i (k)$；在每个 $"L3"$ 区间之前的交接窗上施加 $Phi_"bridge"$。
  + 运行单调耦合复检（@alg:recheck）；计算 $A_i$（定义 5）。
  + 最终 $"L3"$ 推演可用全部帧重拟参数；模式保持冻结。
] <alg:overall>

== 必要条件 <sec:necessary>

- $"N1"_i := i in "supp"_(cal(B)^*)$（在活动后端下可达）。
- $"N2"_i (k) := f(i, k) = "autonomous"$。`self_actuated` 与 `tool_mediated` 均视为受驱。
- $"N3"_i (k)$（非平凡动力学）是下列条件的析取：$s(i, k) = "disproved"$；$I_k$ 起点处有释放或分裂事件；$I_k$ 内观测位移 $>= epsilon_x$ 或转角 $>= epsilon_theta$；$I_k$ 起点处支撑间隙 $> epsilon_c$。$"N3"$ 不依赖可观测性：仅凭遮挡从不触发激活。

== 三态观测证据 <sec:evidence>

$i$ 在 $I_k$ 内的可观测帧为 $O_i (k) = {t in I_k : "area"(m_t^i) >= a_"min" and not "occluded"_i (t)}$，证据集再加上 $I_k$ 之后的首次显现帧：
$ E_i (k) = O_i (k) union {i " 在 " I_k " 之后的首次显现帧"} . $ <eq:evidence>
观测一致性取三值，$"obs_ok"_i (k) in {top, bot, "unk"}$，且 $"obs_ok"_i (k) = "unk"$ 当且仅当 $E_i (k) = emptyset$。否则
$ "obs_ok"_i (k) = [ max_(t in E_i (k)) macron(ell) (hat(x)^"phys", t) <= tau_"obs" (o) ] and [ max_(t in E_i (k), "conf"_R (t) >= c_R) angle (R_t^"phys", R_t^"obs") <= tau_"rot" (o) ] , $ <eq:obsok>
其中容差依赖于可观测性，旋转只在旋转置信度不低于 $c_R$ 的帧上比较。“未知”从不与“一致”混同：判决函数先对 $"unk"$ 分支，再读取 $top$ 或 $bot$。

== 非循环的留出预测增益 <sec:gain>

*逐帧损失。* 对预测的位姿化网格 $hat(x)_t$、观测掩码 $m_t$、观测质心 $c_t^"obs"$ 与包围盒对角线 $d_t$（像素），
$ macron(ell) (hat(x), t) = min ( 2, [1 - "IoU" (Pi_"sil" (hat(x)_t), m_t)] + norm("proj" (c(hat(x)_t)) - c_t^"obs")_2 / d_t ) . $ <eq:lbar>
该损失无量纲且有界。IoU 项能捕捉质心误差很小、仅由旋转造成的失败（例如倾倒）。

*分块掩帧交叉验证。* 把 $O_i (k)$ 切分为 $B$ 个连续块 $M_1, dots, M_B$，每块至少 0.25 s，并令第 $b$ 折的拟合集为 $F_b = O_i (k) without M_b$。运动学预测器 $hat(x)_b^"kin"$ 在 $F_b$ 上插值位姿：位置采用 PCHIP，姿态采用 $"SO"(3)$ 上的 $C^1$ Lie--Hermite 插值，两端以匀速外推。物理预测器 $hat(x)_b^"phys"$ 只由 $F_b$ 估计初态（当 $I_k$ 始于交接时经由 $Phi_"bridge"$），只用 $F_b$ 在至多九个点的网格上拟合摩擦与恢复系数，然后在 $I_k$ 上开环推演。

*增益估计。* 记 $M = union.big_b M_b$，$b(t)$ 为掩码包含 $t$ 的那一折，
$ hat(Delta)_i (k) = 1 / abs(M) sum_(t in M) d_t, quad d_t = macron(ell) (hat(x)_(b(t))^"kin", t) - macron(ell) (hat(x)_(b(t))^"phys", t) . $ <eq:gain>
由于 $d_t$ 存在序列相关，$hat("SE")_i (k)$ 由移动块 bootstrap [18] 计算：取块长 $L = ceil(0.25 "s" dot "fps")$，有放回地抽取 $ceil(abs(M) / L)$ 个由连续 $d_t$ 组成的重叠块并求平均，重复 1000 次，取重复样本的标准差。

*可容许性优先门控。*
$ G_i (k) = [ hat(Delta)_i (k) - z_alpha hat("SE")_i (k) > delta ] or [ Psi_i^"kin" (k) = 0 and hat(Delta)_i (k) + z_alpha hat("SE")_i (k) >= -delta ] . $ <eq:gate>
该门控按词典序比较回放与物理：先比较可容许性，再比较留出预测。第一个析取项是边际为 $delta$ 的单侧优效检验。第二个析取项是边际为 $delta$ 的非劣效检验，仅当回放在物理上不可容许（$Psi^"kin" = 0$，例如深度误差导致悬浮）且物理在 2D 上并未显著更差时才被采纳。因此，物理上不可能的回放不能仅凭投影上的准确而胜出。当回放可容许且物理没有显著增益时，实体判为 `L0/LOW_GAIN`：回放已足够，孪生可信度另行判断（定义 5）。边际 $delta$ 无量纲（$delta = 0.02$ 约对应 2% 的 IoU）；$delta$ 与 $z_alpha$ 只在合成校准子集上标定。

#lemma(5, title: [非循环性])[
  对每一折 $b$，$hat(x)_b^"kin"$ 与 $hat(x)_b^"phys"$ 所拟合的全部轨迹级量（插值节点、初态、摩擦、恢复系数）都是 $F_b$ 上观测与两个预测器共享的、与折无关的输入（IR、资产几何）的函数。因此扰动 $M_b$ 上的观测不改变第 $b$ 折的两个预测器，且第 $b$ 折的评分帧与其拟合帧不相交。评测证据（留出相机、真值点云、合成真值）从不是方法的输入，因此门控证据与评测证据不相交。
]
#proof[
  由构造，第 $b$ 折的拟合例程只接收限制在 $F_b$ 上的观测序列，且 $M_b inter F_b = emptyset$。共享输入以相同方式进入两个预测器，因而在 @eq:gain 中不能偏袒任何一方。方法的数据接口只接收输入视频帧与标定；评测产物只由评测代码读取。最终 $"L3"$ 推演可在判决之后用全部帧重拟，但判决此时已冻结，不依赖于重拟。
]

== 与求解器无关的可容许性 $Psi$ <sec:psi>

$Psi$ 只读取导出的位姿化碰撞网格——在每一帧采样，在交接窗内以仿真步频采样——并用 BVH 加速的有符号距离查询它们（CPU 上为 Open3D 射线投射场景；GPU 上为 Warp 网格）。令 $phi_j (x, tau)$ 为 $x$ 到物体 $j$ 位姿化表面的有符号距离，内部为负。对空心部件，$phi_j$ 取到壳体实体的距离，使空腔计为外部，内容物不会被误判为穿透。地面为 $phi(x) = x_z - z_"floor"$。令 $ell_i = "Vol"_i^(1 slash 3)$。按惯例，同一实体中由关节相连的相邻部件之间豁免相互穿透。

*穿透。*
$ e_("pen",i) (k) = 1 / ell_i q_(0.99) { max(0, - min_(j != i) phi_j (x, tau)) : x in V_i (tau), tau in I_k } . $ <eq:epen>

*非弹道悬浮。* 记 $"gap"_i (tau)$ 为 $i$ 到最近其他表面（含地面）的距离，$a_i (tau)$ 为经 Savitzky--Golay 平滑的质心的中心差分加速度，$"hand"_i (tau)$ 为由所有被评方法共享的同一固定手部检测器产生的手部邻近掩码，
$ "float"_i (tau) = ["gap"_i (tau) > epsilon_c] and [norm(a_i (tau) - bold(g)) > epsilon_a] and [not "hand"_i (tau)], quad e_("float",i) (k) = abs({tau in I_k : "float"_i (tau)}) / abs(I_k) . $ <eq:efloat>
自由飞行（$a_i approx bold(g)$）不算悬浮；手部接触帧由一个不同于方法自身受力标签的掩码排除，因此该定义不是循环的。

*与质量无关的能量跳变。* 在交接窗 $W_k$ 处，令 $v_i^(+)$、$omega_i^(+)$ 为交接后的速度，$v_i^"ref"$、$omega_i^"ref"$ 为只由拟合帧估计、经去尖峰处理的观测参考值。记 $macron(I)_i = I_i slash m_i$ 为回转张量，$Delta z_i$ 为质心高度变化，
$ e_("jump",i) = max ( norm(v_i^(+) - v_i^"ref") / max(norm(v_i^"ref"), sqrt(g ell_i)), abs( (Delta z_i) / ell_i + (norm(v_i^(+))^2 - norm(v_i^"ref")^2) / (2 g ell_i) + (omega_i^(+ top) macron(I)_i omega_i^(+) - omega_i^("ref" top) macron(I)_i omega_i^"ref") / (2 g ell_i) ) ) . $ <eq:ejump>
下限 $sqrt(g ell_i)$ 是特征自由落体速度，可防止静止时除以零。

#lemma(6, title: [质量无关性与量纲一致性])[
  @eq:ejump 的第二个自变量等于 $abs(Delta E_i) slash (m_i g ell_i)$，其中 $E_i = m_i g z_i + 1/2 m_i norm(v_i)^2 + 1/2 omega_i^top I_i omega_i$。在均匀密度下，对每个 $s > 0$，$e_("jump",i)$ 在 $m_i |-> s m_i$ 下不变，且 @eq:epen、@eq:efloat、@eq:ejump 的所有项均无量纲。
]
#proof[
  从 $E_i$ 中提出 $m_i$：$E_i = m_i (g z_i + 1/2 norm(v_i)^2 + 1/2 omega_i^top macron(I)_i omega_i)$。以 $m_i g ell_i$ 除 $Delta E_i$ 恰好得到第二个自变量。在均匀密度下 $I_i$ 与 $m_i$ 成比例，故 $macron(I)_i$ 只依赖形状，表达式不含质量。长度除以 $ell_i$，速度平方除以 $g ell_i$，回转张量具有长度平方的量纲，因此每一项都无量纲。
]

由于单目设定无法辨识质量，正是这一归一化使能量检查良定义。阈值施加于归一化误差 $tilde(e)_(dot.op) = e_(dot.op) slash tau_(dot.op)$，且
$ Psi_i (k) = "finite" and tilde(e)_("pen",i) <= 1 and tilde(e)_("float",i) <= 1 and tilde(e)_("jump",i) <= 1 , $ <eq:psi>
其中 "finite" 表示所有导出状态均有限且未发生求解器重置；它是唯一来源于求解器的量。$Psi^"kin"$ 把同一检查器施加于回放轨迹，$Psi^"phys"$ 施加于仿真轨迹。

#lemma(7, title: [求解器无关性])[
  若两个后端导出相同的位姿化网格序列与有限性标志，则它们得到相同的 $Psi$ 值；因此 $Psi$ 可不加修改地施加于任何导出网格的方法，包括基线。
]
#proof[
  @eq:epen、@eq:efloat、@eq:ejump 与 @eq:psi 仅是导出网格、共享手部掩码、参考估计与有限性标志的函数。
]

== 有序判决函数 <sec:decision>

令 $"Miss"(i) = union.big_(a in "Reach"(i)) [(cal(K)(a) without bb(K)_(cal(B)^*)) union (cal(U)(a) without bb(U)_(cal(B)^*))]$ 为沿承载路径缺失的能力，$cal(T)_"esc"$ 为已注册高层级接口（@sec:highertier）的 token 集，例如 `continuum_loaded_handover`、`nonplanar_cut`，以及无形变体后端处于活动状态时的 `elastic_solid`。定义 $"esc"(i) = ["Miss"(i) != emptyset and "Miss"(i) subset.eq cal(T)_"esc"]$。

#definition(4, title: [模式判决])[
  对 $i in cal(E)$ 与 $k in [n]$，$M_i (k)$ 为 @tab:decision 中第一个条件成立的行的输出。
]

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (center, left, left),
    toprule,
    [*行*], [*条件（首个匹配）*], [*输出（等级，原因）*],
    midrule,
    [1a], [$not "N1"_i and "esc"(i)$], [`(L0, ESCALATE[Miss(i)])`，附接口载荷],
    [1b], [$not "N1"_i and not "esc"(i)$], [`(L0, OOD)`],
    [2], [$not "N2"_i (k)$], [`(L1, DRIVEN)`],
    [3], [$not "N3"_i (k)$], [`(L0, LOW_GAIN·no_trigger)`],
    [4], [精化器最优假设下 $Psi_i^"phys" (k) = 0$，包括交接事务失败], [`(L0, INFEASIBLE)`],
    [5], [$E_i (k) = emptyset$], [`(L0, UNVERIFIABLE)`],
    [6], [$"obs_ok"_i (k) = bot$], [`(L0, INCONSISTENT)`],
    [7], [$G_i (k)$], [`(L3, ACTIVE)`；其前的交接窗（若有）为 `L2`],
    [8], [其余], [`(L0, LOW_GAIN)`],
    bottomrule,
  ),
  caption: [有序判决函数。`ESCALATE` 与 `OOD` 的区别在于：它携带完整的 `ContinuumHandoverState` 或 `InterfaceSurgeryProtocol` 载荷，并在符合规范的后端注册后自动解除（推论 1）。],
) <tab:decision>

#proposition(2, title: [全性与单值性])[
  对每个输入，$M_i (k)$ 恰取一个值。此外，$"obs_ok"_i (k)$ 只在其有定义（$!= "unk"$）时被读取。
]
#proof[
  按顺序记各行条件为 $C_1, dots, C_8$，其中行 1a 与 1b 合并为 $C_1 = not "N1"_i$，再由布尔量 $"esc"(i)$ 拆分，它把 $C_1$ 划分为两个不相交的情形。行 8 是 $C_1 or dots or C_7$ 的补，因此至少有一行适用（存在性）。输出为使 $C_j$ 为真的最小下标 $j$ 所对应行的输出，它是唯一的（唯一性）。只有行 5 不成立，即 $E_i (k) != emptyset$ 时，才会到达行 6，而按定义这蕴含 $"obs_ok"_i (k) in {top, bot}$。
]

#corollary(2, title: [每次激活都有辩护])[
  $M_i (k) = "L3"$ 蕴含 $"N1"_i and "N2"_i (k) and "N3"_i (k) and Psi_i^"phys" (k) = 1 and E_i (k) != emptyset and "obs_ok"_i (k) = top and G_i (k)$。
]
#proof[
  只有行 1--6 的条件全部为假时才会到达行 7，而行 7 要求 $G_i (k)$。
]

== 与模式解耦的孪生可信度 <sec:twin>

#definition(5, title: [孪生可信度])[
  令 $cal(K)_i = {k : f(i, k) = "autonomous", E_i (k) != emptyset}$。定义 $A_i (k) = "N1"_i and Psi_i^"phys" (k) = 1 and "obs_ok"_i (k) = top$，以及 $A_i = and.big_(k in cal(K)_i) A_i (k)$；当 $cal(K)_i = emptyset$ 时 $A_i = 0$。
]

$A_i$ 不要求 $"N3"$ 或增益门控，因此处于 `L0/LOW_GAIN`（回放足以完成重建）的实体，仍可以是面向反事实查询的可信孪生。反之，只要完全不存在自主证据，就有 $A_i = 0$。重建模式与孪生可信度回答不同的问题，二者分别报告（@sec:eval）。

== 有界择优精化器与 VLM 编译器 <sec:refiner>

#definition(6, title: [常识编译器契约])[
  视觉–语言编译器只输出：(i) PhaseSpec 提案，即带受力、可观测性、支撑与事件类型的区间，每个边界附有来自 $\{$流峰、接触邻近、分裂帧、仅 VLM$\}$ 的边界证据；(ii) 有限假设空间 $cal(H)_i$ 上的先验排序 $p_"VLM"$，该空间由界面类型 $iota$、本构类 $kappa$、所有权与耦合上的离散开关生成。它不能输出几何、位姿、轨迹、碰撞豁免或拓扑标签。提示为与 case 无关的模板。
]

耦合假设只有在证据帧上通过协同运动检验时才被接受：记 $Delta(dot.op)$ 为相对变换 $T_c^(-1) T_e$ 相对其时间均值的偏差，
$ max_(t in E) [ norm(Delta p_(c e) (t)) / ell_e + norm(log Delta R_(c e) (t)) ] <= tau_"co" . $ <eq:comotion>

#algorithm([带物理否决的有界择优精化器])[
  *输入：* IR $cal(G)$、实体–区间 $(i, k)$、假设空间 $cal(H)_i$、先验 $p_"VLM"$、预算 $K <= 3$。 \
  *输出：* 承诺的假设 $h^*$ 及诊断 $bold(d)$。
  + 按 $p_"VLM"$ 降序排列 $cal(H)_i$；令 $h_1, dots, h_K$ 为前 $K$ 个。
  + $h^* <- "none"$；$J^* <- (-infinity, -infinity, -infinity)$。
  + *对* $r = 1, dots, K$ *执行*
    + 经由 $cal(L)_(cal(B)^*)$ lowering $cal(G)[h_r]$，并在完整区间 $I_k$ 上推演。
    + 计算 $J(h_r) = (sum_i Psi_i, - sum_(i, e) tilde(e)_(i, e), log p_"VLM" (h_r))$。
    + *若* $J(h_r) succ_"lex" J^*$ *则* $h^* <- h_r$，$J^* <- J(h_r)$。
    + 把图像帧与 $bold(d)$ 发送给编译器，编译器只能对 $cal(H)_i$ 重新排序或切换开关。
  + *返回* $h^*$ 与 $bold(d) (h^*)$。
] <alg:refiner>

#proposition(4, title: [择优单调性与物理否决])[
  (i) 第 $r$ 次迭代后的承诺得分 $J^*_r$ 关于 $r$ 不减。(ii) 若 $sum_i Psi_i (h) > sum_i Psi_i (h')$，则无论 $p_"VLM"$ 如何，$h'$ 都不会取代 $h$ 被承诺。(iii) 精化器对每个实体–区间至多执行 $K$ 次推演。
]
#proof[
  (i) $J^*$ 只会被词典序严格更大的值替换。(ii) 词典序首先比较 $sum_i Psi_i$；先验是最后一个分量，只能在可容许性相同且归一化误差相同的假设之间打破平局。(iii) 循环遍历 $K$ 个假设。
]

== 单调耦合复检 <sec:recheck>

逐实体判决使用解耦推演；已承诺的混合模式场景则把它们耦合起来。复检只通过降级修复耦合失败。

#algorithm([单调耦合不动点复检])[
  *输入：* 已承诺模式 $M^((0))$。*输出：* 最终模式 $M$。
  + $r <- 0$。
  + *循环*
    + 为 $M^((r))$ 组装混合模式 IR；在 $cal(B)^*$ 上运行一次耦合推演。
    + $cal(V)^((r)) <- {i : exists k, M_i^((r)) (k) = "L3" and (Psi_i (k) = 0 or "obs_ok"_i (k) = bot) "（在耦合推演中）"}$。
    + *若* $cal(V)^((r)) = emptyset$ *则返回* $M^((r))$。
    + $i^* <- argmax_(i in cal(V)^((r))) max_e tilde(e)_(i, e)$，平局按实体标识符打破。
    + 把 $i^*$ 的每个违例 $"L3"$ 区间降级：若 $Psi = 0$ 则降为 `INFEASIBLE`，否则降为 `INCONSISTENT`；撤销相关的 $"L2"$ 交接窗；把 $i^*$ 作为规定碰撞体插入（定义 3）。
    + $r <- r + 1$。
] <alg:recheck>

#proposition(3, title: [单调终止])[
  令 $P^((r)) = abs({(i, k) : M_i^((r)) (k) = "L3"})$。只要 $cal(V)^((r)) != emptyset$，就有 $P^((r+1)) < P^((r))$。因此 @alg:recheck 至多经过 $P^((0)) + 1 <= abs(cal(E)) n + 1$ 次耦合推演即终止，从不提升任何模式，且终止时每个剩余的 $"L3"$ 对在耦合推演中都满足 $Psi = 1$ 与 $"obs_ok" = top$。
]
#proof[
  每次 $cal(V)^((r)) != emptyset$ 的迭代至少把 $i^*$ 的一个 $"L3"$ 对降级为 $"L0"$，且不提升任何对，因此 $P$ 是严格递减的非负整数；此类迭代至多发生 $P^((0))$ 次，另加一次 $cal(V) = emptyset$ 的最终推演。降级只映射 $"L3" arrow.r "L0"$（同时撤销配对的 $"L2"$ 交接窗），因此没有模式上升。终止只在 $cal(V)^((r)) = emptyset$ 时发生，这正是所述性质。最后，由于共有 $abs(cal(E)) n$ 个对，$P^((0)) <= abs(cal(E)) n$。
]

#remark[
  该不动点是确定性的贪心解，不保证是 $"L3"$ 激活的最大可行集；后者是一个组合选择问题，本文不作最优性声明。
]

// ---------------------------------------------------------------------------
= 状态转换算子与高层级接口 <sec:transfer>
// ---------------------------------------------------------------------------

== 射线上交接 $Phi_"bridge"$ <sec:bridge>

对交接窗 $W_k$ 处的实体 $i$，令 $hat(bold(r))_i$ 为 $t_k^(-)$ 时刻 2D 掩码质心的单位反投影方向，并定义标定射线 $bold(p)_i (lambda) = bold(c) + lambda hat(bold(r))_i$。姿态 $R_i$ 固定为其在 $t_k^(-)$ 的估计。令 $Omega_i^0$ 为以姿态 $R_i$ 置于 $bold(c)$ 处的形状，$phi_i^0$ 为其有符号距离，$cal(O)_i$ 为不含载体（即握持 $i$ 的手或工具）的障碍集（环境、已放置实体、规定碰撞体）。间隙函数为
$ g_i (lambda) = min_(j in cal(O)_i) min ( min_(x in partial Omega_i^0) phi_j (x + lambda hat(bold(r))_i), min_(y in partial Omega_j) phi_i^0 (y - lambda hat(bold(r))_i) ) , $ <eq:clearance>
该函数是对称的，因此能检测到完全位于 $Omega_i$ 内部的障碍。可行集为 $Lambda_i = {lambda in [lambda_"min", lambda_"max"] : g_i (lambda) >= m_"clr"}$，其中 $m_"clr" > 0$：从不以接触为目标。

#lemma(8, title: [Lipschitz 间隙])[
  $g_i$ 在 $RR$ 上是 1-Lipschitz 的。若把 $partial Omega$ 替换为间距为 $h$ 的表面采样，则采样函数 $tilde(g)_i$ 也是 1-Lipschitz 的，且满足 $tilde(g)_i - h <= g_i <= tilde(g)_i$。
]
#proof[
  有符号距离函数是 1-Lipschitz 的。由于 $norm(hat(bold(r))_i) = 1$，把每个点平移 $lambda hat(bold(r))_i$ 使每一项的变化至多为 $abs(Delta lambda)$，而 1-Lipschitz 函数的最小值仍是 1-Lipschitz 的。采样是表面的子集，故 $g_i <= tilde(g)_i$；每个表面点到某个采样点的距离不超过 $h$，故 $g_i >= tilde(g)_i - h$。
]

因此，使用 $tilde(g)_i$ 时把 $m_"clr"$ 替换为 $m_"clr" + h$，即可在真实表面上保持保证；下一结果针对 $g_i$ 陈述。

#algorithm([连续射线可行性求解与放置])[
  *输入：* $W_k$ 处按观测权重 $w(o)$ 降序排列的实体；步长下限 $eta > 0$。
  + *按此顺序对每个* 实体 $i$ *执行*
    + $lambda <- lambda_"min"$；$R_i <- emptyset$。
    + *重复*：$s <- g_i (lambda) - m_"clr"$；*若* $s >= 0$ *则* $R_i <- R_i union ([lambda - s, lambda + s] inter [lambda_"min", lambda_"max"])$；*若* $lambda = lambda_"max"$ *则跳出*；$lambda <- min(lambda + max(abs(s), eta), lambda_"max")$。
    + *若* $R_i = emptyset$ *则* 以 `INFEASIBLE` 中止该交接窗事务。
    + 按 @eq:dagger 计算 $lambda_i^dagger$；若 $lambda_i^dagger in R_i$，则令 $lambda_i^* <- lambda_i^dagger$，否则取 $R_i$ 中位于 $lambda_i^dagger$ 两侧最近端点中较优者。
    + 把 $i$ 放置于 $bold(p)_i (lambda_i^*)$，并将其加入其余实体的障碍集。
  + 在所有已放置实体之间逐对验证 $phi >= m_"clr"$；仅对载体对、且至多 `max_clearance_steps` 步启用碰撞豁免。
  + 豁免结束时要求载体对满足 $phi >= m_"clr"$，重新启用全部碰撞，并要求 $Psi = 1$（含 $tilde(e)_"jump" <= 1$）；否则原子地回滚整个交接窗。
] <alg:bridge>

#proposition(5, title: [可靠且 $2 eta$-完备的可行集])[
  @alg:bridge 的步进循环至多计算 $ceil((lambda_"max" - lambda_"min") slash eta) + 1$ 次 $g_i$，并返回有限个闭区间的并 $R_i$，满足
  $ {lambda in [lambda_"min", lambda_"max"] : g_i (lambda) >= m_"clr" + 2 eta} subset.eq R_i subset.eq Lambda_i . $
]
#proof[
  #emph[终止性。] 每个未被截断的步长至少为 $eta$，且最后一次计算位于 $lambda_"max"$。

  #emph[可靠性。] 若 $s = g_i (lambda) - m_"clr" >= 0$ 且 $abs(t) <= s$，由引理 8 得 $g_i (lambda + t) >= g_i (lambda) - abs(t) >= m_"clr"$，因此每个被认证的区间都位于 $Lambda_i$ 内。

  #emph[完备性。] 设 $lambda'$ 满足 $g_i (lambda') >= m_"clr" + 2 eta$，令 $lambda_j$ 为满足 $lambda_j <= lambda'$ 的最后一个计算点，并记 $d = lambda' - lambda_j >= 0$、$s_j = g_i (lambda_j) - m_"clr"$。由引理 8 得 $s_j >= 2 eta - d$。若 $s_j >= d$，则 $lambda' in [lambda_j - s_j, lambda_j + s_j]$，已被认证。否则 $s_j < d$，且由于 $lambda_j$ 是不超过 $lambda'$ 的最后一个计算点，实际步长 $lambda_(j+1) - lambda_j$ 大于 $d$；而步长至多为 $max(abs(s_j), eta)$。若 $s_j >= eta$，则步长至多为 $s_j < d$，矛盾。若 $s_j < 0$，则 $d >= 2 eta + abs(s_j) > max(abs(s_j), eta)$，同样矛盾。因此 $0 <= s_j < eta$，步长至多为 $eta$，且 $0 < lambda_(j+1) - lambda' < eta$。于是 $s_(j+1) >= 2 eta - (lambda_(j+1) - lambda') > eta > lambda_(j+1) - lambda'$，故 $lambda' in [lambda_(j+1) - s_(j+1), lambda_(j+1)]$，已被认证。
]

*目标函数。* 令 $hat(lambda)_i$ 为度量深度估计器给出的深度，$sigma_i = sigma_0 slash max(w(o_i), epsilon)$ 为其按可观测性加权的不确定度，$epsilon_i (lambda) = Delta E_i (lambda) slash (m_i g ell_i)$ 为相对参考状态的归一化能量残差。在 v1 中，释放速度由拟合帧在度量空间中估计，并在射线求解期间保持固定，因此 $lambda$ 只通过高度 $z(lambda) = c_z + lambda hat(r)_(i,z)$ 加上一个固定的质心偏移进入 $Delta E_i$，且 $epsilon_i (lambda) = a_i lambda + b_i$，其中 $a_i = hat(r)_(i,z) slash ell_i$。目标函数为
$ J_i (lambda) = (lambda - hat(lambda)_i)^2 / sigma_i^2 + w_E [ max(0, abs(a_i lambda + b_i) - tau_E) ]^2 . $ <eq:bridgeobj>

#proposition(6, title: [闭合形式的精度加权最优解])[
  令 $S_E = {lambda : abs(a_i lambda + b_i) <= tau_E}$。(i) $J_i$ 严格凸、强制且 $C^1$，具有唯一的无约束极小点 $lambda_i^dagger$。(ii) 若 $a_i = 0$，则 $lambda_i^dagger = hat(lambda)_i$。否则，记 $lambda_i^E$ 为 $hat(lambda)_i$ 在区间 $S_E$ 上的投影，
  $ lambda_i^dagger = (sigma_i^(-2) hat(lambda)_i + w_E a_i^2 lambda_i^E) / (sigma_i^(-2) + w_E a_i^2) . $ <eq:dagger>
  (iii) $J_i$ 在 $R_i$ 上的极小点：若 $lambda_i^dagger in R_i$ 则为 $lambda_i^dagger$；否则为 $R_i$ 中低于 $lambda_i^dagger$ 的最大点与高于它的最小点（取其中存在者）中较优的一个。
]
#proof[
  (i) 第一项严格凸且强制。映射 $lambda |-> max(0, abs(a_i lambda + b_i) - tau_E)$ 凸且非负，非负凸函数的平方仍是凸的；平方铰链是 $C^1$ 的。(ii) 若 $a_i = 0$，罚项为常数，极小点为 $hat(lambda)_i$。设 $a_i != 0$。若 $hat(lambda)_i in S_E$，则 $J_i (hat(lambda)_i) = 0$ 最小，且由于 $lambda_i^E = hat(lambda)_i$，@eq:dagger 返回 $hat(lambda)_i$。若 $a_i hat(lambda)_i + b_i > tau_E$，则 $lambda_i^E = (tau_E - b_i) slash a_i$，在 $lambda_i^E$ 与 $hat(lambda)_i$ 之间的线段上仿射残差满足 $a_i lambda + b_i >= tau_E$，因此在该线段上 $J_i (lambda) = (lambda - hat(lambda)_i)^2 slash sigma_i^2 + w_E a_i^2 (lambda - lambda_i^E)^2$。其驻点即精度加权平均 @eq:dagger，且位于该线段上。可微凸函数的驻点是其全局极小点。情形 $a_i hat(lambda)_i + b_i < -tau_E$ 对称，此时 $lambda_i^E = (-tau_E - b_i) slash a_i$。(iii) 一元凸函数在 $(-infinity, lambda_i^dagger]$ 上不增、在 $[lambda_i^dagger, infinity)$ 上不减，因此在闭集上的最小值在 $lambda_i^dagger$ 或其两侧最近的可行点处取得。
]

该最优解按精度比例融合深度估计与能量一致深度。若改为让释放速度随深度缩放，则 $epsilon_i$ 成为 $lambda$ 的二次函数，在 $R_i$ 每个区间上的一维极小化化归为求一个三次方程的实根；命题 5 的保证不受影响。

#lemma(9, title: [顺序放置])[
  若实体 $i_1, dots, i_m$ 按顺序放置，且每个 $lambda_(i_r)^* in R_(i_r)$ 都在以 $i_1, dots, i_(r-1)$ 为障碍的条件下计算，则在 $t_k^(+)$ 时刻每个非载体对都满足 $phi >= m_"clr"$。
]
#proof[
  对 $r$ 归纳：命题 5 给出 $g_(i_r) (lambda_(i_r)^*) >= m_"clr"$，针对所有先前实体与环境成立，而后续放置把 $i_r$ 视为障碍。载体对被排除在 $cal(O)_i$ 之外，并在豁免结束时检查。
]

#corollary(3, title: [已提交交接的保证])[
  若一个交接窗事务提交，则 (a) 每个已放置实体都精确位于其标定射线上，$norm(bold(p)_i - bold(c) - lambda_i^* hat(bold(r))_i) = 0$；(b) 豁免结束后每一对的间隙至少为 $m_"clr"$，且豁免仅限于载体对、持续不超过 `max_clearance_steps`；(c) 每个实体满足 $e_("jump",i) <= tau_"jump"$，由引理 6，这是归一化能量跳变的一个与质量无关的界。
]
#proof[
  (a) 由放置的构造成立。(b) 由引理 9 与豁免结束时的检查推出。(c) 是提交所要求的 $Psi$ 条件。
]

碰撞豁免是 $Phi_"bridge"$ 内部的定时机制；任何 IR 字段与编译器输出都不能请求它。结合 $m_"clr" > 0$ 与对射线的限制，这排除了强制接触、离开射线的位移、人为穿透与轨迹锁定。

== 平面分裂手术 <sec:fission>

逆向估计与前向手术保持分离。在 v1 中，分离平面 $hat(Sigma) = {x : hat(n)^top x = hat(d)}$ 拟合为 $tau_"ev"$ 之后两个子体反投影点集的最大间隔分离面。前向手术取母体坐标系下的水密母体网格 $Omega_0$，令 $Omega^(+) = Omega_0 inter H^(+)$、$Omega^(-) = Omega_0 inter H^(-)$，其中闭半空间 $H^(plus.minus) = {x : plus.minus (hat(n)^top x - hat(d)) >= 0}$，并在 $hat(Sigma)$ 上封盖。令 $cal(N) = {x : abs(hat(n)^top x - hat(d)) <= epsilon}$。

#definition(7, title: [刚体速度继承])[
  设母体质量为 $m_0$，质心为 $c_0$，线速度与角速度为 $v_0$、$omega_0$，惯性张量为 $I_0^((c_0))$。子体 $j in {+, -}$ 的质量为 $m_j$，质心为 $c_j$，偏移为 $r_j = c_j - c_0$，初速度为 $v_j = v_0 + omega_0 times r_j$、$omega_j = omega_0$。
]

#proposition(1, title: [远场不变性与精确守恒])[
  设密度 $rho$ 均匀。则
  + $(Omega^(+) without cal(N)) union.sq (Omega^(-) without cal(N)) = Omega_0 without cal(N)$；
  + $m_(+) + m_(-) = m_0$ 且 $m_(+) c_(+) + m_(-) c_(-) = m_0 c_0$；
  + 在定义 7 下，线动量、关于 $c_0$ 的角动量与动能在 $tau_"ev"$ 处守恒。
]
#proof[
  #emph[(1)] $H^(+) union H^(-) = RR^3$ 且 $H^(+) inter H^(-) = hat(Sigma) subset cal(N)$，因此去除 $cal(N)$ 后两块不相交，且其并为 $Omega_0 without cal(N)$。封盖位于 $hat(Sigma) subset cal(N)$ 内。

  #emph[(2)] 两块只在 $hat(Sigma) inter Omega_0$ 上重叠，该集合 Lebesgue 测度为零，因此积分可加：$m_(+) + m_(-) = integral_(Omega_0) rho dif x = m_0$，且 $sum_j m_j c_j = sum_j integral_(Omega^(j)) rho x dif x = integral_(Omega_0) rho x dif x = m_0 c_0$。因此 $sum_j m_j r_j = sum_j m_j c_j - m_0 c_0 = 0$。

  #emph[(3a) 线动量。] $sum_j m_j v_j = m_0 v_0 + omega_0 times sum_j m_j r_j = m_0 v_0$。

  #emph[平行轴定理。] 对质量为 $m$、质心为 $c$ 的物体 $Omega$，记 $I^((o)) = integral_(Omega) rho (norm(x - o)^2 bold(E)_3 - (x - o)(x - o)^top) dif x$，其中 $bold(E)_3$ 为单位阵。令 $y = x - c_j$，则 $x - c_0 = y + r_j$。展开 $norm(y + r_j)^2 = norm(y)^2 + 2 y^top r_j + norm(r_j)^2$ 与 $(y + r_j)(y + r_j)^top = y y^top + y r_j^top + r_j y^top + r_j r_j^top$，并利用 $integral_(Omega^(j)) rho y dif x = 0$（$c_j$ 的定义），所有交叉项消失，得
  $ I_j^((c_0)) = I_j^((c_j)) + m_j (norm(r_j)^2 bold(E)_3 - r_j r_j^top) . $ <eq:pat>

  #emph[(3b) 角动量。] 子体 $j$ 关于 $c_0$ 的角动量等于其轨道部分加上绕自身质心的自旋，$L_j = m_j r_j times v_j + I_j^((c_j)) omega_0$。利用 $r_j times (omega_0 times r_j) = (norm(r_j)^2 bold(E)_3 - r_j r_j^top) omega_0$，
  $ sum_j L_j = (sum_j m_j r_j) times v_0 + sum_j [I_j^((c_j)) + m_j (norm(r_j)^2 bold(E)_3 - r_j r_j^top)] omega_0 = sum_j I_j^((c_0)) omega_0 = I_0^((c_0)) omega_0 , $
  其中用到 $sum_j m_j r_j = 0$、@eq:pat 以及惯性积分在划分上的可加性。

  #emph[(3c) 动能。] $T_j = 1/2 m_j norm(v_0 + omega_0 times r_j)^2 + 1/2 omega_0^top I_j^((c_j)) omega_0$。求和时交叉项 $v_0 dot.op (omega_0 times sum_j m_j r_j)$ 消失，且 $norm(omega_0 times r_j)^2 = omega_0^top (norm(r_j)^2 bold(E)_3 - r_j r_j^top) omega_0$，故 $sum_j T_j = 1/2 m_0 norm(v_0)^2 + 1/2 omega_0^top sum_j I_j^((c_0)) omega_0 = T_0$。

  最后，工具力有界，因此其在零时长事件上的冲量为零：$tau_"ev"$ 处无外冲量作用。
]

子体在 $tau_"ev"$ 之前不存在（WF3），其物质属于母体，因此在 $tau_"ev"$ 之前继承母体轨迹是物理事实，而非轨迹锁定。$tau_"ev"$ 之后，没有自身观测的子体满足 $E = emptyset$，判为 `UNVERIFIABLE`。体积一致性检查 $abs(V_(+) + V_(-) - V_"children"^"lift") slash V_0 <= tau_V$ 仅用于诊断。

== 高层级升级层：连续体交接与界面手术 <sec:highertier>

带载荷的弹性释放（例如被按压的毛绒玩具或手撤离后回弹的弹簧）与非平面切割（例如削梨皮）并不在域外。它们构成一个高层级升级层，其接口从一开始就被完整定义。后端只有在通过定义 10 的规范符合性测试后，才声明相应 token。在此之前，@tab:decision 的行 1a 输出携带完整载荷的 `ESCALATE`，而推论 1 保证注册符合规范的后端即可在不改动 IR 的前提下解除升级。

=== `ContinuumHandoverState` <sec:continuum>

我们以所有有限元或基于顶点的后端共享的半离散形式陈述该接口。令 $X in RR^(3N)$ 为静息构型，$u$ 为节点位移，$bold(M) = rho tilde(bold(M))$ 为质量矩阵，其中 $tilde(bold(M))$ 只依赖几何，$f_"int" (u)$ 为内部弹性力，其储能为 $U(u)$，$f_c (t)$ 为接触力。

#definition(8, title: [`ContinuumHandoverState`])[
  交接窗 $W_k$ 处的连续体交接状态是一个元组 $(X, u, dot(u), sigma_0, Gamma_c, t_c, theta)$，由以下部分组成：静息构型 $X$；$t_k^(-)$ 时刻的节点位移 $u$ 与速度 $dot(u)$；预应力 $sigma_0$；活动接触片 $Gamma_c$ 及其面力 $t_c$；比本构参数 $theta = (E slash rho, nu)$ 或其超弹性对应量。它必须满足：
  - (C1) #emph[运动学相容]：变形后的可见表面 $X + u$ 在 $tau_"shape"$ 内与观测表面吻合；
  - (C2) #emph[$t_k^(-)$ 时刻的准静态平衡]：在 $Omega$ 内 $nabla dot.op sigma_0 + rho bold(g) = 0$，在 $Gamma_c$ 上 $sigma_0 n = t_c$，在自由边界上 $sigma_0 n = 0$；
  - (C3) #emph[本构一致]：$sigma_0 = hat(sigma)(F(u); theta) + sigma_"res"$，其中 $sigma_"res"$ 为无法由 $u$ 导出的残余应力；
  - (C4) #emph[速度一致]：$dot(u)$ 在被跟踪表面点上的限制与观测到的表面速度吻合。
  刚体情形为 $u = R X + p - X$ 且 $sigma_0 = 0$；无载荷连续体情形另外要求 $[t_k - Delta, t_k]$ 内无驱动接触、轮廓 IoU 至少为 $tau_"shape"$，且 $sigma_0 = 0$。若无载荷前提不成立，则 `continuum_loaded_handover` 进入 $cal(U)(e)$；若需要 $sigma_"res" != 0$，则 `residual_prestress` 也进入其中。
]

*由单目视频填充。* 静息构型 $X$ 由加载接触之前的帧提升得到；静息状态与加载状态之间的表面对应来自点轨迹；内部位移来自弹性静力延拓，即在观测表面与接触片上的 Dirichlet 数据约束下极小化储能。命题 8 与命题 9 表明，该过程能辨识动力学所依赖的除 $(E slash rho, nu)$ 之外的一切；后者以与 @sec:gain 相同的分块交叉验证在回弹帧上标定。

#proposition(7, title: [释放连续性])[
  设 $bold(M) dot.double(u) = f_"int" (u) + bold(M) bold(g) + f_c (t)$，其中 $f_"int"$ 连续、$f_c$ 有界，且接触在 $t_k$ 释放。则 $u$ 与 $dot(u)$ 在 $t_k$ 处连续，只有 $dot.double(u)$ 发生跳变（跳变量为 $-bold(M)^(-1) f_c (t_k^(-))$），且机械能 $cal(E) = 1/2 dot(u)^top bold(M) dot(u) + U(u) - bold(g)^top bold(M) u$ 在 $t_k$ 处连续。因此回弹能量预算仅由交接状态决定。
]
#proof[
  在 $[t_k - epsilon, t_k + epsilon]$ 上对运动方程积分，得 $bold(M) (dot(u)(t_k + epsilon) - dot(u)(t_k - epsilon)) = integral (f_"int" + bold(M) bold(g) + f_c) dif t = O(epsilon)$，因为每一项在 $t_k$ 的某邻域内有界（轨迹有界且 $f_"int"$ 连续）。令 $epsilon -> 0$ 得 $dot(u)$ 连续，再积分得 $u$ 连续。加速度跳变可直接由运动方程读出。$cal(E)$ 是 $(u, dot(u))$ 的连续函数，因此在 $t_k$ 处连续。
]

因此，只需在交接前后的能量中都加上归一化储能 $U(u) slash (m g ell)$，能量跳变检查 @eq:ejump 即可推广到连续体。

#proposition(8, title: [比刚度不变性])[
  设 $f_"int" = E tilde(f)_"int" (u; nu)$，并设与规定碰撞体之间的接触力由按质量缩放的模型（互补冲量，或按质量归一化的罚力）配合 Coulomb 摩擦计算。则对所有 $s > 0$，轨迹在 $(E, rho) |-> (s E, s rho)$ 下不变，且只通过 $E slash rho$、$nu$、摩擦与恢复系数依赖于材料。对密度与刚度按同一 $s$ 缩放的多个物体，结论同样成立。
]
#proof[
  以 $rho$ 除运动方程，得 $tilde(bold(M)) dot.double(u) = (E slash rho) tilde(f)_"int" (u; nu) + tilde(bold(M)) bold(g) + f_c slash rho$。对按质量缩放的接触模型，接触力求解的问题其数据随 $bold(M)$ 线性缩放，故 $f_c slash rho$ 不变；Coulomb 锥关于法向力是一次齐次的，因而被保持。缩放后的方程只含不变量。对多个物体，公共因子 $s$ 在每个两两接触问题中相消。
]

#proposition(9, title: [位移延拓与杨氏模量无关])[
  对 Poisson 比 $nu in (-1, 1 slash 2)$ 的均匀各向同性线弹性体，在测度为正的边界部分上给定 Dirichlet 数据时，极小化储能的位移与 $E > 0$ 无关，所得预应力随 $E$ 线性缩放。单位质量储能为 $(E slash rho) Q_nu (u) slash "Vol"$。
]
#proof[
  取 Lamé 参数 $mu = E slash (2(1 + nu))$ 与 $lambda_L = E nu slash ((1 + nu)(1 - 2 nu))$，储能为 $U(u) = integral_Omega (mu epsilon : epsilon + lambda_L / 2 (tr epsilon)^2) dif X = E Q_nu (u)$，其中 $Q_nu (u) = integral_Omega ( (epsilon : epsilon) / (2(1 + nu)) + (nu (tr epsilon)^2) / (2(1 + nu)(1 - 2 nu)) ) dif X$。因子 $E > 0$ 不改变在由 Dirichlet 数据确定的仿射空间上的极小点。由 Korn 不等式，$Q_nu$ 在所述 $nu$ 范围内强制，故极小点唯一。应力 $hat(sigma) = 2 mu epsilon + lambda_L (tr epsilon) bold(E)_3$ 关于 $E$ 线性，以 $m = rho "Vol"$ 除 $U$ 即得所述表达式。对能量密度为 $mu tilde(psi)(F; nu)$ 的超弹性模型，同样的缩放论证适用。
]

命题 8 与命题 9 共同使该接口在单目可辨识性下适定：几何在 $nu$ 的选择之外确定 $u$，而动力学只通过 $E slash rho$ 依赖刚度与密度。这与 @eq:ejump 的质量无关归一化相吻合。

=== `InterfaceSurgeryProtocol` <sec:surgery>

#definition(9, title: [`InterfaceSurgeryProtocol`])[
  界面手术请求是一个元组 $(e_0, tau_"ev", psi, c_"coh", "inherit", "tool")$，由以下部分组成：母体实体 $e_0$ 与事件时刻；以有符号距离 $psi$（平面或非平面）的零水平集给出的分离曲面 $Sigma = {psi = 0}$，其分块为 $Omega^(plus.minus) = Omega_0 inter {plus.minus psi >= 0}$，邻域为 $cal(N) = {abs(psi) <= epsilon}$；内聚律 $c_"coh"$，即瞬时分离，或具有面力–分离势 $G(delta)$ 与断裂能 $G_c$ 的内聚区；继承规则，它把母体的位移场、速度场与预应力场限制到每一块上；以及 $[tau_"on", tau_"ev"]$ 上的工具边界条件，在此期间母体为 `tool_mediated`，因而受驱。削皮把 $Omega^(-)$ 实例化为薄层 $\{x in Omega_0 : "dist"(x, partial Omega_0) <= h(x)\}$，其侧向边界为被跟踪的削皮边界曲线。
]

#theorem(1, title: [任意可测划分下的守恒与能量预算])[
  设母体具有密度 $rho$、速度场 $v(x)$ 与应力场 $sigma_0 (x)$，且 $psi$ 可测。在继承规则下：
  + $(Omega^(+) without cal(N)) union.sq (Omega^(-) without cal(N)) = Omega_0 without cal(N)$；
  + 质量、线动量、关于任意点的角动量、动能与弹性储能在 $tau_"ev"$ 前后相等；
  + 对 $t > tau_"ev"$，$dif / (dif t) (cal(E)_"mech" + D_"coh" + D_"visc") = P_"ext"$，其中 $D_"coh" (t) = integral_Sigma G(delta(x, t)) dif A$ 对内聚区满足 $D_"coh" <= G_c abs(Sigma)$，对瞬时分离满足 $D_"coh" equiv 0$；
  + 对刚性母体与平面 $psi$，继承场化归为定义 7，第 1--2 项化归为命题 1。
]
#proof[
  #emph[(1)] 与命题 1 相同，其中 $Sigma subset cal(N)$ 且 $\{psi >= 0\} union \{psi <= 0\} = RR^3$。

  #emph[(2)] 两块只在 $Sigma inter Omega_0$ 上重叠；设该集合测度为零，这对非退化有符号距离的任意水平集都成立。质量、动量 $integral rho v$、角动量 $integral rho (x - o) times v$、动能 $integral 1/2 rho norm(v)^2$ 与储能 $integral W(epsilon)$ 都是逐点限制而不改变的场的积分，因此在划分上可加。

  #emph[(3)] 以 $v$ 乘动量平衡方程并在 $Omega^(+) union Omega^(-)$ 上积分。体积项给出 $dif (K + U) slash dif t$ 加上黏性耗散与外力功率。新界面贡献 $-integral_Sigma t dot.op [[dot(u)]] dif A$，其中 $[[dot(u)]]$ 为跨越 $Sigma$ 的速度跳跃，由内聚势的定义（$t = partial G slash partial delta$），它等于 $-dif D_"coh" slash dif t$。界 $D_"coh" <= G_c abs(Sigma)$ 成立，因为 $G(delta) <= G_c$。对瞬时分离，界面无面力，不作贡献。

  #emph[(4)] 刚体速度场限制到子体上仍是刚体的，其在 $c_j$ 处的速度为 $v_0 + omega_0 times (c_j - c_0)$，角速度为 $omega_0$，即定义 7。
]

在 $tau_"ev"^(+)$ 时刻，新边界无面力，而继承的应力一般不为零，因此状态离开平衡。第 3 项使由此释放的储能成为可审计的预算，而非不受约束的求解器伪影。

#definition(10, title: [能力规范符合性])[
  后端只有在声明容差内通过以下测试后，才可声明 $cal(T)_"esc"$ 中的 token：(T1) 精确的状态往返（接口载荷先导入、再导出）；(T2) 释放连续性，$abs(cal(E)(t_k^(+)) - cal(E)(t_k^(-))) <= epsilon_E cal(E)_"ref"$（命题 7）；(T3) 自由飞行中的动量漂移；对手术类 token 另需 (T4)：在 $tau_"ev"$ 处以相对精度 $10^(-9)$ 满足定理 1 第 2 项的积分，并在其后满足第 3 项的能量预算。
]

Newton 的 VBD 求解器把顶点位置与速度和静息构型分开保存，因此状态中的超弹性部分（$sigma_0 = hat(sigma)(F(u))$）原则上可以表示。我们将其指定为 `continuum_loaded_handover` 的首个目标，并仅在通过规范符合性测试后声明该 token。一般残余应力（$sigma_"res" != 0$）与非平面手术是连续体 FEM 或 MPM 层的目标。由单目视频逆向估计非平面 $Sigma$ 仍是开放问题；本协议规定了任何此类估计器必须交付的内容。

// ---------------------------------------------------------------------------
= 防投机评测协议与多后端验证 <sec:eval>
// ---------------------------------------------------------------------------

== 评分 <sec:scores>

*几何。* $S_"geo"$ 为数据集上可用分量的均值：留出视角掩码 IoU $"IoU"_"eval"$；归一化掩码 SSIM $tilde("SSIM") = (1 + "SSIM"_"mask") slash 2 in [0, 1]$；以及 3D F-score $F_"3D"$，阈值为真值第 0 帧包围盒对角线的 5%（10% 作为次要指标报告），在仅由第 0 帧拟合的 Sim(3) 对齐之后计算。记预测点集为 $hat(cal(P))$、真值为 $cal(P)^"gt"$，
$ P = 1 / abs(hat(cal(P))) sum_(x in hat(cal(P))) bb(1) [d(x, cal(P)^"gt") <= theta], quad R = 1 / abs(cal(P)^"gt") sum_(y in cal(P)^"gt") bb(1) [d(y, hat(cal(P))) <= theta], quad F_"3D" = (2 P R) / (P + R) . $ <eq:f3d>

*物理。* $S_"phys" = bb(1) ["finite"] exp(-(tilde(e)_"pen" + tilde(e)_"float" + tilde(e)_"jump"))$，由同一个 $Psi$ 检查器（引理 7）在每个方法的导出网格上、以共享的手部掩码计算。

*反事实。* $S_"cf"$ 只对 $A_i = 1$ 的实体计算，其余记为 N/A。在真实数据上，我们采用三个解析探针，仿照 GaussianBench [10] 给出 PASS / FAIL / NA / INVALID 结果：(a) 移除支撑后，$norm(a - bold(g)) <= epsilon_a$；(b) 零扰动下，实体在 $T_"probe"$ 内保持静止；(c) 施加冲量 $J$ 后，模型自身的动量变化满足 $norm(m Delta v - J) <= epsilon_J norm(J)$ 且无穿透。探针 (c) 检验内部一致性，而非绝对质量。真实数据得分为 $\#"PASS" slash (\#"PASS" + \#"FAIL" + \#"INVALID")$。在合成数据上，对真值干预（移除支撑、冲量、质量加倍、改变摩擦）下的归一化轨迹误差，$S_"cf" = exp(-"err" slash tau_"cf")$。

*复合分。*
$ S_"recon" = 100 sqrt(S_"geo" S_"phys"), quad S_"twin" = 100 (S_"geo" S_"phys" S_"cf")^(1 slash 3) . $ <eq:composite>
$S_"recon"$ 对每个方法与实体报告，`L0` 与 `L1` 实体以其回放轨迹评分。$S_"twin"$ 只对可执行方法报告，不可执行基线记为“--”，并同时报告覆盖率 $C$ 与 AURC。我们不使用覆盖率与质量的乘积，因为它混淆了二者。

*风险–覆盖。* 令 $u = (i, k)$ 取遍数据集中的 $N$ 个实体–区间单元。选择性方法在 $A_i = 1$ 时对单元承诺孪生，置信度为 $kappa_u = hat(Delta)_u - z_alpha hat("SE")_u$（平局按 $Psi$ 余量 $1 - max tilde(e)$ 打破）。按 $kappa_u$ 降序排列单元，覆盖率 $n slash N$ 处的风险为 $r(n slash N) = 1/n sum_(m <= n) (1 - S_"cf" (u_((m))))$，且
$ "AURC" = 1 / N sum_(n = 1)^N r(n slash N) . $ <eq:aurc>
没有置信度得分的方法只贡献单一工作点 $(C, r(C))$，比较在相同覆盖率下进行 [14]。

#remark(title: [防投机性质])[
  (P1) 任一轴为零时乘性复合分即为零，因此视觉质量无法掩盖物理违例。(P2) N/A 语义防止不可执行基线得到 $S_"twin" = 0$，从而关于孪生质量的假设不会因构造而成立。(P3) 弃权若要提高 $S_"twin"$ 就必然降低 $C$，AURC 揭示这一权衡。(P4) 所有方法都由同一个与求解器无关的 $Psi$ 与同一个手部检测器检查。(P5) 阈值只在合成校准子集上标定。(P6) 不对观测视频之外的预测评分，因为这会把物理保真度与对未观测人类意图的预测混为一谈；@sec:gain 的掩去帧只在门控内部使用。
]

== 数据集与分层 <sec:datasets>

#figure(
  {
    set text(size: 8.5pt)
    table(
      columns: (1.2fr, 1.3fr, 1.5fr, 1.6fr),
      align: left + horizon,
      toprule,
      [*数据集*], [*输入 / 参考*], [*$S_"geo"$ 分量*], [*作用*],
      midrule,
      [MVOIK-4D `with_gt`，全部 30 个 case], [单目 RGBA；留出视角 `eval_0..3`；GT 点云], [$"IoU"_"eval"$、$tilde("SSIM")$、$F_"3D"$], [主基准：全部 30 个的汇总加上预先声明的困难样本分层；oracle alpha 与预测掩码的消融],
      [DexYCB [20]], [RGB；由 GT 位姿与 YCB 网格渲染的留出相机], [$"IoU"_"eval"$、$tilde("SSIM")$、$F_"3D"$], [外部泛化，以受驱为主],
      [HOI4D [21]], [第一人称 RGB], [视角指标 N/A；由位姿与网格计算 $F_"3D"$], [外部泛化；逐帧相机位姿的可得性是已声明的风险],
      [PhysTwin [5]], [RGB-D，三视角], [两个留出视角；$F_"3D"$ 部分可用], [形变体：`ESCALATE` 与带载荷交接激活的正确性],
      [跨模拟器合成集], [由不同于方法所用引擎生成 GT 并渲染的场景], [全部], [$S_"cf"$ 真值；用于阈值的不相交校准子集],
      bottomrule,
    )
  },
  caption: [评测数据集。所有 MVOIK-4D 结果均在带真值的全部 30 个 case 上计算。],
) <tab:datasets>

*困难样本分层。* 在任何运行之前，从 30 个 MVOIK-4D case 中依据标注（而非方法输出）固定一个分层 $cal(H) subset$，它是以下各类的并：(a) 抓取释放后深度歧义摆放下的自由飞行；(b) 标注为 `enclosed_unobserved` 的区间；(c) 分裂事件；(d) 空心包含；(e) 带载荷连续体回弹。每张表都并列报告全部 30 个的汇总与 $cal(H)$ 的汇总，另有逐 case 表列出每个 case。系统开发期间检查过的 case 在逐 case 表中加以标注。开发过程中，增益集中在这样的 case 上：深度误差使回放悬浮，而物理使物体落定于其支撑上，这在输入视角的投影中不可见；这一观察促成了分层 (a) 与 @eq:gate 的可容许性分支，不作为报告结果。

*跨模拟器真值。* 合成真值从不由执行方法的后端产生。当方法在 MuJoCo 上运行时，真值来自 Newton（刚体场景用 MuJoCo Warp，形变体用 VBD），反之亦然；两个方向都报告。这消除了同模拟器偏差，否则该偏差会偏袒方法自身的接触模型。

*统计。* 我们报告按 case 配对的 bootstrap 95% 置信区间（10,000 次重采样），以及在 30 个 case 上带 Holm 多重比较校正的配对 Wilcoxon 符号秩检验。分母预先固定：失败的运行计为归因于环境或方法的失败，从不被静默丢弃。

== 基线、消融与后端验证 <sec:baselines>

#figure(
  {
    set text(size: 8.5pt)
    table(
      columns: (1.6fr, 1fr, 2.4fr),
      align: left + horizon,
      toprule,
      [*方法*], [*评分*], [*说明*],
      midrule,
      [OVOW [9]], [$S_"recon"$], [运动学；$S_"twin"$ 记“--”],
      [OVOW + 无条件刚体], [$S_"recon"$、$S_"twin"$], [对每个实体做刚体仿真],
      [Harness4D [1]], [视可得情况], [若协议兼容则引用，否则在代码可得时复现],
      [Support2Sim [8] 初始化 + 无条件刚体], [$S_"recon"$、$S_"twin"$], [组件基线],
      [`always_rigid`], [$S_"recon"$、$S_"twin"$], [本文流水线去掉选择],
      [`always_L1`], [$S_"recon"$], [本文流水线，处处回放],
      [本文（MuJoCo / Newton）], [全部], [同一 IR 分别 lowering 到两个后端],
      bottomrule,
    )
  },
  caption: [比较集。本文不报告数值。],
) <tab:baselines>

#figure(
  {
    set text(size: 8.5pt)
    table(
      columns: (1.8fr, 2fr),
      align: left + horizon,
      toprule,
      [*移除或改变的组件*], [*预期退化*],
      midrule,
      [$Phi_"bridge"$（直接注入观测状态）], [$e_"jump"$、$S_"phys"$],
      [空心假设竞争], [容器类 $e_"pen"$、$S_"geo"$],
      [增益门控 / $"N3"$ / 可容许性分支（各自单独）], [AURC、过度激活率],
      [单调耦合复检], [耦合失稳率],
      [PhaseSpec 先验（仅释放帧）], [以帧计的边界误差],
      [所有权 IR vs. 扁平实体表 vs. 单标签 regime], [复合场景 $S_"recon"$],
      [精化器预算 $K in {0, 1, 2, 3}$；编译器规模；无编译器], [证伪曲线；编译器增量],
      [oracle alpha vs. 预测掩码], [对 RGBA 输入的依赖],
      bottomrule,
    )
  },
  caption: [机制与表示消融；在不改变编译器的情形下于冻结的 IR 缓存上运行。],
) <tab:ablations>

*预注册证伪。* 若在 30 个 MVOIK-4D case 上，本文方法在 $S_"recon"$ 上不超过 `always_L1`，且在相同覆盖率下风险不低于 `always_rigid`，则 C1 的实证部分被证伪，贡献收窄为 C2 与 C3。

*多后端验证。* 由于 lowering 与引擎无关（@sec:lowering），同一 IR 在 MuJoCo 与 Newton 上执行，二者之间的轨迹差异逐实体报告，作为求解器敏感性诊断。它不用作门控，从而保持门控与求解器无关。Newton 的 GPU 批处理使门控的开销可以承受：一个实体–区间至多需要 $B times 9 times K$ 次逐折推演（例如 $5 times 9 times 3 = 135$），它们作为单个批次运行。

// ---------------------------------------------------------------------------
= 逻辑闭合不变量与如实范围 <sec:scope>
// ---------------------------------------------------------------------------

#figure(
  {
    set text(size: 8.3pt)
    set par(justify: false)
    table(
      columns: (1.25fr, 1.9fr, 1fr, 1.6fr),
      align: left + horizon,
      toprule,
      [*不变量*], [*机制*], [*论证*], [*自动检查*],
      midrule,
      [无绕过物理的接触拟合], [只沿射线移动；$m_"clr" > 0$；内部定时豁免；耦合只经协同运动检验 @eq:comotion], [命题 5、推论 3], [性质测试 $norm(bold(p) - bold(c) - lambda hat(bold(r))) = 0$；schema 测试：编译器契约中无豁免],
      [Lowering 隔离], [$cal(K)$、$cal(U)$ 检查；求解器逻辑位于 $cal(L)_cal(B)$ 之下；$Psi$ 读取导出网格], [引理 3、7], [包间导入边界约束],
      [承载式弃权], [$"supp"$ 为 $"LB"$ 上的最大不动点], [引理 1、2], [fixture：被触碰物体保持活动，盛满的容器弃权],
      [干净升级], [能力单调性；带类型的 `ESCALATE` 载荷], [引理 4、推论 1], [注册模拟的合规后端可解除升级，且从不移除支撑],
      [非循环性], [折间不相交的拟合与评分；独立评测数据；不相交校准子集], [引理 5], [来源审计：帧 ID 交集为空],
      [判决良定义], [首个匹配加兜底项；三态顺序], [命题 2], [穷举布尔组合],
      [终止性], [势函数 $P$], [命题 3], [链式失稳 fixture：推演次数 $<= P^((0)) + 1$],
      [分裂守恒], [带刚体继承的平面手术], [命题 1、定理 1], [$abs(Delta m)$、$norm(Delta bold(p))$、$norm(Delta bold(L))$、$abs(Delta T) < 10^(-9)$],
      [三态证据], [$E = emptyset => "UNVERIFIABLE"$], [定义 4，行 5], [`enclosed_unobserved` 不能直接到达 `L3`],
      [量纲一致性], [无量纲的 $macron(ell)$、$tilde(e)$；与质量无关的 $e_"jump"$], [引理 6], [单位缩放测试],
      [连续体交接], [状态连续性；比刚度], [命题 7--9], [规范符合性测试 T1--T3],
      [无提示泄漏], [与 case 无关的模板；禁用词表], [定义 6], [禁用词扫描；留出类别消融],
      bottomrule,
    )
  },
  caption: [逻辑闭合：每个不变量、其机制、确立它的结果，以及守护它的自动检查。],
) <tab:invariants>

#figure(
  {
    set text(size: 8.3pt)
    set par(justify: false)
    table(
      columns: (1fr, 1.5fr, 1.6fr, 1.4fr),
      align: left + horizon,
      toprule,
      [*类别*], [*v1 已解决*], [*带类型的弃权或升级*], [*高层级目标*],
      midrule,
      [刚体], [自由运动与接触；交接 `L2` $arrow.r$ `L3`], [空证据 $arrow.r$ `L0/UNVERIFIABLE`], [--],
      [铰接体], [由协同运动与编译器先验得到 revolute / prismatic], [关节置信度低 $arrow.r$ `L1` 回放], [关节参数反演],
      [空心容器], [有界凸壁；实心 / 空心竞争], [开口探测失败 $arrow.r$ 回退壁面并附诊断], [--],
      [平面分裂], [在 $hat(Sigma)$ 上的精确手术（命题 1）], [--], [由视频逆向估计 $Sigma$],
      [非平面切割 / 削皮], [--], [`ESCALATE[nonplanar_cut]`，附 `InterfaceSurgeryProtocol` 载荷], [符合定理 1 的手术层],
      [弹性体，无载荷起始], [形变体后端（Newton VBD）上的 `L3`], [无活动形变体后端时 `ESCALATE[elastic_solid]`], [--],
      [弹性体，带载荷释放], [--], [`ESCALATE[continuum_loaded_handover]`，附 `ContinuumHandoverState` 载荷], [通过规范符合性后的 Newton VBD；残余预应力归连续体 FEM 层],
      [受驱连续体], [刚体代理位姿回放；$S_"geo"$ 如实惩罚形状], [--], [逐帧形变重建],
      [流体 / 颗粒 / 燃烧 / 塑性], [--], [力学后端上的 `L0/OOD`], [MPM 层],
      bottomrule,
    )
  },
  caption: [如实范围。被升级的实体得到完整表示，并在符合规范的后端注册后自动解除升级。],
) <tab:scope>

*局限。* (i) 复检不动点是贪心的，不具最大性（@sec:recheck）。(ii) 30 个基准 case 的统计功效有限；因此我们报告置信区间与配对检验，而非仅报告点估计。(iii) 所有阈值（$delta$、$z_alpha$、$tau_(dot.op)$、$epsilon_(dot.op)$）只有在合成校准子集上标定后才有意义；本文不断言任何数值。(iv) @tab:compare 中的定位基于摘要级阅读；特别地，Harness4D [1] 是否运行自主前向动力学须由全文核实，若是，则 C1 按 @sec:related 所述收窄。(v) 由单目视频逆向估计非平面分离曲面与残余预应力仍是开放问题；@sec:highertier 的接口规定了此类估计器必须交付的内容，但并未解决它们。(vi) 命题 6 的固定释放速度假设可以放宽，代价是每个区间求解一次三次方程的根。(vii) 许可：MVOIK-4D（CC-BY-NC-4.0）、PartField [25]（NVIDIA 非商用）、CoTracker3（CC-BY-NC）与 SAM 3 [24]（SAM License）允许学术使用，并已相应声明。

*逻辑闭合小结。* 激活由一个全的、单值的函数逐实体、逐区间判定（命题 2），其 $"L3"$ 输出由可容许性、非空证据、一致性与留出增益共同辩护（推论 2）。证据是非循环的（引理 5）且与求解器无关（引理 7）。耦合场景被单调修复，且修复过程终止（命题 3）。状态转换保持在标定射线上，具有认证的间隙与有界的能量跳变（命题 5--6、推论 3），并在拓扑事件前后守恒质量、动量与动能（命题 1、定理 1）。后端缺失的能力导致带类型的升级而非静默失败，且随着符合规范的求解器注册，升级被单调解除（引理 4、推论 1）。

// ---------------------------------------------------------------------------
#heading(numbering: none)[参考文献]
// ---------------------------------------------------------------------------

#let refentry(n, body) = grid(
  columns: (2.4em, 1fr),
  column-gutter: 0.3em,
  row-gutter: 0pt,
  [\[#n\]], body,
)

#set text(size: 9pt)
#set par(justify: false, spacing: 0.55em)

#refentry(1)[Harness4D. arXiv:2612.08678, 2026.]
#refentry(2)[USDCraft. arXiv:2610.11322, 2026.]
#refentry(3)[PhysGraph. arXiv:2606.08655, 2026.]
#refentry(4)[OmniPhysGS. arXiv:2501.18982, 2025.]
#refentry(5)[PhysTwin: Physics-informed reconstruction and simulation of deformable objects from videos. In _Proc. IEEE/CVF International Conference on Computer Vision (ICCV)_, 2025. #link("https://doi.org/10.1109/iccv51701.2025.00678")[doi:10.1109/iccv51701.2025.00678].]
#refentry(6)[PhysX-Omni. arXiv:2605.21572, 2026.]
#refentry(7)[CRISP. In _International Conference on Learning Representations (ICLR)_, 2026. arXiv:2512.14696.]
#refentry(8)[Support2Sim. arXiv:2611.32727, 2026.]
#refentry(9)[OVOW. arXiv:2606.31388, 2026.]
#refentry(10)[GaussianBench. arXiv:2610.10554, 2026.]
#refentry(11)[4DCodeBench. arXiv:2610.03715, 2026.]
#refentry(12)[V. B. Zordan, A. Majkowska, B. Chiu, and M. Fast. Dynamic response for motion capture animation. _ACM Transactions on Graphics (Proc. SIGGRAPH)_, 2005. #link("https://doi.org/10.1145/1073204.1073249")[doi:10.1145/1073204.1073249].]
#refentry(13)[J. Yang et al. 4D panoptic scene graph generation. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2023. arXiv:2405.10305.]
#refentry(14)[Y. Geifman and R. El-Yaniv. Selective classification for deep neural networks. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2017. arXiv:1705.08500.]
#refentry(15)[E. Todorov, T. Erez, and Y. Tassa. MuJoCo: A physics engine for model-based control. In _Proc. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)_, pp. 5026--5033, 2012. #link("https://doi.org/10.1109/IROS.2012.6386109")[doi:10.1109/IROS.2012.6386109].]
#refentry(16)[Newton 1.0: open-source GPU physics engine built on NVIDIA Warp, with MuJoCo Warp and VBD solvers. Linux Foundation project, 2026. #link("https://github.com/newton-physics/newton")[github.com/newton-physics/newton].]
#refentry(17)[A. H. Chen, Z. Liu, Y. Yang, and C. Yuksel. Vertex block descent. _ACM Transactions on Graphics (Proc. SIGGRAPH)_, 43(4), 2024. #link("https://doi.org/10.1145/3658179")[doi:10.1145/3658179]; arXiv:2403.06321.]
#refentry(18)[H. R. Künsch. The jackknife and the bootstrap for general stationary observations. _The Annals of Statistics_, 17(3), 1989. #link("https://doi.org/10.1214/aos/1176347265")[doi:10.1214/aos/1176347265].]
#refentry(19)[J. C. Hart. Sphere tracing: A geometric method for the antialiased ray tracing of implicit surfaces. _The Visual Computer_, 12(10):527--545, 1996. #link("https://doi.org/10.1007/s003710050084")[doi:10.1007/s003710050084].]
#refentry(20)[Y.-W. Chao et al. DexYCB: A benchmark for capturing hand grasping of objects. In _Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 2021. #link("https://doi.org/10.1109/cvpr46437.2021.00893")[doi:10.1109/cvpr46437.2021.00893].]
#refentry(21)[Y. Liu et al. HOI4D: A 4D egocentric dataset for category-level human-object interaction. In _Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 2022. #link("https://doi.org/10.1109/cvpr52688.2022.02034")[doi:10.1109/cvpr52688.2022.02034].]
#refentry(22)[X. Wei et al. Approximate convex decomposition for 3D meshes with collision-aware concavity and tree search (CoACD). _ACM Transactions on Graphics_, 41(4), 2022. #link("https://doi.org/10.1145/3528223.3530103")[doi:10.1145/3528223.3530103].]
#refentry(23)[DiSECt: differentiable simulation for robotic cutting. arXiv:2203.10263, 2022.]
#refentry(24)[SAM 3. arXiv:2511.16719, 2025.]
#refentry(25)[PartField. arXiv:2504.11451, 2025.]
