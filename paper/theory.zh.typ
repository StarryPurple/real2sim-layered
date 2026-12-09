// 面向不连续性的因子化 4D Real2Sim 双栏 Typst 中文理论稿。
// 离线使用 Typst 0.15+ 与本机 Nimbus Roman + Droid Sans Fallback + New Computer Modern Math 编译。

#set page(
  paper: "us-letter",
  margin: (top: 0.9in, bottom: 0.95in, left: 0.78in, right: 0.78in),
  columns: 2,
  numbering: "1",
  number-align: center + bottom,
)
#set columns(gutter: 0.3in)
#set text(font: ("Nimbus Roman", "Droid Sans Fallback"), size: 9.4pt, lang: "zh")
#set par(justify: true, leading: 0.62em, first-line-indent: 2em)
#show math.equation: set text(font: "New Computer Modern Math", size: 9.1pt)
#set math.equation(numbering: "(1)")
#set heading(numbering: "1.1.")
#show heading.where(level: 1): it => {
  v(0.75em, weak: true)
  block(sticky: true, text(size: 11.2pt, weight: "bold", it))
  v(0.4em, weak: true)
}
#show heading.where(level: 2): it => {
  v(0.6em, weak: true)
  block(sticky: true, text(size: 10.0pt, weight: "bold", it))
  v(0.3em, weak: true)
}
#show heading.where(level: 3): it => {
  v(0.42em, weak: true)
  text(size: 9.4pt, weight: "bold", it.body + [。])
}
#show figure.caption: set text(size: 8.4pt)
#show raw: set text(font: "DejaVu Sans Mono", size: 8.0pt)

#let def-counter = counter("definition")
#let assump-counter = counter("assumption")

#let definition(title, body) = {
  def-counter.step()
  block(
    width: 100%,
    inset: (x: 6.5pt, y: 5.5pt),
    stroke: (left: 1.6pt + rgb("#223a5e")),
    fill: rgb("#f5f7fa"),
    radius: (right: 2pt),
    above: 0.6em,
    below: 0.6em,
  )[
    #set par(first-line-indent: 0pt)
    *定义 #context def-counter.display()（#title）。* #body
  ]
}

#let assumption(label-tag, title, body) = {
  assump-counter.step()
  block(
    width: 100%,
    inset: (x: 6.5pt, y: 4.8pt),
    stroke: (left: 1.4pt + rgb("#555555")),
    fill: rgb("#fafafa"),
    above: 0.48em,
    below: 0.48em,
  )[
    #set par(first-line-indent: 0pt)
    *假设 #context assump-counter.display()（#title，#label-tag）。* #body
  ]
}

// 跨栏标题 + 首页全景空间图
#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 0.9em)[
    #align(center)[
      #text(size: 14pt, weight: "bold")[
        面向不连续性的因子化 4D 多物体交互 Real2Sim 理论架构
      ]
      #v(0.4em)
      #text(size: 9.6pt)[
        工作理论稿（与英文原稿 `paper/theory.typ` 同步）
      ]
      #v(0.16em)
      #text(size: 8.5pt, fill: rgb("#444444"))[
        同步源：`docs/theory.zh.md` — 核心基准：MVOIK-4D（`with_gt`，$n = 30$）
      ]
    ]
    #v(0.7em)
    #figure(
      placement: none,
      supplement: [图],
      image("figures/fig1_spatial_overview.png", width: 100%),
      caption: [
        *双平面正交 Entity/Part 表征与竞争式空腔雕刻空间全景。**(a)* 含拓扑解脱与空腔包含的单目 4D 桌面交互输入。*(b)* 在 `FactorizedSceneIR` 下，同一 `bag_detach` 背包在拓扑视角为单一可分离实体（$t_("rel")$ 释放 `bilateral_coupling`），在本构视角拆为刚性龟壳主体与两条经 `boundary_attachment` 锚定的柔性背带。*(c)* 出现反常遮挡时，`hollow_shell_collider`（$cal(H)_("cav")$）消除实心凸包死锁并保留外壁推动接触。
      ],
    ) <fig:overview>
  ],
)

// 摘要
#block(above: 0.15em, below: 0.75em)[
  #align(center)[#text(size: 10.5pt, weight: "bold")[摘要]]
  #v(0.28em)
  #set text(size: 8.9pt)
  #set par(first-line-indent: 0pt)
  从单目视频中重建可执行、可施加外力扰动且物理一致的动态 4D 多物体交互场景，对纯视觉 4D 表征与静态刚体 Real2Sim 管线仍是悬而未决的难题。本文提出一套面向不连续性的因子化 Real2Sim 理论架构，包含两大支柱：（1）基于双平面正交 Entity/Part 层次结构的引擎无关中间表征（$cal(G)_("IR")$），仅采用经典力学与连续介质力学原语表达约束；（2）严格因果的五阶段行为决策闭环，融合可观测度加权的交接奇点桥接（$Phi_("bridge")$）、竞争式空腔雕刻（$cal(H)_("cav")$）、遮挡感知反事实校验（$Delta_("phys")$）以及有界仿真器诊断闭环修正（$K in {2, 3}$）。本文在全面开展 MVOIK-4D 评测前锁定形式化定义、核心方程、可证伪假设与防泄漏双轨协议。
]

= 问题定义 <sec:problem>

给定一段观测动态多物体交互的单目 RGBA 视频 $V = {I_1, dots, I_T}$（在时刻 $t$ 仅允许读取因果前缀 $V_(1:t)$），目标是重建一个可执行、可施加外力扰动且具物理一致性的 4D 混合仿真场景：
$
  cal(S) = (cal(G)_("IR"), cal(A), Theta, X_(1:T), M_(1:T)),
$ <eq:scene>
其中 $cal(G)_("IR")$ 为引擎无关的*因子化多视角物理场景图*（`FactorizedSceneIR`），$cal(A)$ 为解耦的外观与碰撞资产（含预剖分子体、内部雕刻空腔壳体与粗连续体笼），$Theta$ 为离散材料档位与校准物理参数，$X_(1:T)$ 为连续状态轨迹，$M_(1:T)$ 为逐实体、逐区间的执行模式。

现有单目 4D 范式在复合交互上存在三类结构性失效：
1. *纯视觉 4D 表征*（HAT-4D @hat4d、Topo-4DGS）只拟合观测外观而缺乏运动方程、接触力与自主前滚能力；在 $80\%$ 前缀截断续演、外力扰动及脱离人工纠错（`HIF=0`）时显著退化。
2. *非分层 Real2Sim 与可变形网格重建管线*（全局刚体仿真，以及支持可变形网格序列与直接顶点形变的 OVOW，`arXiv:2606.31388v1`）分别受限于两类结构短板：全局刚体管线隐含单一刚体、拓扑不变与无条件开物理假设，在拓扑裂解时发散、将柔性附件（如背包背带）刚体化并在封闭空腔中死锁；OVOW 虽支持顶点级形变网格序列重建，但缺乏自主前向物理续演、按需分层激活门控，以及面向拓扑分裂与封闭空腔的条件物理验证。
3. *单次前向 VLM 与单物理场估计器*难以捕捉离散拓扑/包含事件，且被迫落入互斥单标签时表现出严重盲目自信（本地 `Qwen3.5-4B` 探针在错判样本上置信度仍达 $0.95$）。

= 双平面正交 Entity/Part 场景中间表征 <sec:ir>

#definition("因子化多视角场景图")[
  场景表示为双层 *Entity $arrow.r$ Part* 层次图 $cal(G)_("IR") = (cal(E), cal(P), cal(C)_("IR"), cal(W))$，包含实体集 $cal(E) = {e_1, dots, e_N}$、不交部件划分 $cal(P) = union.sq_(i=1)^N cal(P)(e_i)$、引擎无关力学约束集 $cal(C)_("IR")$ 与交接窗口集 $cal(W)$。物理属性在两个严格分离的平面上因子化（见 @tab:axes）：*平面 I（物理本体）*赋予实体级拓扑 $tau_i in cal(T)$、部件级本构 $kappa_(i,j) in cal(K)$、部件/界面几何 $eta_(i,j) in cal(H)$ 与区间驱动 $f_i (t) in cal(F)$；*平面 II（观测与控制）*记录视觉可观测度 $o_i (t) in cal(O)$，并据此派生激活态 $M_i (t) in {upright("L0")_("OOD"), upright("L0")_("LG"), upright("L0")_("INF"), upright("L1"), upright("L2"), upright("L3")}$。
]

#place(
  top,
  scope: "parent",
  float: true,
  [
    #figure(
      placement: none,
      supplement: [表],
      caption: [
        *双平面正交因子化与多视角粒度划分。*平面 I 在各轴自然 Entity/Part 粒度上刻画物理本体；平面 II 跟踪视觉可观测度并派生执行模式，避免将异质装配体压扁进互斥单标签。
      ],
      {
        set text(size: 8.2pt)
        set par(first-line-indent: 0pt, justify: false)
        table(
          columns: (auto, auto, auto, 1fr),
          inset: (x: 5pt, y: 4pt),
          stroke: none,
          align: left + horizon,
          table.hline(stroke: 1pt),
          [*平面*], [*正交轴*], [*默认粒度*], [*取值域*],
          table.hline(stroke: 0.6pt),
          [平面 I（本体）], [1. 拓扑连通（$tau_i$）], [Entity 及跨实体边], [`intact`, `detachable_coupling`, `fission_split`, `articulated_joint`, `merging_adhesion`],
          [平面 I（本体）], [2. 本构力学（$kappa_(i,j)$）], [Part $p_(i,j) in cal(P)(e_i)$], [`rigid`, `elastic_solid`, `flexible_1d_2d`, `plastic_or_fracture`, `fluid_or_multiphysics`],
          [平面 I（本体）], [3. 接触界面（$eta_(i,j)$）], [Part 及内部边], [`convex_hull`, `hollow_cavity`（$cal(H)_("cav")$）, `boundary_attachment`, `friction_support`],
          [平面 I（本体）], [4. 驱动施动（$f_i (t)$）], [Entity $times$ 区间], [`autonomous`, `agent_grasp`, `tool_mediated`, `self_actuated`],
          table.hline(stroke: (thickness: 0.4pt, dash: "dashed")),
          [平面 II（认知）], [5. 视觉观测（$o_i (t)$）], [Entity $times$ 区间], [`fully_visible`, `contact_occluded`, `enclosed_unobserved`],
          [平面 II（控制）], [派生激活态（$M_i (t)$）], [Entity $times$ 区间], [派生：$upright("L0")_("OOD")$、$upright("L0")_("LG")$、$upright("L0")_("INF")$、$upright("L1")$、$upright("L2")$、$upright("L3")$],
          table.hline(stroke: 1pt),
        )
      },
    ) <tab:axes>
  ],
)

在定义 1 下，同一物理装配体在不同物理视角下具备不同粒度（见 @fig:overview）。以异质刚柔解脱（`bag_detach`）为例：背包实体 $e_("bag")$ 在拓扑视角 $tau$ 下是*单一可分离实体*（与载体为 `detachable_coupling`，内部永不断裂），而在形变本构视角 $kappa$ 下拆为刚性/高刚度 `shell_body` 与两条 `flexible_1d_2d` 背带，并通过持久 `boundary_attachment` 约束固结。数据集的 `PhysicalRegime` 仅作外部评测分层标签，退出内部路由。

#definition("引擎无关力学原语与能力降阶")[
  每条约束 $c in cal(C)_("IR")$ 均使用经典力学与连续介质力学原语，杜绝特定仿真器方言：
  #set par(justify: false)
  - `bilateral_coupling`：$g(q_A, q_B) = bold(0) in RR^6$（$t < t_("rel")$）。
  - `cohesive_interface`：$g_("coh")(q_(p_1), q_(p_2)) = bold(0)$（$t < t_("fis")$）。
  - `boundary_attachment`：$bold(x)_v (t) = R_A (t) overline(bold(x))_v + bold(p)_A (t)$，$forall v in cal(V)_("pin")$。
  - `revolute` / `prismatic_joint`：沿轴 $hat(bold(a))$ 的 1-DoF 约束 $q_J in [q_min, q_max]$。
  - `pairwise_contact_exclusion`：净空窗口内 $(p_A, p_B) in cal(M)_("excl")(t)$（$t in W_k$）。
  - `hollow_shell_collider`（$cal(H)_("cav")$）：多壁面空腔壳体 $Omega_("shell") = Omega_("outer") without Omega_("inner")$。

  #set par(justify: true)
  给定显式声明能力集 $(cal(K)_cal(B), cal(U)_cal(B))$ 的物理后端 $cal(B)$，降阶编译 $cal(L)_cal(B) : cal(G)_("IR") arrow.r cal(S)_cal(B)$ 当且仅当满足下式时执行：
  $
    cal(K)(cal(G)_("IR")) subset.eq cal(K)_cal(B) quad "and" quad cal(U)(cal(G)_("IR")) subset.eq cal(U)_cal(B).
  $ <eq:lowering>
  超域实体要么快速失败，要么显式弃权至 $upright("L0")_("OOD")$。
]

= 因果五阶段行为决策状态机 <sec:behavioral>

每个实体严格在因果前缀观测 $V_(1:t)$ 上遵循有界五阶段决策状态机（见 @fig:loop 与算法 1）。

#place(
  top,
  scope: "parent",
  float: true,
  [
    #figure(
      placement: none,
      supplement: [图],
      image("figures/fig3_behavioral_loop.png", width: 100%),
      caption: [
        *因果五阶段行为决策闭环架构。*感知、正交 IR 编译、交接奇点桥接与反事实校验均严格限定在因果前缀 $V_(1:t)$ 内（Track B 续演锁定 80% 前缀）。仿真器诊断 $bold(d)$ 驱动有界 $K in {2, 3}$ 轮免训练修订回环至 Stage 3，最终提交 $upright("L3")$ 或显式 $upright("L0")$ 退出。
      ],
    ) <fig:loop>
  ],
)

=== Stage 1：前缀感知与多视角部件分解
冻结的 0.3B–4B 专用感知与 3D 引擎（SAM 2 @sam2、MoGe @moge、SAM 3D Objects @sam3d 或 Hunyuan3D-2 @hunyuan3d2 + PartField @partfield）仅从 $V_(1:t)$ 提取因果掩码、轨迹、度量深度、3D 资产 $cal(A)$ 与 Entity/Part 图。

=== Stage 2：资格门控（$upright("N1")$–$upright("N3")$）
三级门控防止超域或受控阶段的盲目物理激活：
$
  upright("N1")(e_i) &<==> forall p in cal(P)(e_i), space kappa_p in cal(K)_cal(B), \
  upright("N2")(e_i, t) &<==> not "carrier"(e_i) \
  &quad and (f_i (t) in.not {#raw("agent_grasp"), #raw("tool_mediated")} \
  &quad quad or upright("N3")(e_i, t)),
$ <eq:eligibility>
其中 $upright("N3")(e_i, t)$ 在释放、裂解起始、受压形变或无刚体推开位移的反常遮挡时触发。不满足 $upright("N1")$ 直接退出为 $upright("L0")_("OOD")$；不满足 $upright("N2")$ 留在运动学驱动态（$upright("L1")$）。

=== Stage 3：正交 IR 编译与后端降阶
免训练零样本 VLM 推理器按 @tab:axes 的正交轴实例化 $cal(G)_("IR")^((0))$，并经 $cal(L)_cal(B)$ 降阶编译至目标求解器（如 MuJoCo @mujoco）。

=== Stage 4：交接奇点桥接（$upright("L2") : Phi_("bridge")$）与竞争式 $cal(H)_("cav")$
针对每个拓扑交接空白窗 $W_k = [t_k^-, t_k^+]$，$Phi_("bridge")$ 分三步稳定状态移交（见 @fig:handover）：

#place(
  top,
  scope: "parent",
  float: true,
  [
    #figure(
      placement: none,
      supplement: [图],
      image("figures/fig2_handover_geometry.png", width: 100%),
      caption: [
        *交接奇点桥接（$Phi_("bridge")$）的三维空间几何与力学机制。**(a)* 沿相机射线 $bold(p)_i (lambda) = bold(c)_("cam") + lambda bold(r)_i$ 执行可观测度加权深度校准，在 `contact_occluded` 遮挡下自动将权重从视觉轮廓 IoU 转向接触稳定性先验。*(b)* 中位差分与刚体杠杆臂补偿（$bold(omega)_("carrier") times bold(r)_("lever")$）消除单帧深度求导尖峰。*(c)* 在 `pairwise_contact_exclusion` 选择性接触屏蔽下校验有界净空 $phi_(A B) >= epsilon$，同时保留桌面支撑接触，通过则事务回写 `inject_state`，超时则回滚快照至 $upright("L0")_("INF")$。
      ],
    ) <fig:handover>
  ],
)
- *可观测度加权的 1-D 相机射线深度校准*：沿射线 $bold(p)_i (lambda) = bold(c)_("cam") + lambda bold(r)_i$ 优化释放深度：
$
  lambda^* = arg max_(lambda in Lambda_("feas")) & [ w(o_i) "IoU"_("in")(bold(p)_i (lambda)) \
  & + (1 - w(o_i)) S_("contact")(bold(p)_i (lambda)) ],
$ <eq:ray>
其中 $w(#raw("fully_visible")) = 1.0$、$w(#raw("contact_occluded")) = 0.35$、$w(#raw("enclosed_unobserved")) = 0.0$，在接触遮挡时自动将权重从噪声轮廓转向接触稳定性先验。
- *部件一致的速度去尖峰*：中位差分抑制单帧深度跳变，同时保留旋转载体的刚体杠杆臂切向速度：
$
  hat(bold(v))_i = "median"_(s in cal(W)_("pre")) (bold(p)_i (s + Delta t) - bold(p)_i (s)) / (Delta t) + bold(omega)_("carrier") times bold(r)_("lever").
$ <eq:vel>
- *超时有界净空门控与事务式状态回写*：在 $(p_A, p_B) in cal(M)_("excl")$ 屏蔽分离碰撞的前提下，经 `inject_state` 写回校准态 $(q^*, dot(q)^*)$，并在 $Delta n <= N_max$ 步内校验符号距离 $phi_(A B)(q_t) >= epsilon(r_("cam"))$；超时或发散则回滚交接前快照并退出为 $upright("L0")_("INF")$。
- *竞争式空腔雕刻（$cal(H)_("cav")$）*：当实体出现无刚体推开位移的反常遮挡（`contact_occluded` / `enclosed_unobserved`）时，`hollow_shell_collider` 与 `convex_hull` 在前缀容纳诊断上直接竞争。

=== Stage 5：遮挡感知反事实校验（$Delta_("phys")$）与诊断闭环修正
在匹配初态与时域 $I_k$ 上比较运动学回放与自主物理前滚：
$
  Delta_("phys")(I_k) = cal(L)_("kin")(I_k) - cal(L)_("phys")(I_k).
$ <eq:delta>
可见段评估输入视角轮廓与接触残差；`enclosed_unobserved` 段改用物理可行性先验（无穿模、支撑守恒）与因果重出视野一致性。物理异常（穿模、悬浮、速度跳变、空腔冲突、求解器告警）触发最多 $K in {2, 3}$ 轮免训练 VLM 修订：
$
  cal(G)_("IR")^((r+1)) &= cal(R)_("VLM")(cal(G)_("IR")^((r)), bold(d)(cal(L)_cal(B)(cal(G)_("IR")^((r))))), \
  r &= 0, dots, K - 1,
$ <eq:refiner>
一旦一致性谓词 $Psi(bold(d)^((r^*))) = 1$ 即停止。最终模式按 @eq:commit 严格提交：
$
  M_i (I_k) = cases(
    upright("L3") & "if" Psi(bold(d)^((r^*))) = 1 "and" Delta_("phys")(I_k) > delta,
    upright("L0")_("LG") & "if" Psi(bold(d)^((r^*))) = 1 "and" Delta_("phys")(I_k) <= delta,
    upright("L0")_("INF") & "if" Psi(bold(d)^((K))) = 0 "or clearance fails."
  )
$ <eq:commit>

#block(
  width: 100%,
  breakable: false,
  inset: (x: 6.5pt, y: 5.5pt),
  stroke: (top: 1pt + black, bottom: 1pt + black),
  above: 0.6em,
  below: 0.65em,
)[
  #set text(size: 8.3pt)
  #set par(first-line-indent: 0pt, leading: 0.52em, justify: false)
  *算法 1：*因果五阶段因子化 Real2Sim 执行流程
  #line(length: 100%, stroke: 0.5pt)
  *输入：*因果前缀 $V_(1:t)$、后端 $cal(B)$ 及能力 $(cal(K)_cal(B), cal(U)_cal(B))$、轮数上限 $K in {2, 3}$、阈值 $delta$。\
  1. 从 $V_(1:t)$ 提取掩码、深度、3D 资产 $cal(A)$ 与 Entity/Part 图。（Stage 1）\
  2. 实例化 $cal(G)_("IR")^((0))$；$not upright("N1") arrow.r upright("L0")_("OOD")$，$not upright("N2") arrow.r upright("L1")$。（Stages 2–3）\
  3. *for* $r = 0, dots, K$ *do* \
  #h(1.0em) 将可达子图降阶编译为 $cal(S) arrow.l cal(L)_cal(B)(cal(G)_("IR")^((r)))$。\
  #h(1.0em) *for* 每个交接窗口 $W_k subset [1, t]$ *do*（Stage 4）\
  #h(2.0em) 按 @eq:ray–@eq:vel 校准 $(q^*, dot(q)^*)$；`inject_state` 并校验 $phi_(A B) >= epsilon$。\
  #h(2.0em) *if* 净空超时或失稳 *then* 回滚快照并标记 $upright("L0")_("INF")$。\
  #h(1.0em) 采集物理诊断 $bold(d)^((r))$；*if* $Psi(bold(d)^((r))) = 1$ *then break*。\
  #h(1.0em) *if* $r < K$ *then* $cal(G)_("IR")^((r+1)) arrow.l cal(R)_("VLM")(cal(G)_("IR")^((r)), bold(d)^((r)))$。（Stage 5）\
  4. 按 @eq:delta 计算 $Delta_("phys")(I_k)$，并按 @eq:commit 提交 $M_i (I_k)$。\
  *输出：*$cal(S) = (cal(G)_("IR")^((r^*)), cal(A), Theta, X_(1:t), M_(1:t))$。
]

= 模型规模非对称性与免训练验证优先 <sec:sizing>

本架构严格分离*专用感知/几何前馈模块*与*开放世界物理推理大脑*：
- *感知与 3D/部件主干（0.3B–4B，冻结）*：视频跟踪、度量深度与单图 3D/部件重建（SAM 2、MoGe、SAM 3D Objects / Hunyuan3D-2、PartField）天然处于 0.3B–4B 量级——与 $pi_(0.5)$ @pi05 等专任务预训练具身策略相当——依靠海量领域预训练而非开放物理推理。
- *零样本物理推理与诊断纠错器（主力 $>= 27"B"$，配套 4B/9B/27B 尺度消融）*：离线按场景推理不受 50 Hz 真机硬实时限制，且盲测 4B 零样本已证伪。主实验采用免微调 `Qwen3.5-27B`，并同步跑 4B/9B/27B 尺度曲线检验 $K in {2, 3}$ 轮物理诊断能否拉回小模型。
- *证伪前不引入快层动力学神经网络训练*：解析式 $Phi_("bridge")$ 与显式求解器方程替代快层流匹配网络；仅在 *H1–H3* 零样本通过后，才将闭环轨迹蒸馏至 4B–9B 作为可选加速后续。

= 可证伪假设与防泄漏双轨协议 <sec:protocol>

#assumption("A1", "因子化表达充分性")[
  双平面正交轴与 Entity/Part 原语（定义 2）无需中途重剖分即可表达解脱、裂解、包含、铰接与异质刚柔运动。*证伪条件：*在有效部件几何下复合场景仍发散或死锁。
]
#assumption("A2", "交接盆地可控性")[
  可观测度加权 $Phi_("bridge")$（含 $bold(omega) times bold(r)$ 去尖峰与事务回写）能将切换送入求解稳定盆地。*证伪条件：*相对直接切换未降低速度跳变或损害留出视角 IoU。
]
#assumption("A3", "诊断闭环消歧有效性")[
  结构化物理诊断在 $K <= 3$ 轮内纠正单次 VLM 盲目自信与遮挡/材料歧义。*证伪条件：*相对 $K = 0$ 未提升物理一致性或留出 IoU。
]

=== 核心待验证假设
*H1（统一 Real2Sim 收益）*：双轨全面优于 HAT-4D（`HIF=0`）、非分层 `OVOW + physics` 与全局刚体仿真。
*H2（正交多视角增益）*：因子化 Entity/Part 在复合刚柔与拓扑交互上优于单维互斥五选一路由。
*H3（行为闭环必要性）*：移除 $Phi_("bridge")$、$cal(H)_("cav")$、Worthiness 门控或诊断轮数（$K = 0$ vs. $1$ vs. $2$–$3$）均导致稳定性与续演精度下降。

=== MVOIK-4D 防泄漏双轨评测协议
全部推理严格剥离样本名、真值机制标签与留出视角，评测锚定 `MVOIK-4D/with_gt`（$n = 30$；快速一致性门禁覆盖刚体坠落、杯盖包含、苹果切分、弹性压球、异质 `bag_detach` 与 OOD 弃权 6 具名夹具）：
1. *Track A（100% 全片重建）*：跨视角 `eval_0..eval_3` 的 IoU/PSNR/LPIPS、尺度归一化最大穿模、悬浮率、交接速度跳变（$"m/s"$）、定时外力冲量存活率与 $upright("L0")$ 三态透明记账。
2. *Track B（80% 前缀续演）*：感知、IR 编译、空腔雕刻与闭环修正严格仅消费 $V_(1:0.8T)$（由自动化尾帧破坏不变性测试锁定），在留出尾帧按固定血统匹配与缺块惩罚评分。

#set text(size: 8.4pt)
#bibliography("references.bib", style: "ieee", title: "参考文献")
