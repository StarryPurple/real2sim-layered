#set page(
  paper: "presentation-16-9",
  margin: (x: 1.5cm, y: 1.3cm),
  fill: white,
  background: {
    place(top + left, rect(width: 100%, height: 0.2cm, fill: rgb("#1B365D")))
    place(top + left, rect(width: 5cm, height: 0.2cm, fill: rgb("#0D9488")))
  },
  header: align(right + horizon, text(size: 8.5pt, fill: rgb("#94A3B8"), tracking: 0.03em)[Selective Real2Sim · 因果-认识论分层物理重建]),
  footer: context {
    let n = counter(page).get().first()
    let total = counter(page).final().first()
    set text(size: 8.5pt, fill: rgb("#4A5568"))
    grid(
      columns: (1fr, auto),
      align: (left + horizon, right + horizon),
      [Selective Real2Sim #h(0.4em) · #h(0.4em) 组会研究报告 · 2026-12-11],
      [#text(fill: rgb("#0D9488"), weight: "bold", str(n))#text(fill: rgb("#94A3B8"), " / " + str(total))],
    )
  },
)

// 编译（在仓库根目录执行，图片路径越出 slides/ 目录，需要 --root）：
//   typst compile --root . slides/selective_real2sim_slides.typ
// 字体：Libertinus Serif + Droid Sans Fallback（正文），DejaVu Sans Mono（代码）；零外部包。
// Pass 2 注入：全文检索 DATA 占位字符串，按键名替换为 32-GPU 运行的数值与视频截帧。

#set document(title: [Selective Real2Sim：面向单目交互视频的因果-认识论分层物理重建], author: "匿名作者")
#set text(font: ("Libertinus Serif", "Droid Sans Fallback"), size: 14pt, lang: "zh", fill: rgb("#1F2937"))
#set par(justify: false, leading: 0.58em, spacing: 0.75em)
#set list(marker: text(fill: rgb("#0D9488"), font: "DejaVu Sans Mono")[▸], indent: 0.15em, body-indent: 0.45em, spacing: 0.45em)
#set math.equation(numbering: none)
#show raw: set text(font: "DejaVu Sans Mono")

// ---------------------------------------------------------------------------
// 配色与组件
// ---------------------------------------------------------------------------
#let navy = rgb("#1B365D")
#let slate = rgb("#4A5568")
#let teal = rgb("#0D9488")
#let cardbg = rgb("#F8FAFC")
#let amber = rgb("#D97706")
#let rule-gray = rgb("#CBD5E1")
#let amber-bg = rgb("#FFFBEB")

#let argmin = math.op("arg min", limits: true)

#let slide(title: none, subtitle: none, kicker: none, body) = {
  pagebreak(weak: true)
  if title != none {
    let head = {
      if kicker != none {
        box(baseline: 15%, inset: (x: 6pt, y: 3pt), radius: 3pt, fill: teal, text(size: 9.5pt, weight: "bold", fill: white, kicker))
        h(0.55em)
      }
      text(size: 21pt, weight: "bold", fill: navy, stroke: 0.3pt + navy, title)
    }
    let items = (head,)
    if subtitle != none {
      items.push(text(size: 12pt, fill: slate, subtitle))
    }
    items.push(grid(
      columns: (3cm, 1fr),
      align: horizon,
      rect(width: 100%, height: 2pt, fill: teal),
      rect(width: 100%, height: 0.6pt, fill: rule-gray),
    ))
    block(width: 100%, below: 0.42cm, stack(dir: ttb, spacing: 0.16cm, ..items))
  }
  body
}

#let card(title: none, accent: teal, bg: cardbg, inset: (x: 9pt, y: 6pt), body) = block(
  width: 100%,
  inset: inset,
  radius: 4pt,
  fill: bg,
  stroke: (left: 2.6pt + accent),
  {
    if title != none {
      block(below: 0.45em, text(weight: "bold", fill: accent, title))
    }
    body
  },
)

#let pill(body, color: teal) = box(
  baseline: 18%,
  inset: (x: 5pt, y: 2pt),
  radius: 3pt,
  fill: color.lighten(86%),
  stroke: 0.5pt + color.lighten(40%),
  text(size: 0.82em, weight: "bold", fill: color.darken(15%), body),
)

#let num(n, color: teal) = box(baseline: 22%, circle(
  radius: 0.36em,
  fill: color,
  inset: 0pt,
  align(center + horizon, text(size: 0.72em, weight: "bold", fill: white, str(n))),
))

#let slot(key, height: 1.2cm, note: none) = block(
  width: 100%,
  height: height,
  radius: 4pt,
  fill: amber-bg,
  stroke: (paint: amber, thickness: 1pt, dash: "dashed"),
  inset: 6pt,
  align(center + horizon, {
    text(font: "DejaVu Sans Mono", size: 9pt, weight: "bold", fill: amber.darken(20%), key)
    if note != none {
      linebreak()
      text(size: 9.5pt, fill: slate, note)
    }
  }),
)

#let datatag(key) = box(
  inset: (x: 5pt, y: 2.5pt),
  radius: 3pt,
  fill: amber-bg,
  stroke: (paint: amber, thickness: 0.7pt, dash: "dashed"),
  text(font: "DejaVu Sans Mono", size: 8pt, weight: "bold", fill: amber.darken(20%), key),
)

#let shot(key, height: 5.4cm, note: [关键帧条带：输入 · 重建 · 正交调试视角]) = block(
  width: 100%,
  height: height,
  radius: 4pt,
  fill: amber-bg,
  stroke: (paint: amber, thickness: 1pt, dash: "dashed"),
  inset: 7pt,
  align(center + horizon, stack(
    dir: ttb,
    spacing: 7pt,
    text(font: "DejaVu Sans Mono", size: 16pt, fill: amber)[▶],
    text(font: "DejaVu Sans Mono", size: 7.5pt, weight: "bold", fill: amber.darken(20%), key),
    text(size: 9pt, fill: slate, note),
  )),
)

#let case-col(marker, id, tag, color: teal, body) = stack(
  dir: ttb,
  spacing: 0.22cm,
  shot(marker),
  block(width: 100%)[#raw(id) #h(1fr) #pill(color: color, tag)],
  block(width: 100%, text(size: 10.5pt, body)),
)

#let phase(n, title, body, color: teal) = block(
  width: 100%,
  inset: (x: 8pt, y: 6pt),
  radius: 4pt,
  fill: cardbg,
  stroke: (left: 2.6pt + color),
  grid(
    columns: (auto, 1fr),
    column-gutter: 0.3cm,
    align: (center + horizon, left + horizon),
    box(inset: (x: 6pt, y: 4pt), radius: 3pt, fill: color, text(size: 9.5pt, weight: "bold", fill: white)[Phase #n]),
    [#text(weight: "bold", fill: navy, title) \ #text(size: 10.5pt, body)],
  ),
)

#let tbd = text(fill: amber.lighten(10%))[—]

// ---------------------------------------------------------------------------
// 1 封面
// ---------------------------------------------------------------------------
#page(fill: navy, background: none, header: none, footer: none, margin: (x: 2.2cm, y: 1.7cm))[
  #set text(fill: white)
  #grid(
    columns: (1fr, auto),
    text(size: 11pt, fill: rgb("#99F6E4"), weight: "bold", tracking: 0.12em)[RESEARCH TALK · 2026-12-11 13:00],
    text(size: 10.5pt, fill: rgb("#CBD5E1"))[real2sim-layered · MVOIK-4D],
  )
  #v(1.5cm)
  #text(size: 34pt, weight: "bold", stroke: 0.4pt + white)[Selective Real2Sim：]
  #v(0.2cm)
  #text(size: 23pt, weight: "bold", stroke: 0.35pt + white)[面向单目交互视频的因果-认识论分层物理重建]
  #v(0.45cm)
  #rect(width: 3.2cm, height: 3pt, fill: teal)
  #v(0.35cm)
  #text(size: 14pt, fill: rgb("#E2E8F0"))[只仿真能被#text(fill: rgb("#5EEAD4"), weight: "bold")[未参与拟合的证据]辩护的部分；其余回放、桥接，或以带类型的原因弃权。]
  #v(1fr)
  #let cover-pill(body) = box(inset: (x: 8pt, y: 4pt), radius: 10pt, stroke: 0.6pt + rgb("#5EEAD4"), text(size: 10.5pt, fill: rgb("#CCFBF1"), body))
  #cover-pill[MVOIK-4D 全量 30 case] #h(0.4em)
  #cover-pill[三道门：$Psi$ · 三态证据 · 留出增益] #h(0.4em)
  #cover-pill[MuJoCo 3.x / Newton 1.0] #h(0.4em)
  #cover-pill[带类型弃权与能力升级]
  #v(0.5cm)
  #text(size: 11pt, fill: rgb("#CBD5E1"))[报告人：匿名作者 #h(1.2em) 组会研究报告]
]

// ---------------------------------------------------------------------------
// 2 动机与失效诊断
// ---------------------------------------------------------------------------
#slide(
  kicker: "动机",
  title: [为什么“全场景硬上物理”与“纯视觉拟合”都会失效？],
  subtitle: [单目手–物视频不足以唯一确定可执行物理场景：力不可观测、深度沿射线歧义、拓扑会变、求解器只覆盖部分物理],
)[
  #set text(size: 12.5pt)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 0.5cm,
    card(title: [极端 A · 全场景硬上物理（always-simulate）], accent: amber)[
      - 人手作用力从未被观测，求解器只能“猜力”
      - 深度误差在交接处注入能量：弹飞、穿模、塌陷
      - 后端只覆盖部分本构与拓扑（按压回弹、削皮）
    ],
    card(title: [极端 B · 纯视觉拟合（always-replay）], accent: slate)[
      - 逐帧 2D 轮廓吻合，3D 中仍可悬浮或互穿
      - 无自主动力学，无法回答反事实（推一下、撤支撑）
      - 物理可容许性无法与竞争方法同口径比较
    ],
  )
  #v(0.2cm)
  #text(size: 13pt, weight: "bold", fill: navy)[根因诊断]
  #v(0.05cm)
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 0.4cm,
    card(title: [#num(1) 单目深度奇异])[
      深度沿标定射线 $bold(p) (lambda) = bold(c) + lambda hat(bold(r))$ 不可辨识：“贴合”的摆放可在 2D 上零误差，却在 3D 中悬浮或穿透。
    ],
    card(title: [#num(2) 无接触证据的强耦合])[
      由 2D 邻接推断接触 → 强塞穿插、屏蔽碰撞、锁定相对轨迹；遮挡只意味着“未知”，不等于支撑被证伪。
    ],
    card(title: [#num(3, color: amber) 基准提示泄漏], accent: amber)[
      case 名称（如 `brick_fall`）、GT 或 dev/test 调参流入 VLM 提示与阈值 → 分数虚高、门控自我循环。
    ],
  )
  #v(1fr)
  #block(width: 100%, inset: (x: 12pt, y: 8pt), radius: 4pt, fill: navy)[
    #text(fill: white, size: 13pt)[#strong[核心命题]：Real2Sim 只仿真能用#text(fill: rgb("#5EEAD4"), weight: "bold")[未参与拟合的证据]辩护的部分；每个“实体 × 区间”给出一种模式，或一个带类型的弃权码。]
  ]
]

// ---------------------------------------------------------------------------
// 3 核心形式化
// ---------------------------------------------------------------------------
#slide(
  kicker: "形式化",
  title: [正交双平面与逻辑归属],
  subtitle: [Factorized Scene IR：把“系统是什么”与“我们能证明什么”拆成两个正交轴，再用无环归属图连接实体],
)[
  #set text(size: 11pt)
  #grid(
    columns: (1fr, auto, 1fr),
    column-gutter: 0.3cm,
    align: horizon,
    card(title: [Plane I · 内禀力学（系统是什么）], accent: navy)[
      - 本构类 $kappa$：`rigid` · `elastic_solid` · `flexible_1d_2d` · `plastic_or_fracture` · `fluid_or_multiphysics`
      - 界面 $iota in {"solid", "hollow"}$；水密几何 $Omega_p$、参数 $theta_p$
      - 带时段约束 $cal(C)$ 与事件 $cal(E)_"ev"$：`fission` · `grasp_engage` · `grasp_release` · `occlusion_reveal`
    ],
    text(size: 22pt, fill: teal, weight: "bold")[×],
    card(title: [Plane II · 认识论可观测性（按 PhaseSpec 区间 $I_k$ 逐实体）], accent: teal)[
      - 受力 $f$：`autonomous` · `agent_grasp` · `tool_mediated` · `self_actuated`
      - 可观测性 $o$：`fully_visible` · `contact_occluded` · `enclosed_unobserved`
      - 支撑 $s$（三态）：`observed` · `disproved` · `unknown`
    ],
  )
  #v(0.2cm)
  #card(title: [逻辑归属 $rho(e)$：无环所有权森林], accent: amber, bg: amber-bg)[
    #set text(size: 10.5pt)
    #grid(
      columns: (1fr, 1fr, 1fr),
      column-gutter: 0.4cm,
      [`indep` \ 独立实体，按自身证据判决],
      [`attached_part` $equiv "attached"(e', c)$ \ 部件经约束随母体运动，属于承载关系 LB],
      [`derived_event_object` $equiv "derived"(e', "ev")$ \ 事件后才存在；$tau_"ev"$ 之前其物质属于母体],
    )
  ]
  #v(0.2cm)
  #set text(size: 10.5pt)
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 0.4cm,
    [#pill[正交] 透明空心容器内的内容物仍是 `fully_visible`；遮挡只产生 `unknown`，从不产生 `disproved`],
    [#pill[确定性] 拓扑由 $(cal(C), cal(E)_"ev", cal(R))$ 确定性导出；VLM 从不输出拓扑、几何或轨迹],
    [#pill[传播] 弃权只沿承载关系 LB 传播：杯中液体使杯子弃权，仅被手触碰的物体不会],
  )
]

// ---------------------------------------------------------------------------
// 4 主线架构
// ---------------------------------------------------------------------------
#slide(
  kicker: "方法",
  title: [主线架构：从单目视频到可执行混合场景],
  subtitle: [VLM 编译器之后的每一阶段在给定输入下确定；编译器只对离散假设排序，物理拥有否决权],
)[
  #set text(size: 10pt)
  #grid(
    columns: (1.5fr, 1fr),
    column-gutter: 0.5cm,
    block(
      width: 100%,
      radius: 4pt,
      stroke: 0.6pt + rule-gray,
      inset: 6pt,
      clip: true,
      align(center + horizon, image("../docs/figures/fig_mainline.png", width: 100%, height: 10.2cm, fit: "contain")),
    ),
    stack(
      dir: ttb,
      spacing: 0.22cm,
      card(title: [#num(1, color: navy) 感知与提升], accent: navy)[SAM2 双向跟踪 + Set-of-Mark 归属裁决；MoGe 度量深度 + 桌面平面标定；Hunyuan3D / SAM3D 水密资产；Stage 2.5 6-DoF SO(3) 跟踪],
      card(title: [#num(2, color: navy) VLM 常识编译 → Factorized IR], accent: navy)[PhaseSpec 候选 + 排序结构先验；静态、与 case 无关的提示；不输出几何、轨迹或拓扑；WF1–WF6 校验],
      card(title: [#num(3) 能力受限 lowering + 证据门控])[承载闭包最大不动点 $"supp"$；三道门 $Psi$、三态 $"obs_ok"$、留出 $Delta_"phys"$ → 模式 $M_i (k)$],
      card(title: [#num(4) 状态转换 · 复检 · 执行])[$Phi_"bridge"$ 射线交接 · 平面分裂手术 · 有界精化器 $K <= 3$ · 单调复检；MuJoCo 3.x / Newton 1.0；全链路 `01`–`05` 资产导出],
    ),
  )
]

// ---------------------------------------------------------------------------
// 5 选择性门控与三态判决
// ---------------------------------------------------------------------------
#slide(
  kicker: "方法",
  title: [选择性门控与三态判决],
  subtitle: [对每个“实体 × 区间” $(i, k)$ 取首个匹配行；未知证据判为 UNVERIFIABLE，从不视作一致],
)[
  #grid(
    columns: (1.5fr, 1fr),
    column-gutter: 0.5cm,
    {
      set text(size: 11pt)
      show table.cell.where(y: 0): set text(fill: white, weight: "bold")
      table(
        columns: (auto, 1fr, auto),
        align: (center + horizon, left + horizon, left + horizon),
        stroke: none,
        inset: (x: 6pt, y: 4.2pt),
        fill: (x, y) => if y == 0 { navy } else if calc.even(y) { cardbg } else { white },
        table.header([行], [条件（首个匹配）], [输出]),
        [1], [$not "N1"_i$：不在能力支撑集 $"supp"_(cal(B)^*)$ 内], [#pill(color: slate)[`L0_OOD`] 列缺失 token],
        [2], [$not "N2"_i (k)$：$f != "autonomous"$（受驱）], [#pill(color: navy)[`L1`] 受驱回放],
        [3], [$not "N3"_i (k)$：无释放 / 分裂，位移、转角、间隙均未越阈], [#pill(color: slate)[`L0_LOW_GAIN`]],
        [4], [精化后 $Psi_i^"phys" (k) = 0$，或交接事务失败], [#pill(color: amber)[`L0_INFEASIBLE`]],
        [5], [$E_i (k) = emptyset$（$"obs_ok" = "unk"$）], [#pill(color: amber)[`L0_UNVERIFIABLE`]],
        [6], [$"obs_ok"_i (k) = bot$], [#pill(color: amber)[`L0_INCONSISTENT`]],
        [7], [$G_i (k)$：留出增益门通过], [#pill(color: teal)[`L3`] 自主；前置 $W_k$ 记 #pill(color: navy)[`L2`]],
        [8], [其余（兜底）], [#pill(color: slate)[`L0_LOW_GAIN`]],
      )
      v(0.2cm)
      text(size: 10pt, fill: slate)[等级序 $"L3" succ "L2" succ "L1" succ "L0"$。孪生可信度 $A_i = "N1"_i and Psi_i^"phys" and "obs_ok"_i and cal(U)(i) subset.eq bb(U)_(cal(B)(i))$ 与模式解耦：`L0_LOW_GAIN` 实体仍可有 $A_i = 1$。]
    },
    {
      set text(size: 10.5pt)
      stack(
        dir: ttb,
        spacing: 0.22cm,
        card(title: [三态证据 $"obs_ok" in {top, bot, "unk"}$])[
          $"unk" <==> E_i (k) = emptyset$；行 5 先于行 6 读取，“未知”从不被读作“一致”。
        ],
        card(title: [留出增益门 $G_i (k)$（掩帧拟合，非循环）])[
          #text(size: 10pt)[$ G_i (k) = [hat(Delta) - z_alpha hat("SE") > delta] or [Psi^"kin" = 0 and hat(Delta) + z_alpha hat("SE") >= -delta] $]
          运动学插值 vs. 物理开环推演，只在拟合时被掩去的帧上比较。
        ],
        card(title: [命题 2 · 全性与单值], accent: navy)[
          首个匹配 + 兜底行 8 ⇒ 对任意输入，$M_i (k)$ 恰取一个值。
        ],
        card(title: [命题 3 · 单调终止], accent: amber)[
          复检只降级 $"L3" -> "L0"$，$P^((r+1)) < P^((r))$；至多 $abs(cal(E)) n + 1$ 次耦合推演终止，保留的 L3 均满足 $Psi and "obs_ok"$（贪心不动点，不声称最大）。
        ],
      )
    },
  )
]

// ---------------------------------------------------------------------------
// 6 射线桥接与验证器
// ---------------------------------------------------------------------------
#slide(
  kicker: "方法",
  title: [标定射线桥接 $Phi_"bridge"$ 与求解器无关验证器 $Psi$],
  subtitle: [运动学证据 → 动力学状态：只沿标定射线移动、SDF 可行、能量有界；判决只读导出网格],
)[
  #set text(size: 11pt)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 0.5cm,
    card(title: [射线一致交接 $Phi_"bridge"$（交接窗 $W_k$）], accent: navy)[
      - 射线 $bold(p)_i (lambda) = bold(c) + lambda hat(bold(r))_i$ 穿过 $t_k^(-)$ 时刻掩码质心；姿态 $R_i$ 固定
      - 可行集 $Lambda_i = {lambda in [lambda_"min", lambda_"max"] : g_i (lambda) >= m_"clr"}$；$g_i$ 为 1-Lipschitz 对称间隙，sphere tracing + 二分
      #align(center, text(size: 10.5pt)[$ lambda_i^* = argmin_(lambda in Lambda_i) (lambda - hat(lambda)_i)^2 / sigma_i^2 + w_E [max(0, abs(Delta E_i) / (m_i g ell_i) - tau_E)]^2 $])
      - 保证：可靠且 $2 eta$-完备（命题 5）；闭式精度加权最优（命题 6）；提交后严格位于射线上、间隙 $>= m_"clr"$、$e_"jump" <= tau_"jump"$（推论 3）
      - $Lambda_i = emptyset$ → `L0_INFEASIBLE`；多实体按观测权重顺序放置，任一失败则整窗原子回滚
      #v(0.1cm)
      #pill(color: amber)[禁止] 以 $phi = 0$ 为目标 · 离射线平移 · 由 2D 邻接推断接触 · IR 请求碰撞豁免
    ],
    card(title: [求解器无关可容许性 $Psi$], accent: teal)[
      - 只读导出位姿网格 + 有限性标志：凸分解碰撞网格上的半空间 / BVH 向量化 SDF 查询（CPU Open3D · GPU Warp）
      - 穿透 $e_"pen" = 1 / ell_i q_(0.99) {max(0, -min_(j != i) phi_j)}$，$ell_i = "Vol"_i^(1 slash 3)$
      - 悬浮 $e_"float"$：$"gap" > epsilon_c and norm(a - bold(g)) > epsilon_a and not "hand"$ 的帧占比（自由飞行不计）
      - 能量跳变（质量无关，引理 6）：
      #align(center, text(size: 10.5pt)[$ e_"jump" = max( norm(v^(+) - v^"ref") / max(norm(v^"ref"), sqrt(g ell)), abs(Delta E) / (m g ell) ) $])
      - $Psi = "finite" and tilde(e)_"pen" <= 1 and tilde(e)_"float" <= 1 and tilde(e)_"jump" <= 1$
      - 引理 7：相同导出网格 ⇒ 相同 $Psi$；基线与全部变体同口径评判
    ],
  )
]

// ---------------------------------------------------------------------------
// 7 高阶升级接口
// ---------------------------------------------------------------------------
#slide(
  kicker: "方法",
  title: [高阶升级接口：形变与拓扑手术是一等公民],
  subtitle: [v1 先完整表示、检测并记录缺失能力；注册覆盖该能力的后端后，在 IR 不变的前提下重新判决],
)[
  #set text(size: 10.5pt)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 0.5cm,
    card(title: [`ContinuumHandoverState` $(X, u, dot(u), cal(Q))$], accent: navy)[
      - $X$ 静息网格 · $u$ 节点位移 · $dot(u)$ 节点速度 · $cal(Q)$ 来源记录；任何提供方须给出射线一致、且通过 $Psi$（含能量界）的形状
      - v1 无载荷：$[t_k - Delta, t_k]$ 内无驱动接触，轮廓 IoU $>= tau_"shape"$，$u = R X + p - X$
      - 带载荷（按压后回弹）→ token `continuum_loaded_handover` → Newton VBD 层
      - 命题 7 / 8：释放时 $u, dot(u)$ 连续、仅 $dot.double(u)$ 跳变，回弹能量预算由交接态决定；动力学只依赖 $E slash rho$
    ],
    card(title: [`InterfaceSurgeryProtocol`], accent: amber)[
      - `estimate_interface`：由事件后子体证据拟合分离曲面 $hat(Sigma)$
      - `apply`：划分 $Omega_p^(-)$ 并封盖切面；子体以母体刚体速度场初始化
      - 命题 1 / 定理 1：任意可测划分下守恒质量、线动量、角动量与动能；内聚耗散 $D_"coh" <= G_c abs(Sigma)$
      - v1：反投影子体点集的最大间隔平面；非平面削皮 / 切割 → token `nonplanar_interface`
    ],
  )
  #v(0.3cm)
  #block(width: 100%, inset: 9pt, radius: 4pt, fill: cardbg, stroke: 0.6pt + rule-gray)[
    #grid(
      columns: (1.3fr, auto, 1fr, 1fr),
      column-gutter: 0.35cm,
      align: horizon,
      [#text(weight: "bold", fill: navy)[Lowering 隔离] \ IR、判决与 $Psi$ 只读导出网格与 finite 标志；接触参数、约束稳定化、CoACD 凸分解均位于 $cal(L)_cal(B)$ 之下],
      text(size: 18pt, fill: teal)[→],
      [#pill(color: teal)[MuJoCo 3.x · CPU · 已注册] \ 刚体、铰接、空心（≤ 48 凸块空腔代理）],
      [#pill(color: amber)[Newton 1.0 · GPU · 规划层] \ MJWarp 批量 CV 折与反事实探针；VBD 形变体],
    )
    #v(0.1cm)
    #text(size: 10pt, fill: slate)[覆盖条件 $cal(K)(e) subset.eq bb(K)_cal(B) and cal(U)(e) subset.eq bb(U)_cal(B)$；未覆盖 → `(L0, OOD)` 并列缺失 token。推论 1：注册能力更强的后端只会扩大支撑集，从不移出实体。]
  ]
]

// ---------------------------------------------------------------------------
// 8 去泄漏评测协议
// ---------------------------------------------------------------------------
#slide(
  kicker: "实验",
  title: [去泄漏评测协议],
  subtitle: [门控证据、拟合证据与评测证据两两不相交；所有变体共享同一初始 IR，差异只来自被消融模块],
)[
  #set text(size: 10.5pt)
  #grid(
    columns: (1fr, 1.05fr),
    column-gutter: 0.5cm,
    stack(
      dir: ttb,
      spacing: 0.22cm,
      card(title: [#num(1, color: navy) 全量、无切分], accent: navy)[全部 30 个 MVOIK-4D `with_gt` case 全量报告；不设 dev/test 切分，没有“在测试集上调参”的通道；9 个困难样本为预先声明的分层。],
      card(title: [#num(2, color: navy) 观测 / 评测硬隔离], accent: navy)[`ObservationScope` 与 `EvaluationBundle` 硬隔离；case 标识匿名化 + 前缀内容 SHA-256；留出相机只在推理后做帧 0 锁定对齐。],
      card(title: [#num(3, color: navy) 无提示泄漏], accent: navy)[VLM 提示为静态、与 case 无关的模板；阈值 $(tau_(dot.op), delta, z_alpha)$ 只在与评测不相交的合成校准子集上标定。],
      card(title: [#num(4) 共享初始 IR])[`--reuse-proposal`：所有变体复用同一感知 + VLM 提案；`--cache-only` 只读缓存，消融不触发隐式 GPU 重建。],
    ),
    stack(
      dir: ttb,
      spacing: 0.3cm,
      {
        show table.cell.where(y: 0): set text(fill: white, weight: "bold")
        table(
          columns: (auto, 1fr, auto),
          stroke: none,
          inset: (x: 6pt, y: 4.5pt),
          align: (left + horizon, left + horizon, center + horizon),
          fill: (x, y) => if y == 0 { navy } else if calc.even(y) { cardbg } else { white },
          table.header([变体], [移除 / 替换的机制], [检验]),
          [#strong[Selective（完整）]], [三道门 + 精化器 + 空腔竞争 + 复检], [—],
          [`always_rigid`], [强制刚体自主仿真，不做选择性门控], [H1],
          [`always_l1`], [取消自主物理，全部运动学 / 受驱回放], [H1],
          [`no_cavity`], [移除空心假设竞争与空腔碰撞代理], [H3],
          [`no_refiner`], [移除有界精化器（物理否决）], [H3],
        )
      },
      card(title: [指标（全部经共享 $Psi$ 计算）], accent: slate)[
        $S_"geo"$：留出 $"IoU"_"eval"$、$(1 + "SSIM"_"mask") slash 2$ 与帧 0 Sim(3) 对齐下 $F_"3D"$（5% 阈值）的均值 \
        $S_"phys" = bold(1)["finite"] exp(-tilde(e)_"pen" - tilde(e)_"float" - tilde(e)_"jump")$ \
        $S_"recon" = 100 sqrt(S_"geo" S_"phys")$；附 bootstrap 95% CI 与配对 Wilcoxon 检验
      ],
    ),
  )
]

// ---------------------------------------------------------------------------
// 9 定量结果
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [定量结果：全量 30 case 与 9 个困难样本],
  subtitle: [同一初始 IR 下的受控消融；弃权率与质量联合报告，L0 原因按类型分解],
)[
  #grid(
    columns: (1.75fr, 1fr),
    column-gutter: 0.5cm,
    {
      slot("<<DATA: TABLE_30CASE_ABLATIONS>>", height: 1.2cm, note: [Pass 2 注入：整表替换为 32-GPU 运行结果（均值 ± 95% CI）])
      v(0.2cm)
      set text(size: 10.5pt)
      show table.cell.where(y: 0): set text(fill: white, weight: "bold")
      table(
        columns: (auto, 1fr, 1fr, 1fr, 1.25fr, 1fr, 1.8fr),
        stroke: none,
        inset: (x: 5pt, y: 5pt),
        align: (left + horizon, center + horizon, center + horizon, center + horizon, center + horizon, center + horizon, center + horizon),
        fill: (x, y) => if y == 0 { navy } else if calc.even(y) { cardbg } else { white },
        table.header([方法], [$S_"geo"$], [$S_"phys"$], [$S_"recon"$], [困难 9 $S_"recon"$], [L3 占比], [L0 原因分解]),
        [R11], tbd, tbd, tbd, tbd, tbd, tbd,
        [#strong[W/C/F]], tbd, tbd, tbd, tbd, tbd, tbd,
        [`always_rigid`], tbd, tbd, tbd, tbd, tbd, tbd,
        [`always_l1`], tbd, tbd, tbd, tbd, tbd, tbd,
        [`no_cavity`], tbd, tbd, tbd, tbd, tbd, tbd,
        [`no_refiner`], tbd, tbd, tbd, tbd, tbd, tbd,
      )
      v(0.15cm)
      text(size: 9.5pt, fill: slate)[L0 原因分解列：OOD · LOW_GAIN · INFEASIBLE · UNVERIFIABLE · INCONSISTENT 的实体–区间计数。]
    },
    card(title: [预注册判据（读表方式）], accent: amber, bg: amber-bg)[
      #set text(size: 10.5pt)
      - #strong[H1]：$S_"recon"$ 优于 `always_l1`，且同覆盖率下风险低于 `always_rigid`；两者在 MVOIK-4D 上都不成立即证伪
      - #strong[H3]：`no_cavity` / `no_refiner` 使容器类 $e_"pen"$、$e_"jump"$ 或 AURC 的退化超出 bootstrap CI
      - #strong[弃权]：L0 必须带类型，覆盖率与质量同表报告，不以弃权换分数
      - #strong[配对]：R11 → W/C/F 在同一协议、同一 case 集上做逐 case 配对 Wilcoxon
    ],
  )
]

// ---------------------------------------------------------------------------
// 10 定性展示 I
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [定性展示 I：刚体自由落体与遮挡容器],
  subtitle: [检验点为理论预期判决；实际判决与原因码以 Pass 2 运行结果为准],
)[
  #set text(size: 11pt)
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 0.4cm,
    case-col("<<DATA: GALLERY_RIGID_CAVITY / 0005_brick_fall_2>>", "0005_brick_fall_2", [刚体自由落体])[
      - 释放事件 / 位移触发 $"N3"$ → 交接窗 $W_k$ 上 $Phi_"bridge"$ 沿射线求深
      - 自由飞行 $a approx bold(g)$ 不计悬浮；落地无穿模、$e_"jump"$ 有界
    ],
    case-col("<<DATA: GALLERY_RIGID_CAVITY / 0029_cups_uncover_object>>", "0029_cups_uncover_object", [遮挡容器], color: amber)[
      - 杯下物体 `enclosed_unobserved`：支撑记 `unknown` 而非 `disproved`
      - reveal 帧进入证据集 $E_i (k)$；空腔代理防止内容物被误判穿透
    ],
    case-col("<<DATA: GALLERY_RIGID_CAVITY / 0031_cups_change_position>>", "0031_cups_change_position", [多容器换位], color: navy)[
      - 手持阶段 `agent_grasp` → `L1` 受驱回放
      - 被罩物体经承载关系 LB 随容器传播；对照 `no_cavity` 的容器类 $e_"pen"$
    ],
  )
  #v(1fr)
  #align(right, datatag("<<DATA: GALLERY_RIGID_CAVITY>>"))
]

// ---------------------------------------------------------------------------
// 11 定性展示 II
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [定性展示 II：逻辑归属、拓扑分离与弹性按压],
  subtitle: [检验点为理论预期判决；超出当前后端能力的实体应给出正确的缺失 token，而不是被强行仿真],
)[
  #set text(size: 11pt)
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 0.4cm,
    case-col("<<DATA: GALLERY_OWNERSHIP_DEFORM / 0019_press_plastic_bag_1>>", "0019_press_plastic_bag_1", [逻辑归属], color: navy)[
      - Set-of-Mark 归属裁决为 `attached_part`：随母体承载，不独立判决
      - 按压阶段受驱 → `L1`；袋体 `flexible_1d_2d` 经能力覆盖检查
    ],
    case-col("<<DATA: GALLERY_OWNERSHIP_DEFORM / 0010_peel_pear_1>>", "0010_peel_pear_1", [拓扑分离], color: amber)[
      - 梨皮为 `derived_event_object`：$tau_"ev"$ 之前物质属于母体
      - 非平面削皮 → `nonplanar_interface`；无自身观测的子体 → `L0_UNVERIFIABLE`
    ],
    case-col("<<DATA: GALLERY_OWNERSHIP_DEFORM / 0017_press_toy_2>>", "0017_press_toy_2", [弹性按压])[
      - `elastic_solid` 按压受驱 → `L1`；撤手回弹需 `continuum_loaded_handover`
      - v1 记 `L0_OOD` 并列缺失 token，待 Newton VBD 层注册后升级
    ],
  )
  #v(1fr)
  #align(right, datatag("<<DATA: GALLERY_OWNERSHIP_DEFORM>>"))
]

// ---------------------------------------------------------------------------
// 12 反事实物理保真度
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [反事实物理保真度演示],
  subtitle: [对同一重建场景施加干预：L3 实体产生自主物理响应，`always_l1` 只能回放观测轨迹（运动学冻结）],
)[
  #set text(size: 10.5pt)
  #grid(
    columns: (1.9fr, 1fr),
    column-gutter: 0.5cm,
    grid(
      columns: (auto, 1fr, 1fr),
      column-gutter: 0.25cm,
      row-gutter: 0.25cm,
      align: (right + horizon, center + horizon, center + horizon),
      [],
      text(weight: "bold", fill: teal)[Selective · L3 自主响应],
      [#text(weight: "bold", fill: amber)[`always_l1` · 运动学冻结]],
      text(weight: "bold", fill: navy)[外部 \ 脉冲],
      shot("<<DATA: GALLERY_COUNTERFACTUAL / impulse / selective_L3>>", height: 4.4cm, note: [施加水平冲量后的推演帧]),
      shot("<<DATA: GALLERY_COUNTERFACTUAL / impulse / always_l1>>", height: 4.4cm, note: [同一冲量下的回放帧]),
      text(weight: "bold", fill: navy)[撤除 \ 桌面支撑],
      shot("<<DATA: GALLERY_COUNTERFACTUAL / remove_support / selective_L3>>", height: 4.4cm, note: [移除支撑后的推演帧]),
      shot("<<DATA: GALLERY_COUNTERFACTUAL / remove_support / always_l1>>", height: 4.4cm, note: [移除支撑后的回放帧]),
    ),
    stack(
      dir: ttb,
      spacing: 0.25cm,
      card(title: [解析探针（真实数据）], accent: navy)[
        - 移除支撑：应进入自由落体
        - 静止保持：无扰动时不漂移
        - 冲量一致性：响应方向与冲量一致
      ],
      card(title: [计分口径])[
        $S_"cf"$ 只在 $A_i = 1$ 处计算，其余记 NA（不计零分）。 \
        $S_"twin" = 100 (S_"geo" S_"phys" S_"cf")^(1 slash 3)$，附覆盖率 $C$ 与 AURC。
      ],
      card(title: [预期对照], accent: amber, bg: amber-bg)[
        `always_l1` 撤除支撑后仍沿观测轨迹悬停，触发 $e_"float"$；L3 实体在 $Psi$ 约束下下落并静止。
      ],
      align(right, datatag("<<DATA: GALLERY_COUNTERFACTUAL>>")),
    ),
  )
]

// ---------------------------------------------------------------------------
// 13 诚实边界与路线图
// ---------------------------------------------------------------------------
#slide(
  kicker: "边界",
  title: [诚实边界与路线图],
  subtitle: [先声明尚未成立的部分；路线图为拟议阶段，按能力门控逐步解锁],
)[
  #set text(size: 10.5pt)
  #grid(
    columns: (1.05fr, 1fr),
    column-gutter: 0.5cm,
    card(title: [当前诚实边界], accent: amber, bg: amber-bg)[
      - #strong[跨仿真器合成阈值标定]：$(tau_(dot.op), delta, z_alpha)$ 须在 GT 由异族模拟器生成的合成校准集上标定；完成前阈值视为暂定
      - #strong[`e_float` 手部掩码]：需要所有方法共享的固定手部检测器；接入前手部接触帧可能被误计为悬浮
      - #strong[Newton 1.0 后端]：尚未注册，当前仅 MuJoCo 3.x；形变体与带载荷交接记 `L0_OOD`
      - #strong[外部数据集]：DexYCB / HOI4D / PhysTwin 尚未评测，结论仅限 MVOIK-4D
      - #strong[实现与规范差距]：v1 复检降级码为 `L0_LOW_GAIN`，规范为 `INFEASIBLE` / `INCONSISTENT`
      - #strong[声明范围]：相对 Harness4D 的增量基于摘要级阅读；复检为贪心不动点，不声称最大
    ],
    stack(
      dir: ttb,
      spacing: 0.22cm,
      phase(1, [校准与去偏], [合成校准子集与阈值标定；共享手部检测器接入 $e_"float"$；复检原因码对齐规范], color: amber),
      phase(2, [Newton 1.0 接入], [MJWarp 批量 CV 折推演与反事实探针；能力规范符合性测试 T1–T3], color: teal),
      phase(3, [高阶升级], [VBD 层 `continuum_loaded_handover`；非平面 `nonplanar_interface` 估计器（T4）], color: navy),
      phase(4, [外部验证], [DexYCB / HOI4D / PhysTwin；$S_"twin"$ + AURC 风险–覆盖；H1–H4 全量检验], color: slate),
    ),
  )
]

// ---------------------------------------------------------------------------
// 14 总结与 Q&A
// ---------------------------------------------------------------------------
#slide(
  kicker: "总结",
  title: [总结与 Q&A],
)[
  #set text(size: 12pt)
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 0.45cm,
    card(title: [#num(1, color: navy) 选择性，而非全量], accent: navy)[
      每个“实体 × 区间”给出一种模式或一个带类型的弃权码；三道门（$Psi$、三态 $"obs_ok"$、留出 $Delta_"phys"$）配合命题 2 / 3，保证判决良定、复检终止。
    ],
    card(title: [#num(2) 物理优先，射线一致], accent: teal)[
      $Phi_"bridge"$ 只在标定射线上求 SDF 可行深度，界面手术守恒质量与动量；验证器 $Psi$ 与求解器无关，基线同口径评判。
    ],
    card(title: [#num(3, color: amber) 可证伪的评测], accent: amber)[
      全量 30 case、无切分、共享初始 IR、4 组受控消融；重建保真 $S_"recon"$ 与孪生可信 $S_"twin"$ 分开报告，弃权与质量联合呈现。
    ],
  )
  #v(1fr)
  #align(center)[
    #text(size: 32pt, weight: "bold", fill: navy, stroke: 0.4pt + navy)[Q & A]
    #v(0.1cm)
    #text(size: 12pt, fill: slate)[欢迎就门控阈值、高阶升级接口与评测协议提问]
  ]
  #v(1fr)
  #block(width: 100%, inset: (x: 12pt, y: 8pt), radius: 4pt, fill: cardbg, stroke: (left: 2.6pt + slate))[
    #text(size: 10.5pt, fill: slate)[#strong[致谢]：感谢 MVOIK-4D 基准作者，以及 MuJoCo、Newton、SAM2、MoGe、Hunyuan3D 与 SAM3D 开源社区；感谢 32-GPU 计算资源支持。]
  ]
]
