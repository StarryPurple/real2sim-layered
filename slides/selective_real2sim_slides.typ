// 编译（在仓库根目录执行，图片路径越出 slides/ 目录，需要 --root）：
//   typst compile --root . slides/selective_real2sim_slides.typ
// 字体：Libertinus Serif + Droid Sans Fallback（正文），DejaVu Sans Mono（代码）；零外部包。
// 数据来源：final_30case_data_dossier.md（2026-12-11）；Lane F commit aeed70c，Lane C / W commit 6572ca1，历史参照 run_sota_r11_p1。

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
#let mute = rgb("#94A3B8")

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

// 图片框：固定高度、等比 contain，避免任何纵向溢出
#let fig(path, height: 4cm) = block(
  width: 100%,
  height: height,
  radius: 4pt,
  fill: white,
  stroke: 0.6pt + rule-gray,
  inset: 3pt,
  clip: true,
  align(center + horizon, image(path, width: 100%, height: 100%, fit: "contain")),
)

// 两行单元格：主值 + 次行注释（CI 半宽或计数）
#let sub2(main, note) = stack(dir: ttb, spacing: 2.5pt, main, text(size: 0.72em, fill: slate, note))
#let ci(m, h) = sub2(m, [± #h])
#let na = text(fill: mute)[—]

#let case-col(path, id, tag, color: teal, metrics, body) = stack(
  dir: ttb,
  spacing: 0.2cm,
  fig(path, height: 4cm),
  block(width: 100%)[#text(size: 9pt, raw(id)) #h(1fr) #pill(color: color, tag)],
  block(width: 100%, inset: (x: 5pt, y: 3pt), radius: 3pt, fill: cardbg, text(size: 8.5pt, fill: slate, metrics)),
  block(width: 100%, text(size: 9.5pt, body)),
)

#let phase(n, title, body, color: teal) = block(
  width: 100%,
  inset: (x: 8pt, y: 5pt),
  radius: 4pt,
  fill: cardbg,
  stroke: (left: 2.6pt + color),
  grid(
    columns: (auto, 1fr),
    column-gutter: 0.3cm,
    align: (center + horizon, left + horizon),
    box(inset: (x: 6pt, y: 4pt), radius: 3pt, fill: color, text(size: 9pt, weight: "bold", fill: white)[Phase #n]),
    [#text(weight: "bold", fill: navy, title) \ #text(size: 0.95em, body)],
  ),
)

#let cell-align = (x, y) => if x == 0 { left + horizon } else { center + horizon }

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
  #v(0.3cm)
  #text(size: 12pt, fill: rgb("#CBD5E1"))[实测：相对 `always_rigid`，$Delta S_"recon"$ = +0.057 ± 0.022（95% CI，配对 N = 27，22 胜 / 1 平 / 4 负）]
  #v(1fr)
  #let cover-pill(body) = box(inset: (x: 8pt, y: 4pt), radius: 10pt, stroke: 0.6pt + rgb("#5EEAD4"), text(size: 10.5pt, fill: rgb("#CCFBF1"), body))
  #cover-pill[全量 30 case · 68 实体] #h(0.4em)
  #cover-pill[三道门 $Psi$ · 三态证据 · 留出增益] #h(0.4em)
  #cover-pill[Qwen3.5-27B · MuJoCo 4.0 · 4×8 GPU] #h(0.4em)
  #cover-pill[带类型弃权]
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
      card(title: [#num(1, color: navy) 感知与提升], accent: navy)[SAM2 双向跟踪 + Set-of-Mark 归属裁决；MoGe-2 度量深度 + 桌面平面标定；Hunyuan3D / SAM3D 水密资产；Stage 2.5 6-DoF SO(3) 跟踪],
      card(title: [#num(2, color: navy) VLM 常识编译 → Factorized IR], accent: navy)[Qwen3.5-27B（vLLM 0.24.0，`enable_thinking: false`，12 帧）；PhaseSpec 候选 + 排序结构先验；静态、与 case 无关的提示；不输出几何、轨迹或拓扑；WF1–WF6 校验],
      card(title: [#num(3) 能力受限 lowering + 证据门控])[承载闭包最大不动点 $"supp"$；三道门 $Psi$、三态 $"obs_ok"$、留出 $Delta_"phys"$ → 模式 $M_i (k)$],
      card(title: [#num(4) 状态转换 · 复检 · 执行])[$Phi_"bridge"$ 射线交接 · 平面分裂手术 · 有界精化器 $K <= 3$ · 单调复检；MuJoCo 4.0 执行；全链路 `01`–`05` 资产导出],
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
    card(title: [求解器无关可容许性 $Psi$（`verify.psi`）], accent: teal)[
      - 只读导出位姿网格 + 有限性标志：凸分解碰撞网格上的半空间 / BVH 向量化 SDF 查询（CPU Open3D · GPU Warp）
      - 穿透 $e_"pen" = 1 / ell_i q_(0.99) {max(0, -min_(j != i) phi_j)}$，$ell_i = "Vol"_i^(1 slash 3)$
      - 悬浮 $e_"float"$：$"gap" > epsilon_c and norm(a - bold(g)) > epsilon_a and not "hand"$ 的帧占比（自由飞行不计；本轮记 NA）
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
      [#pill(color: teal)[MuJoCo 4.0 · CPU · 已注册] \ 刚体、铰接、空心（≤ 48 凸块空腔代理）],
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
      card(title: [#num(3, color: navy) 无提示泄漏], accent: navy)[VLM 提示为静态、与 case 无关的模板；阈值 $(tau_(dot.op), delta, z_alpha)$ 设计为只在与评测不相交的合成校准子集上标定，当前为暂定值。],
      card(title: [#num(4) 共享初始 IR])[`--reuse-proposal`：所有变体复用同一感知 + VLM 提案（Lane F 共享 `cache/r12c` 与 `ir_proposal.json`）；`--cache-only` 只读缓存，消融不触发隐式 GPU 重建。],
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
        $S_"phys" = bold(1)["finite"] exp(-tilde(e)_"pen" - tilde(e)_"float" - tilde(e)_"jump")$（NA 项不计） \
        $S_"recon" = (S_"geo" + S_"phys") / 2$；配对 bootstrap 95% CI（2000 次重采样）与逐 case 胜 / 平 / 负
      ],
    ),
  )
]

// ---------------------------------------------------------------------------
// 9 定量结果：30 case 主表 + 配对检验
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [定量结果：全量 30 case 受控消融（Lane F · 严格 $Psi$）],
  subtitle: [共享冷感知缓存与同一 `ir_proposal.json`；单元格为均值，次行为 95% CI 半宽（bootstrap 2000 次）],
)[
  #{
    set text(size: 9.5pt)
    show table.cell.where(y: 0): set text(fill: white, weight: "bold")
    table(
      columns: (3.2cm, 2.6cm, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 0.85fr, 0.85fr, 1fr, 1fr),
      stroke: none,
      inset: (x: 4pt, y: 2.6pt),
      align: cell-align,
      fill: (x, y) => if y == 0 { navy } else if y == 1 { teal.lighten(88%) } else if calc.even(y) { cardbg } else { white },
      table.header([方法], [成功 / N], [IoU#super[‡]], [SSIM#sub[norm]], [$F_5$], [$S_"geo"$], [$S_"phys"$#super[†]], [$S_"recon"$], [$e_"pen"$], [$e_"jump"$], [L3 占比], [L0 占比]),
      [#strong[Selective] \ #text(size: 7.5pt, fill: slate)[`F/none`]], [29 / 30 \ #text(size: 7.5pt, fill: slate)[1 个 `L0_OOD`]], sub2[0.280][0.271 ± 0.061], ci[0.549][0.011], ci[0.431][0.079], ci[0.404][0.051], ci[0.471][0.120], ci[*0.438*][0.052], [0.247], [0.502], sub2[2.9%][2 / 68], sub2[25.0%][17 / 68],
      [`always_l1` \ #text(size: 7.5pt, fill: slate)[运动学回放]], [28 / 30 \ #text(size: 7.5pt, fill: slate)[1 崩溃 + 1 OOD]], sub2[0.283][0.264 ± 0.064], ci[0.550][0.012], ci[0.438][0.081], ci[0.394][0.056], ci[0.439][0.124], ci[0.416][0.060], [0.247], [0.502], sub2[0.0%][0 / 68], sub2[0.0%][0 / 68],
      [`always_rigid` \ #text(size: 7.5pt, fill: slate)[朴素全体 L3]], [27 / 30 \ #text(size: 7.5pt, fill: amber)[3 崩溃]], sub2[0.188][0.181 ± 0.052], ci[0.532][0.009], ci[0.191][0.054], ci[0.295][0.040], ci[0.485][0.130], ci[0.390][0.060], [0.243], [0.499], sub2[100.0%][58 / 58], sub2[0.0%][0 / 58],
      [`no_cavity` \ #text(size: 7.5pt, fill: slate)[去空心壳]], [29 / 30], sub2[0.280][0.271 ± 0.061], ci[0.549][0.011], ci[0.431][0.079], ci[0.404][0.051], ci[0.471][0.120], ci[0.438][0.052], [0.247], [0.502], sub2[4.4%][3 / 68], sub2[23.5%][16 / 68],
      [`no_refiner` \ #text(size: 7.5pt, fill: slate)[去精化器]], [29 / 30], sub2[0.280][0.271 ± 0.061], ci[0.549][0.011], ci[0.431][0.079], ci[0.404][0.051], ci[0.471][0.120], ci[0.438][0.052], [0.247], [0.502], sub2[2.9%][2 / 68], sub2[25.0%][17 / 68],
    )
  }
  #v(0.08cm)
  #text(size: 8pt, fill: slate)[‡ IoU 首行为有效重建 case 均值；次行把 OOD / 崩溃 case 计 0（均值 ± 95% CI），两种口径结论一致。#h(0.6em) † 严格 `verify.psi`：凸块半空间 SDF 计 $e_"pen"$，弹道 + 支撑速度连续性计 $e_"jump"$；$e_"float"$ = NA，不进入 $S_"phys"$。此口径不与遗留 R11 / W / C 的 $S_"phys"$ 混比（见下页）。]
  #v(0.15cm)
  #set text(size: 9pt)
  #grid(
    columns: (1fr, 1fr, 1.15fr),
    column-gutter: 0.35cm,
    card(title: [配对 · vs `always_rigid`（匹配 N = 27）])[
      - $Delta F_5$ = +0.242 ± 0.090（N = 25，有 3D GT）
      - $Delta S_"geo"$ = +0.111 ± 0.046 · $Delta$IoU = +0.092 ± 0.052
      - #strong[$Delta S_"recon"$ = +0.057 ± 0.022]，22 胜 / 1 平 / 4 负
      - 以上 95% CI 均严格大于 0；另 3 个 case `always_rigid` 崩溃（`0013` · `0023` · `0024`）
    ],
    card(title: [配对 · vs `always_l1`（匹配 N = 30）], accent: navy)[
      - $Delta S_"recon"$ = +0.021 ± 0.023，5 胜 / 24 平 / 1 负；CI 跨 0，重建保真持平
      - `0009_cut_pear_1`：`always_l1` 崩溃（`recon_available=False`），Selective 将 `entity_0` / `entity_2` 判为 `L0_OOD` 并保留重建
      - 反事实可编辑性：`always_l1` 为 0%（第 14 页）
    ],
    card(title: [读表：假设检验结论], accent: amber, bg: amber-bg)[
      - #strong[H1 部分成立]：显著优于 `always_rigid`；对 `always_l1` 仅持平，差异落在可编辑性与崩溃鲁棒性
      - #strong[H3 未在均值上成立]：`no_cavity` 只改变 `0029` 门控（L3 2 → 3）；`no_refiner` 在 `--reuse-proposal` 下持平 0.438（精化仅在门违例时触发）
      - `always_rigid` 的 $S_"phys"$ 0.485 只在 27 个未崩溃 case 上计算
    ],
  )
]

// ---------------------------------------------------------------------------
// 10 8 模式判决分解 + 度量审计
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [判决分解与度量审计：8 种模式 · 带类型 L0],
  subtitle: [Lane F 共 68 个实体（与上页同一运行）；右栏遗留口径单独成表，不与 Lane F 数值混比],
)[
  #{
    set text(size: 9.5pt)
    show table.cell.where(y: 0): set text(fill: white, weight: "bold")
    show table.cell.where(y: 1): set text(fill: white, weight: "bold")
    table(
      columns: (3.6cm, 1.4cm, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
      stroke: none,
      inset: (x: 4pt, y: 3pt),
      align: cell-align,
      fill: (x, y) => if y < 2 { navy } else if y == 2 { teal.lighten(88%) } else if calc.odd(y) { cardbg } else { white },
      table.header(
        table.cell(rowspan: 2)[变体], table.cell(rowspan: 2)[实体],
        table.cell(rowspan: 2)[`L3_AUTONOMOUS`], table.cell(rowspan: 2)[`L2_BRIDGE`], table.cell(rowspan: 2)[`L1_DRIVEN`],
        table.cell(colspan: 5)[`L0` · 带类型弃权],
        [`OOD`], [`LOW_GAIN`], [`INFEASIBLE`], [`UNVERIFIABLE`], [`INCONSISTENT`],
      ),
      [#strong[Selective] `F/none`], [68], sub2[*2*][`0006` · `0007`], [0], [49], sub2[3][`0009` ×2 · `0039`], sub2[1][`0029`], [10], [0], sub2[3][`0004` · `0005` · `0022`],
      [`F/always_l1`], [68], [0], [0], [68], [0], [0], [0], [0], [0],
      [`F/always_rigid`（27 / 30）], [58], [58], [0], [0], [0], [0], [0], [0], [0],
      [`F/no_cavity`], [68], sub2[3][+1 · `0029`], [0], [49], [3], sub2[0][−1 · `0029`], [11], [0], [2],
    )
  }
  #v(0.22cm)
  #grid(
    columns: (1fr, 1.2fr),
    column-gutter: 0.45cm,
    card(title: [判决解读（Lane F · 30 case）])[
      #set text(size: 8.8pt)
      - #strong[L3 = 2]：`0006` / `0007` 刀–苹果通过全部门控与命题 3；$e_"pen"$ = 0.000（`0006`），$e_"jump"$ = 0.073（`0007`）
      - #strong[L1 = 49]：受驱实体（$f != "autonomous"$）按行 2 回放
      - #strong[INCONSISTENT = 3]：严格 `verify.psi` 驱动的带类型降级
      - #strong[OOD = 3]：`0009` 断裂 ×2、`0039` 流体 ×1；`0039` 无重建（`recon_available=False`）
      - #strong[L2 = 0]：MuJoCo 不暴露 `supports_continuum_loaded_handover`（规划中的 Phase 2 Newton / Warp 后端）
      - #strong[UNVERIFIABLE = 0]：30 段视频均有标定内参，未触发
      - #strong[`no_cavity`]：`0029` 的 `entity_1` 失去空腔 / 低增益门控而误升 L3；另有 INFEASIBLE 10 → 11、INCONSISTENT 3 → 2
    ],
    block(
      width: 100%,
      inset: (x: 9pt, y: 6pt),
      radius: 4pt,
      fill: amber-bg,
      stroke: (paint: amber, thickness: 0.9pt, dash: "dashed"),
      {
        block(below: 0.4em)[#pill(color: amber)[遗留口径] #h(0.3em) #text(weight: "bold", fill: amber.darken(15%), size: 10pt)[Hard-9 · warm cache · 不与 Lane F 严格 $Psi$ 混比]]
        set text(size: 8.5pt)
        show table.cell.where(y: 0): set text(fill: white, weight: "bold")
        table(
          columns: (2.7cm, 0.7cm, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
          stroke: none,
          inset: (x: 3pt, y: 2.6pt),
          align: cell-align,
          fill: (x, y) => if y == 0 { slate } else if calc.even(y) { white } else { amber-bg.darken(3%) },
          table.header([方法], [N], [IoU], [SSIM], [$F_5$], [$S_"geo"$], [$S_"phys"^"leg"$], [$e_"pen"^"leg"$], [$S_"recon"^"leg"$], [L0]),
          [`R11/none`], [9], [0.328], [0.569], [0.513], [0.464], [0.902], [0.048], [0.683], [52.9%],
          [`W/none`], [9], [*0.363*], [0.559], [0.507], [0.471], [*0.950*], [*0.013*], [*0.710*], [25.8%],
          [`W/always_l1`], [9], na, na, na, [0.470], [0.618], na, [0.544], na,
          [`W/always_rigid`], [8], [0.131], na, [0.113], [0.257], na, na, [0.417], na,
        )
        v(0.08cm)
        text(size: 7.8pt, fill: slate)[R11 / W / C 运行早于 `verify.psi`（无 `04_simulation/psi.json`），`posthoc_metrics.py` 回退到 MuJoCo 内部接触日志，对运动学 / L0 实体间穿透与速度不连续不可见：$e_"pen"$ = 0.003（区间 0.003–0.048）、$e_"jump"$ = 0.00。Lane F 严格 `verify.psi` 暴露 $e_"pen"$ = 0.247、$e_"jump"$ = 0.502。故 0.902 / 0.950 与上页 0.471 不可比；本表只做同口径配对：W 相对 R11 IoU +10.7%、$e_"pen"$ −73%、$S_"recon"^"leg"$ +0.027。`W/always_rigid` 在 `0023` 崩溃；— 为未记录。]
      },
    ),
  )
]

// ---------------------------------------------------------------------------
// 11 可视化消融：Selective vs always_rigid
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [可视化消融：Selective vs. `always_rigid`],
  subtitle: [同一初始 IR，唯一差别是是否做选择性门控；逐 case 指标来自 Lane F],
)[
  #grid(
    columns: (1.15fr, 1fr),
    column-gutter: 0.45cm,
    stack(
      dir: ttb,
      spacing: 0.15cm,
      fig("assets/ablation_selective_vs_always_rigid.png", height: 10.3cm),
      text(size: 8.5pt, fill: slate)[三行对应 `0005`、`0017`、`0029`：每行对比 Selective 与 `always_rigid`（后者强制全体自主仿真）。],
    ),
    stack(
      dir: ttb,
      spacing: 0.2cm,
      {
        set text(size: 9pt)
        show table.cell.where(y: 0): set text(fill: white, weight: "bold")
        table(
          columns: (auto, 1fr, auto, auto, auto, auto),
          stroke: none,
          inset: (x: 4pt, y: 2.8pt),
          align: cell-align,
          fill: (x, y) => if y == 0 { navy } else if y == 4 { amber-bg.darken(4%) } else if calc.even(y) { cardbg } else { white },
          table.header([case], [场景], [$F_5$ Sel.], [$F_5$ Rigid], [$S_"geo"$ Sel.], [$S_"geo"$ Rigid]),
          [`0005`], [堆叠泡沫块], [*0.636*], [0.333], [*0.536*], [0.407],
          [`0006`], [刀–苹果], [*0.516*], [0.435], [*0.476*], [0.434],
          [`0007`], [刀–苹果], [*0.509*], [0.237], [*0.504*], [0.393],
          [`0009`], [切梨（断裂）], [0.195], [*0.381*], [0.339], [*0.470*],
          [`0010`], [削梨（分裂）], [*0.763*], [0.175], [*0.558*], [0.276],
          [`0017`], [按压玩具], [*0.733*], [0.039], [*0.548*], [0.225],
          [`0019`], [按压塑料袋], [*0.346*], [0.263], [*0.393*], [0.333],
          [`0023`], [卡堆洗牌], na, text(fill: amber)[崩溃], [0.335], text(fill: amber)[崩溃],
          [`0029`], [遮挡杯揭示], [*0.602*], [0.336], [*0.464*], [0.336],
          [`0031`], [双杯换位], [*0.264*], [0.175], [*0.349*], [0.286],
        )
      },
      card(title: [读图], accent: navy)[
        #set text(size: 8.8pt)
        - 倍率：`0017` 18.8×（玩具被弹出画面）、`0010` 4.4×、`0029` 1.8×；`0005` 中 rigid 弹飞顶块，$F_5$ 低 48%
        - 反例 `0009`（断裂）：rigid 的 $F_5$ / $S_"geo"$ 更高；Selective 把两个实体判为 `L0_OOD`，保留重建但不仿真
        - `0023`：rigid 报错 `Unknown release constraint: gripper_card_stack`；Selective $S_"recon"$ 0.354 vs `always_l1` 0.168
        - 30 case 配对：$Delta S_"recon"$ = +0.057 ± 0.022，22 胜 / 1 平 / 4 负
      ],
    ),
  )
]

// ---------------------------------------------------------------------------
// 12 定性展示 I
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [定性展示 I：刚体堆叠与遮挡容器],
  subtitle: [Lane F `F/none` 实测判决与逐 case 指标；每幅为 GT | 重建 双面板],
)[
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 0.4cm,
    case-col("assets/case_0005_brick_fall_2.png", "0005_brick_fall_2", [堆叠泡沫块], color: amber, [IoU 0.400 · $F_5$ 0.636 · $S_"geo"$ 0.536 · $S_"recon"$ 0.478])[
      - 模式：`L0_INCONSISTENT` + `L0_INFEASIBLE`，无 L3
      - 三态证据门捕获观测与推演不一致，拒绝自主仿真
      - `always_rigid` 弹飞顶块：$F_5$ 0.333、$S_"geo"$ 0.407（$F_5$ −48%）
    ],
    case-col("assets/case_0029_cups_uncover_object.png", "0029_cups_uncover_object", [遮挡杯揭示], color: navy, [IoU 0.222 · $F_5$ 0.602 · $S_"geo"$ 0.464 · $S_"recon"$ 0.359])[
      - 模式：`L1` ×2 · `L0_LOW_GAIN`（留出增益门，`entity_1`）· `L0_INFEASIBLE`
      - `no_cavity` 使 `entity_1` 误升 L3（L3 2 → 3），而 30 case 平均几何变化不足 0.001
      - $F_5$ 为 `always_rigid` 的 1.8 倍（0.602 vs 0.336）
    ],
    case-col("assets/case_0031_cups_change_position.png", "0031_cups_change_position", [双杯换位], [IoU 0.167 · $F_5$ 0.264 · $S_"geo"$ 0.349 · $S_"recon"$ 0.180])[
      - 模式：`L1_DRIVEN` ×3，换位全程受驱回放
      - 保留空心杯空腔与双夹钳对齐：$F_5$ 比 `always_rigid` 高 51%（0.264 vs 0.175）
      - 绝对分数仍低（$S_"recon"$ 0.180）
    ],
  )
  #v(1fr)
  #card(title: none, accent: teal)[
    #set text(size: 9.5pt)
    #strong[共同模式]：证据不足时门控降级为带类型 L0 或受驱 L1，而不是强行自主仿真；三个 case 上 `always_rigid` 的 $F_5$ 均更低。
  ]
]

// ---------------------------------------------------------------------------
// 13 定性展示 II
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [定性展示 II：拓扑分离、弹性按压与遮挡极限],
  subtitle: [超出当前后端能力的部分保持受驱回放或列缺失 token，不强行仿真；感知极限如实报告],
)[
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 0.4cm,
    case-col("assets/case_0010_peel_pear_1.png", "0010_peel_pear_1", [拓扑分离], color: amber, [IoU 0.357 · $F_5$ 0.763 · $S_"geo"$ 0.558 · $S_"recon"$ 0.286])[
      - 零泄漏 `tracks.json` 自动检出 `entity_2` 为 `derived_event_object`（`fission_split`，母体 `entity_1`，事件帧 25）
      - 模式：`L1_DRIVEN` ×3；$F_5$ 为 `always_rigid` 的 4.4 倍（0.763 vs 0.175）
    ],
    case-col("assets/case_0017_press_toy_2.png", "0017_press_toy_2", [弹性按压], [IoU 0.359 · $F_5$ 0.733 · $S_"geo"$ 0.548 · $S_"recon"$ 0.673])[
      - 模式：`L1_DRIVEN` ×2；$e_"pen"$ = 0.000
      - 撤手回弹的自主仿真需 `continuum_loaded_handover`（Newton VBD 层，未注册）
      - `always_rigid` 下玩具弹出画面：$F_5$ 0.039（18.8×）
    ],
    case-col("assets/case_0019_press_plastic_bag_1.png", "0019_press_plastic_bag_1", [遮挡极限], color: navy, [IoU 0.291 · $F_5$ 0.346 · $S_"geo"$ 0.393 · $S_"recon"$ 0.668])[
      - 模式：`L1_DRIVEN` ×1
      - 诚实边界：夹钳重度遮挡使感知只得到 1 个实体，袋体与盖子未拆分
      - 需要 Phase 2 子实体逻辑归属（`attached_part`）+ 盖铰链
    ],
  )
  #v(1fr)
  #card(title: [运行成本（集群实测 · Qwen3.5-27B · vLLM 0.24.0）], accent: slate)[
    #set text(size: 8.8pt)
    #grid(
      columns: (1fr, 1fr, 1fr),
      column-gutter: 0.4cm,
      [`F/none`（缓存推理 + 门控 + MuJoCo + Blender 渲染，N = 30）：334.0 ± 67.2 s / case，中位 255.0 s（49–745 s）；9,725 ± 1,291 tokens / case],
      [`C/none`（全冷启动 SAM2 + MoGe-2 + Hunyuan3D + VLM + MuJoCo + 渲染，N = 29）：504.4 ± 60.1 s，中位 422.4 s；9,182 ± 1,469 tokens / case],
      [吞吐：238 次计分运行、16 组 lane / mode，4×8 GPU 约 1.2 h 墙钟完成，启动后零人工干预],
    )
  ]
]

// ---------------------------------------------------------------------------
// 14 反事实物理保真度
// ---------------------------------------------------------------------------
#slide(
  kicker: "结果",
  title: [反事实物理保真度：L3 自主响应 vs. 运动学冻结],
  subtitle: [对同一重建场景施加干预（`scripts/counterfactual_demo.py`，MuJoCo EGL，30 FPS 下 90 步，第 15 帧施加）],
)[
  #set text(size: 9.5pt)
  #grid(
    columns: (1.75fr, 1fr),
    column-gutter: 0.45cm,
    grid(
      columns: (auto, 1fr, 1fr),
      column-gutter: 0.25cm,
      row-gutter: 0.25cm,
      align: (right + horizon, center + horizon, center + horizon),
      [],
      text(weight: "bold", fill: teal)[Selective · L3 自主响应],
      text(weight: "bold", fill: amber)[`always_l1` · 运动学冻结],
      text(weight: "bold", fill: navy)[外部冲量 \ #text(size: 8pt, fill: slate)[X 向 1.5 m/s \ 第 89 帧]],
      fig("assets/cf_0006_impulse_selective.png", height: 4.45cm),
      fig("assets/cf_0006_impulse_always_l1.png", height: 4.45cm),
      text(weight: "bold", fill: navy)[撤除支撑 \ #text(size: 8pt, fill: slate)[地面下移 0.5 m \ 第 18 帧]],
      fig("assets/cf_0006_remove_support_selective.png", height: 4.45cm),
      fig("assets/cf_0006_remove_support_always_l1.png", height: 4.45cm),
    ),
    stack(
      dir: ttb,
      spacing: 0.22cm,
      card(title: [源场景 `0006_cut_apple_3` · L3 旗舰], accent: navy)[
        #fig("assets/case_0006_cut_apple_3.png", height: 2.4cm)
        #v(0.05cm)
        #text(size: 8.5pt)[`entity_0`（1 / 2）为 L3：通过全部门控与命题 3，$e_"pen"$ = 0.000；$S_"recon"$ 0.653]
      ],
      {
        set text(size: 9pt)
        show table.cell.where(y: 0): set text(fill: white, weight: "bold")
        table(
          columns: (auto, 1fr, auto, auto),
          stroke: none,
          inset: (x: 4pt, y: 3pt),
          align: cell-align,
          fill: (x, y) => if y == 0 { navy } else if calc.even(y) { cardbg } else { white },
          table.header([case], [扰动], [Selective], [`always_l1`]),
          [`0006`], [冲量], [*9.71 cm*], [0.00 cm],
          [`0006`], [撤支撑], [*52.78 cm*], [0.00 cm],
          [`0007`], [冲量], [*13.31 cm*], [0.00 cm],
          [`0007`], [撤支撑], [*53.20 cm*], [0.00 cm],
        )
        v(0.05cm)
        text(size: 8pt, fill: slate)[最大位移 Δpos；`always_l1` 的物理可编辑性为 0%。]
      },
      card(title: [口径说明], accent: amber, bg: amber-bg)[
        #set text(size: 8.3pt)
        推演与面板基于 MuJoCo 碰撞代理几何，不是外观级重渲染；反事实没有 GT，数值只说明自主物理可编辑，不代表预测精度。撤支撑位移量级与地面下移 0.5 m 一致。$S_"cf"$ / $S_"twin"$ 全量计分列入路线图。
      ],
    ),
  )
]

// ---------------------------------------------------------------------------
// 15 诚实边界、路线图与总结
// ---------------------------------------------------------------------------
#slide(
  kicker: "总结",
  title: [诚实边界、路线图与 Q&A],
  subtitle: [先声明尚未成立的部分；路线图为拟议阶段，按能力门控逐步解锁],
)[
  #set text(size: 9.5pt)
  #grid(
    columns: (1.1fr, 1fr),
    column-gutter: 0.5cm,
    card(title: [当前诚实边界（实测）], accent: amber, bg: amber-bg)[
      - #strong[保真持平]：对 `always_l1` 的 $Delta S_"recon"$ = +0.021 ± 0.023，CI 跨 0；优势在反事实可编辑性与崩溃鲁棒性
      - #strong[H3 未分离]：`no_cavity` 仅改变 `0029` 门控；`no_refiner` 在 `--reuse-proposal` 下持平 0.438
      - #strong[判决覆盖]：L3 仅 2 / 68；`L2_BRIDGE` = 0、`L0_UNVERIFIABLE` = 0，两类判决未在本基准上被行使
      - #strong[$e_"float"$ = NA]：共享手部检测器未接入，$S_"phys"$ 只含 $e_"pen"$ 与 $e_"jump"$
      - #strong[感知极限]：`0019` 重度遮挡只得到 1 个实体；阈值仍为暂定（跨仿真器合成标定未完成）
      - #strong[范围]：Newton 1.0 未注册；DexYCB / HOI4D / PhysTwin 未评测，结论仅限 MVOIK-4D
    ],
    stack(
      dir: ttb,
      spacing: 0.18cm,
      phase(1, [校准与去偏], [合成阈值标定；共享手部检测器接入 $e_"float"$；子实体逻辑归属 + 盖铰链], color: amber),
      phase(2, [Newton 1.0 接入], [MJWarp 批量 CV 折与反事实探针；暴露 `supports_continuum_loaded_handover`，解锁 L2], color: teal),
      phase(3, [高阶升级], [VBD 层 `continuum_loaded_handover`；`nonplanar_interface` 估计器（T4）], color: navy),
      phase(4, [外部验证], [DexYCB / HOI4D / PhysTwin；$S_"twin"$ + AURC；非复用提案下重测 `no_refiner`], color: slate),
    ),
  )
  #v(1fr)
  #block(width: 100%, inset: (x: 12pt, y: 8pt), radius: 4pt, fill: navy)[
    #set text(fill: white, size: 9.5pt)
    #grid(
      columns: (1fr, 1fr, 1fr, auto),
      column-gutter: 0.45cm,
      align: horizon,
      [#text(fill: rgb("#5EEAD4"), weight: "bold")[选择性，而非全量] \ 68 个实体逐区间判决：L3 2 个、L1 49 个、带类型 L0 17 个],
      [#text(fill: rgb("#5EEAD4"), weight: "bold")[物理优先，射线一致] \ 对 `always_rigid`：$Delta S_"recon"$ = +0.057 ± 0.022，22 胜 / 1 平 / 4 负],
      [#text(fill: rgb("#5EEAD4"), weight: "bold")[可编辑、可审计] \ L3 反事实位移 9.71–53.20 cm，`always_l1` 恒为 0；严格 $Psi$ 暴露遗留口径掩盖的穿透与跳变],
      text(size: 26pt, weight: "bold", fill: white)[Q & A],
    )
  ]
  #v(0.12cm)
  #text(size: 8.5pt, fill: slate)[致谢：感谢 MVOIK-4D 基准作者，以及 MuJoCo、Newton、SAM2、MoGe、Hunyuan3D、SAM3D、Qwen 与 vLLM 开源社区；感谢 4×8 GPU 计算资源支持。]
]
