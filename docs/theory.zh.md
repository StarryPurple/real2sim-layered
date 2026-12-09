# 理论架构

状态：演进中的工作理论（分层规范见 [docs/AGENTS.md](AGENTS.md)；现役实现见 [docs/architecture.zh.md](architecture.zh.md)；中英双语 Typst 论文理论稿位于 [paper/theory.typ](../paper/theory.typ) 与 [paper/theory.zh.typ](../paper/theory.zh.typ)）。

## 1. 问题定义

给定一段观测动态多物体交互的单目 RGBA 视频 $V = \{I_1, \dots, I_T\}$（在时刻 $t$ 仅允许读取因果前缀 $V_{1:t}$），目标是重建一个可执行、可施加外力扰动且具物理一致性的 4D 混合仿真场景：

$$
\mathcal{S} = \bigl(\mathcal{G}_{\mathrm{IR}},\, \mathcal{A},\, \Theta,\, X_{1:T},\, M_{1:T}\bigr),
$$

其中 $\mathcal{G}_{\mathrm{IR}}$ 为引擎无关的**因子化多视角物理场景图**（`FactorizedSceneIR`），$\mathcal{A}$ 为解耦的外观与碰撞资产（含预剖分子体、内部雕刻空腔壳体与粗连续体笼），$\Theta$ 为离散材料档位与校准物理参数，$X_{1:T}$ 为连续状态轨迹，$M_{1:T}$ 为逐实体、逐区间的执行模式。核心零样本评测锚定 **MVOIK-4D**（`with_gt`，$n = 30$ 场景）。

现有单目 4D 范式在复合多物体交互上存在三类结构性失效：

- **纯视觉 4D 表征**（`HAT-4D`、`Topo-4DGS`）只拟合观测外观而缺乏运动方程、接触力与自主前滚能力；在 $80\%$ 前缀截断续演、外力扰动及脱离人工纠错（`HIF=0`）时显著退化。
- **非分层 Real2Sim 与可变形网格重建管线**（全局刚体仿真，以及支持可变形网格序列与直接顶点形变的 `OVOW`，`arXiv:2606.31388v1`）分别受限于两类结构短板：全局刚体管线隐含单一刚体、拓扑不变与无条件开物理假设，在拓扑裂解时发散、将柔性子部件（如背包背带）刚体化并在封闭空腔中死锁；`OVOW` 虽支持顶点级形变网格序列重建，但缺乏自主前向物理续演、按需分层激活门控，以及面向拓扑分裂与封闭空腔的条件物理验证。
- **单次前向 VLM 与单物理场估计器**（`PhysVerse`、盲测零样本 VLM）难以捕捉离散拓扑/包含事件，且在被迫落入互斥单标签时表现出严重盲目自信（本地 `Qwen3.5-4B` 探针在错判样本上置信度仍达 $0.95$）。

## 2. 双平面正交 Entity/Part 场景中间表征

### 定义 1（因子化多视角场景图）

真实物理交互是正交物理属性的交叉乘积，且同一物理装配体在不同物理视角下具有不同自然粒度。我们将场景表示为 **Entity $\to$ Part** 双层结构 $\mathcal{G}_{\mathrm{IR}} = (\mathcal{E}, \mathcal{P}, \mathcal{C}_{\mathrm{IR}}, \mathcal{W})$，含实体集 $\mathcal{E} = \{e_1, \dots, e_N\}$、不交部件划分 $\mathcal{P} = \bigsqcup_{i=1}^{N} \mathcal{P}(e_i)$、力学约束集 $\mathcal{C}_{\mathrm{IR}}$ 与交接窗口集 $\mathcal{W}$，并在两个严格分离的平面上因子化：

| 平面 | 轴 | 默认粒度 | 正交取值域 |
| :--- | :--- | :--- | :--- |
| **平面 I（物理本体）** | **拓扑与连通**（$\tau_i$） | Entity 及跨实体边 | $\{\text{intact}, \text{detachable\_coupling}, \text{fission\_split}, \text{articulated\_joint}, \text{merging\_adhesion}\}$ |
| **平面 I（物理本体）** | **本构力学**（$\kappa_{i,j}$） | Part $p_{i,j} \in \mathcal{P}(e_i)$ | $\{\text{rigid}, \text{elastic\_solid}, \text{flexible\_1d\_2d}, \text{plastic\_or\_fracture}, \text{fluid\_or\_multiphysics}\}$ |
| **平面 I（物理本体）** | **接触与界面**（$\eta_{i,j}$） | Part 及内部边 | $\{\text{convex\_hull}, \text{hollow\_cavity}, \text{boundary\_attachment}, \text{friction\_support}\}$ |
| **平面 I（物理本体）** | **驱动与施动者**（$f_i(t)$） | Entity $\times$ 区间 | $\{\text{autonomous}, \text{agent\_grasp}, \text{tool\_mediated}, \text{self\_actuated}\}$ |
| **平面 II（观测认知）** | **视觉可观测度**（$o_i(t)$） | Entity $\times$ 区间 | $\{\text{fully\_visible}, \text{contact\_occluded}, \text{enclosed\_unobserved}\}$ |
| **平面 II（控制决策）** | **派生激活态**（$M_i(t)$） | Entity $\times$ 区间 | 派生值：$\{\mathrm{L0}_{\mathrm{OOD}}, \mathrm{L0}_{\mathrm{LG}}, \mathrm{L0}_{\mathrm{INF}}, \mathrm{L1}, \mathrm{L2}, \mathrm{L3}\}$ |

以异质刚柔解脱（`bag_detach`）为例：背包实体 $e_{\mathrm{bag}}$ 在拓扑视角 $\tau$ 下是**单一可分离实体**（与载体间为 `detachable_coupling`，内部永不断裂），在形变本构视角 $\kappa$ 下则拆为刚性/高刚度 `shell_body` 与 `flexible_1d_2d` 背带部件，并由持久 `boundary_attachment` 约束固结。数据集自带的 `PhysicalRegime` 仅作外部评测分层标签，退出内部路由表征。

### 定义 2（引擎无关力学原语与能力降阶）

$\mathcal{C}_{\mathrm{IR}}$ 中每条约束均采用经典力学与连续介质力学原语，杜绝特定仿真器方言：

$$
\begin{aligned}
\text{\texttt{bilateral\_coupling}}: &\quad g(q_A, q_B) = \mathbf{0} \in \mathbb{R}^6 \quad (t < t_{\mathrm{rel}}), \\
\text{\texttt{cohesive\_interface}}: &\quad g_{\mathrm{coh}}(q_{p_1}, q_{p_2}) = \mathbf{0} \quad (t < t_{\mathrm{fis}}), \\
\text{\texttt{boundary\_attachment}}: &\quad \mathbf{x}_v(t) = R_A(t)\,\bar{\mathbf{x}}_v + \mathbf{p}_A(t), \quad \forall v \in \mathcal{V}_{\mathrm{pin}}, \\
\text{\texttt{revolute/prismatic\_joint}}: &\quad q_J \in [q_{\min}, q_{\max}] \text{ along axis } \hat{\mathbf{a}}, \\
\text{\texttt{pairwise\_contact\_exclusion}}: &\quad \mathcal{M}_{\mathrm{excl}}(t) \ni (p_A, p_B) \text{ for } t \in W_k, \\
\text{\texttt{hollow\_shell\_collider}}\ (\mathcal{H}_{\mathrm{cav}}): &\quad \Omega_{\mathrm{shell}} = \Omega_{\mathrm{outer}} \setminus \Omega_{\mathrm{inner}}.
\end{aligned}
$$

物理后端 $\mathcal{B}$ 显式声明能力集 $(\mathcal{K}_{\mathcal{B}}, \mathcal{U}_{\mathcal{B}})$。降阶编译 $\mathcal{L}_{\mathcal{B}}: \mathcal{G}_{\mathrm{IR}} \to \mathcal{S}_{\mathcal{B}}$ 当且仅当 $\mathcal{K}(\mathcal{G}_{\mathrm{IR}}) \subseteq \mathcal{K}_{\mathcal{B}}$ 且 $\mathcal{U}(\mathcal{G}_{\mathrm{IR}}) \subseteq \mathcal{U}_{\mathcal{B}}$ 时执行；超域实体要么快速失败，要么显式弃权至 $\mathrm{L0}_{\mathrm{OOD}}$。

## 3. 因果五阶段行为决策状态机

每个实体严格在因果前缀观测 $V_{1:t}$ 上执行有界五阶段闭环：

1. **Stage 1（前缀感知与多视角部件分解）**：冻结的 $0.3\text{B}\text{--}4\text{B}$ 专用感知与 3D 引擎（`SAM2`/`SAM3`、`MoGe`、`SAM 3D Objects` 或 `Hunyuan3D-2` + `PartField`）从 $V_{1:t}$ 提取掩码、轨迹、度量深度、3D 资产 $\mathcal{A}$ 与 Entity/Part 图。
2. **Stage 2（资格门控 $\mathrm{N1}\text{--}\mathrm{N3}$）**：
   - $\mathrm{N1}(e_i) \iff \forall p \in \mathcal{P}(e_i),\ \kappa_p \in \mathcal{K}_{\mathcal{B}}$；不满足则直接退出为 $\mathrm{L0}_{\mathrm{OOD}}$。
   - $\mathrm{N2}(e_i, t) \iff \neg\mathrm{carrier}(e_i) \land \bigl(f_i(t) \notin \{\text{agent\_grasp}, \text{tool\_mediated}\} \lor \mathrm{N3}(e_i, t)\bigr)$；受控区间留在 $\mathrm{L1}$。
   - $\mathrm{N3}(e_i, t)$ 在释放、裂解起始、受压形变或无刚体推开位移的反常遮挡时触发。
3. **Stage 3（正交 IR 编译与后端降阶）**：免训练零样本 VLM 推理器实例化 $\mathcal{G}_{\mathrm{IR}}^{(0)}$，并经 $\mathcal{L}_{\mathcal{B}}$ 降阶编译。
4. **Stage 4（交接奇点桥接 $\mathrm{L2}: \Phi_{\mathrm{bridge}}$ 与竞争式空腔雕刻 $\mathcal{H}_{\mathrm{cav}}$）**：
   - *可观测度加权的 1-D 相机射线深度校准*（作用于空白窗 $W_k = [t_k^-, t_k^+]$）：

$$
\mathbf{p}_i(\lambda) = \mathbf{c}_{\mathrm{cam}} + \lambda \mathbf{r}_i, \qquad
\lambda^\star = \arg\max_{\lambda \in \Lambda_{\mathrm{feas}}} \Bigl[ w(o_i)\,\mathrm{IoU}_{\mathrm{in}}(\mathbf{p}_i(\lambda)) + \bigl(1 - w(o_i)\bigr)\,S_{\mathrm{contact}}(\mathbf{p}_i(\lambda)) \Bigr],
$$

   其中 $w(\text{fully\_visible}) = 1.0$、$w(\text{contact\_occluded}) = 0.35$、$w(\text{enclosed\_unobserved}) = 0.0$。
   - *部件一致的速度去尖峰与刚体杠杆臂补偿*：

$$
\hat{\mathbf{v}}_i = \operatorname{median}_{s \in \mathcal{W}_{\mathrm{pre}}} \frac{\mathbf{p}_i(s + \Delta t) - \mathbf{p}_i(s)}{\Delta t} + \boldsymbol{\omega}_{\mathrm{carrier}} \times \mathbf{r}_{\mathrm{lever}}.
$$

   - *超时有界净空门控与事务式状态回写*：在 $(p_A, p_B) \in \mathcal{M}_{\mathrm{excl}}$ 屏蔽下验证 $\phi_{AB}(q_t) \ge \epsilon(r_{\mathrm{cam}})$ 于 $\Delta n \le N_{\max}$ 步内达标；通过则经 `inject_state` 写回 $(q^\star, \dot{q}^\star)$，超时或失稳则回滚快照并退出为 $\mathrm{L0}_{\mathrm{INF}}$。
   - *竞争式 $\mathcal{H}_{\mathrm{cav}}$*：当出现无刚体推开位移的 `contact_occluded` / `enclosed_unobserved` 反常遮挡时，`hollow_shell_collider` 与 `convex_hull` 在前缀容纳诊断上直接竞争。
5. **Stage 5（遮挡感知反事实校验 $\Delta_{\mathrm{phys}}$ 与有界诊断闭环）**：
   - 在匹配初态与时域 $I_k$ 上比较运动学回放与自主物理前滚：

$$
\Delta_{\mathrm{phys}}(I_k) = \mathcal{L}_{\mathrm{kin}}(I_k) - \mathcal{L}_{\mathrm{phys}}(I_k).
$$

   可见区间评估输入视角轮廓与接触残差；`enclosed_unobserved` 区间改用物理可行性先验（无穿模、支撑守恒）与因果重出视野一致性。
   - *仿真器验证迭代纠错器*（$r = 0, \dots, K$，$K \in \{2, 3\}$）：

$$
\mathcal{G}_{\mathrm{IR}}^{(r+1)} = \mathcal{R}_{\mathrm{VLM}}\!\Bigl(\mathcal{G}_{\mathrm{IR}}^{(r)},\, \mathbf{d}\bigl(\mathcal{L}_{\mathcal{B}}(\mathcal{G}_{\mathrm{IR}}^{(r)})\bigr)\Bigr),
$$

   一旦一致性谓词 $\Psi(\mathbf{d}) = 1$（穿模、悬浮率、交接速度跳变在阈值内，无空腔冲突且无求解器告警）即终止。最终模式提交规则：

$$
M_i(I_k) = \begin{cases}
\mathrm{L3} & \text{if } \Psi(\mathbf{d}^{(r^\star)}) = 1 \text{ and } \Delta_{\mathrm{phys}}(I_k) > \delta, \\
\mathrm{L0}_{\mathrm{LG}} & \text{if } \Psi(\mathbf{d}^{(r^\star)}) = 1 \text{ and } \Delta_{\mathrm{phys}}(I_k) \le \delta, \\
\mathrm{L0}_{\mathrm{INF}} & \text{if } \Psi(\mathbf{d}^{(K)}) = 0 \text{ or clearance fails.}
\end{cases}
$$

## 4. 模型规模非对称性与免训练验证优先

- **专用感知与 3D/部件主干（$0.3\text{B}\text{--}4\text{B}$，冻结）**：`SAM2`、`MoGe`、`SAM 3D Objects` / `Hunyuan3D-2` 与 `PartField` 天然落在 $0.3\text{B}\text{--}4\text{B}$ 区间（与 $\pi_{0.5}$ 等专任务预训练具身策略同量级），承担密集跟踪与单图 3D 前馈几何重建。
- **开放世界物理推理与诊断纠错器（主力 $\ge 27\text{B}$，附 $4\text{B} / 9\text{B} / 27\text{B}$ 尺度曲线）**：离线按场景因子化不受 $50\text{ Hz}$ 真机硬实时限制，且盲测 $4\text{B}$ 零样本已证伪。主实验采用免微调 `Qwen3.5-27B`，并同步测绘 $4\text{B} / 9\text{B} / 27\text{B}$ 曲线以检验 $K \in \{2, 3\}$ 物理诊断能否救回小模型误判。
- **证伪前不引入快层动力学神经网络训练**：解析式 $\Phi_{\mathrm{bridge}}$ 与显式仿真器方程替代快层流匹配网络；仅在 $\mathbf{H1}\text{--}\mathbf{H3}$ 零样本通过后，才将闭环验证轨迹蒸馏至 $4\text{B}\text{--}9\text{B}$ 作为可选加速后续。

## 5. 可证伪假设与防泄漏实验协议

- **A1（因子化表达充分性）**：双平面正交轴与 Entity/Part 原语无需中途重剖分即可表达解脱、裂解、包含、铰接与异质刚柔运动 —— *证伪条件*：在有效部件几何下复合场景仍发散或死锁。
- **A2（交接盆地可控性）**：可观测度加权 $\Phi_{\mathrm{bridge}}$（含 $\boldsymbol{\omega}\times\mathbf{r}$ 去尖峰与状态回写）将切换送入求解稳定盆地 —— *证伪条件*：相对直接切换未降低速度跳变或损害留出视角 IoU。
- **A3（诊断闭环消歧有效性）**：结构化物理诊断在 $K \le 3$ 轮内纠正单次 VLM 盲目自信 —— *证伪条件*：相对 $K = 0$ 未提升物理一致性或留出 IoU。
- **H1–H3 *（待验证假设）***：（$\mathbf{H1}$）双轨全面优于 `HAT-4D (HIF=0)`、`OVOW + physics` 与全局刚体；（$\mathbf{H2}$）正交 Entity/Part 在复合交互上优于单维五选一路由；（$\mathbf{H3}$）移除 $\Phi_{\mathrm{bridge}}$、$\mathcal{H}_{\mathrm{cav}}$、Worthiness 门控或 $K \in \{0, 1, 2\text{--}3\}$ 均导致稳定性与续演退化。
- **防泄漏双轨评测（`MVOIK-4D/with_gt`，$n = 30$；6 具名夹具快速门禁）**：*Track A（$100\%$ 全片重建）*报告留出视角 `eval_0..eval_3` 的 IoU/PSNR/LPIPS、归一化最大穿模、悬浮率、交接速度跳变、冲量存活率与 $\mathrm{L0}$ 三态记账；*Track B（$80\%$ 前缀续演）*将全部推理严格限定于 $V_{1:0.8T}$（由尾帧破坏不变性测试锁定），按固定血统匹配与缺块惩罚评分。推理全程剥离样本名、真值机制标签与留出视角。

## 6. 证据与修订轨迹

- **实证记录**：[.agents/records/](../.agents/records/README.zh.md)。
- **决策与证伪笔记**：[.agents/notes/](../.agents/notes/README.zh.md)。
- **Typst 双语论文草稿（`i18n-en-zh`）**：[paper/theory.typ](../paper/theory.typ)、[paper/theory.zh.typ](../paper/theory.zh.typ)、[paper/theory.i18n.yaml](../paper/theory.i18n.yaml) 与 [paper/references.bib](../paper/references.bib)。
