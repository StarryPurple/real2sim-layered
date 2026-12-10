# Selective Real2Sim：面向单目 4D 交互的证据门控物理

> **阅读指引。** `---` 以上：一分钟概览。`---` 以下：指导实现的闭合形式规范。完整证明与定位见 [paper/theory.zh.typ](../paper/theory.zh.typ)（[EN](../paper/theory.typ)）；已交付代码与 schema 见 [architecture.zh.md](architecture.zh.md)。

## 极简概览

**核心命题。** 单目手–物视频不足以唯一确定可执行的物理场景：人手作用力不可观测，深度沿相机射线存在歧义，物体会分裂或被包裹，每个求解器只覆盖部分物理。因此 Real2Sim 只仿真能用未参与拟合的证据加以辩护的部分。**Selective Real2Sim** 为每个实体在每个交互区间指定一种模式（运动学回放、受驱回放、交接桥接、自主仿真）或一个带类型的弃权码。

**三道门**守护自主物理：

1. **可容许性 $\Psi$**：在导出网格上做与求解器无关的穿透、悬浮及与质量无关的能量跳变检查。
2. **三态证据 $\mathrm{obs\_ok}$**：未知证据判为 `UNVERIFIABLE`，从不视作一致。
3. **留出增益 $\Delta_{\mathrm{phys}}$**：在拟合时被掩去的帧上，物理推演必须优于运动学插值。

**两个算子**把运动学证据转为动力学状态：$\Phi_{\mathrm{bridge}}$ 在每条标定射线上、于能量界约束下求解 SDF 可行深度；界面手术在守恒质量与动量的前提下分裂母体。

**能力门控升级。** `MuJoCo` 为 CPU 层；`Newton 1.0`（Warp + MJWarp + VBD）为 GPU 高性能与跨求解器层。带载荷连续体交接（`ContinuumHandoverState`）与非平面削皮或切割（`InterfaceSurgeryProtocol`）是一等扩展接口：v1 检测并记录缺失能力，待覆盖该能力的后端注册后即升级。

**评测**把重建保真度 $S_{\mathrm{recon}}$ 与孪生可信度 $S_{\mathrm{twin}}$ 分开，以风险–覆盖（`AURC`）在全部 30 个 MVOIK-4D `with_gt` case、DexYCB、HOI4D、PhysTwin 与跨模拟器合成集上评分。VLM 以排序假设的形式提供阶段与结构先验，物理拥有否决权。

![Selective Real2Sim 核心架构](figures/fig_mainline.png)

---

# 形式规范

## 1. 问题

由单目 RGB(A) 视频 $V=\{I_t\}_{t=1}^{T}$ 重建 $\mathcal S=(\mathcal G_{\mathrm{IR}},\Theta,X_{1:T},M,A)$：场景 IR、物理参数、轨迹、按“实体 × 区间”给出的模式与原因映射 $M$（定义 2），以及孪生可信度 $A$（§6）。重建使用完整视频，从不预测未观测的人类意图；拟合、门控与评测三类证据两两不相交（§4.3）。

## 2. Factorized Scene IR

**定义 1.** $\mathcal G_{\mathrm{IR}}=(\mathcal E,\mathcal P,\mathcal R,\mathcal C,\mathcal E_{\mathrm{ev}},\mathcal H,\mathcal W)$：

- $\mathcal E$：实体。部件 $p\in\mathcal P$ 带有归属 $\pi(p)$、本构类 $\kappa(p)\in\{\texttt{rigid},\texttt{elastic\_solid},\texttt{flexible\_1d\_2d},\texttt{plastic\_or\_fracture},\texttt{fluid\_or\_multiphysics}\}$、界面 $\iota(p)\in\{\texttt{solid},\texttt{hollow}\}$、水密几何 $\Omega_p$ 与参数 $\theta_p$。
- $\mathcal R$：无环所有权 $\rho(e)\in\{\texttt{indep},\texttt{attached}(e',c),\texttt{derived}(e',ev)\}$。
- $\mathcal C$：带时段的约束 `bilateral_coupling`、`cohesive_interface`、`boundary_attachment`、`revolute`、`prismatic`。接触豁免只存在于 $\Phi_{\mathrm{bridge}}$ 内部。
- $\mathcal E_{\mathrm{ev}}$：带父体与子体的 `fission`、`grasp_engage`、`grasp_release`、`occlusion_reveal`、`field_entry` 事件。
- $\mathcal H$（`PhaseSpec`）：划分 $[0,T]$ 的区间 $I_1,\dots,I_n$，附受力 $f\in\{\texttt{autonomous},\texttt{agent\_grasp},\texttt{tool\_mediated},\texttt{self\_actuated}\}$、可观测性 $o\in\{\texttt{fully\_visible},\texttt{contact\_occluded},\texttt{enclosed\_unobserved}\}$ 与支撑 $s\in\{\texttt{observed},\texttt{disproved},\texttt{unknown}\}$ 三张表。
- $\mathcal W$：交接窗 $W_k=[t_k^-,t_k^+]$，每个“受驱→自主”边界恰有一个。

**良构条件。** 事件时刻都是区间边界；`derived` 子体只在 $\tau_{\mathrm{ev}}$ 之后存在，此前其物质属于母体；约束生效期间两端实体都存活。`derive_topology` 由 $(\mathcal C,\mathcal E_{\mathrm{ev}},\mathcal R)$ 确定性地计算拓扑；VLM 从不输出拓扑。

## 3. 能力、后端与扩展接口

**覆盖。** $\mathcal K(e)=\{\kappa(p):\pi(p)=e\}$；$\mathcal U(e)$ 包含触及 $e$ 的约束类型，以及 `hollow_shell`、`continuum_loaded_handover`、`nonplanar_interface` 三个能力 token。后端 $\mathcal B$ 声明 $(\mathbb K_{\mathcal B},\mathbb U_{\mathcal B})$，当且仅当 $\mathcal K(e)\subseteq\mathbb K_{\mathcal B}\wedge\mathcal U(e)\subseteq\mathbb U_{\mathcal B}$ 时覆盖 $e$。

**分层。** `MuJoCo` 3.x（CPU：刚体、铰接、空心）与 `Newton 1.0`（GPU：MJWarp 承担 CV 折与反事实探针的批量推演；VBD 承担形变体）。每个实体下降到能覆盖它的最低层。求解器私有机制留在 lowering 之下，$\Psi$ 只读导出网格，因此判决可跨层比较。

**受限支撑。** 当且仅当两实体由持久约束或 `attached` 所有权相连，或 $a$ 占据 $e$ 的空心部件时，$(e,a)\in\mathrm{LB}$。令 $S_0$ 为被覆盖的实体，$S_{j+1}=\{e\in S_j:\forall a,(e,a)\in\mathrm{LB}\Rightarrow a\in S_j\}$，极限 $\mathrm{supp}$ 在 $|\mathcal E|$ 步内达到；弃权只沿 LB 传播。$\mathrm{supp}$ 之外仅有接触邻接的实体，若有几何代理与运动学估计，则作为单向规定轨迹碰撞体加入；否则略去并写入诊断。

**升级。** 未被覆盖的实体判为 `(L0, OOD)` 并列出缺失 token。注册覆盖该能力的后端后，在 IR 不变的前提下重新执行判决。

**`ContinuumHandoverState`** $=(X,u,\dot u,\mathcal Q)$：静息网格、节点位移与速度、来源记录。每个提供方都必须给出与射线一致、且通过 $\Psi$（含能量界）的形状。v1 提供无载荷情形：$[t_k-\Delta,t_k]$ 内无驱动接触，位姿化静息网格的轮廓 IoU $\ge\tau_{\mathrm{shape}}$，$u=RX+p-X$，$\dot u$ 取刚体速度场。其余情形要求 `continuum_loaded_handover`，由 Newton VBD 层上的带载荷 $(u,\dot u)$ 估计器提供。

**`InterfaceSurgeryProtocol`**：`estimate_interface` 由事件后子体证据拟合 $\hat\Sigma$；`apply` 划分 $\Omega_p^-$ 并封盖切面。命题 1 对任意可测划分成立，因此守恒是协议层保证。v1 交付平面估计器（反投影子体点集之间的最大间隔平面）；非平面削皮与切割估计器注册在 `nonplanar_interface` 之下。

## 4. 证据

### 4.1 触发条件与证据集

$\mathrm{N1}_i$：$i\in\mathrm{supp}$。$\mathrm{N2}_i(k)$：$f(i,k)=\texttt{autonomous}$；`self_actuated` 视为受驱。$\mathrm{N3}_i(k)$：支撑为 `disproved`、$I_k$ 起点有 release 或 fission、位移 $\ge\varepsilon_x$ 或转角 $\ge\varepsilon_\theta$、或起点支撑间隙 $>\varepsilon_c$；可观测性从不作为触发条件。证据集 $E_i(k)$ 由 $I_k$ 内掩码面积 $\ge a_{\min}$ 且无遮挡的帧，加上 $I_k$ 之后首次 reveal 的帧组成。

### 4.2 留出增益

$$\bar\ell(\hat x,t)=\min\Big(2,\;1-\mathrm{IoU}\big(\Pi(\hat x_t),m_t\big)+\|\pi(c(\hat x_t))-c_t^{\mathrm{obs}}\|_2/d_t\Big)$$

比较渲染轮廓 $\Pi$ 与掩码 $m_t$，并用 bbox 对角线 $d_t$ 归一化质心误差。可观测帧切分为连续块 $M_b$（$\ge0.25$ s），拟合集 $F_b$ 取其补集。运动学预测器在 $F_b$ 上插值（PCHIP 位置、$C^1$ SO(3) Lie–Hermite 姿态）。物理预测器经 $\Phi_{\mathrm{bridge}}$ 由 $F_b$ 估计初态，在 $F_b$ 上网格拟合摩擦与恢复系数，再开环推演。记 $M=\bigcup_bM_b$，$\widehat{\mathrm{SE}}$ 由移动块 bootstrap 给出：

$$\hat\Delta_i(k)=\frac{1}{|M|}\sum_{t\in M}\big[\bar\ell(\hat x^{\mathrm{kin}},t)-\bar\ell(\hat x^{\mathrm{phys}},t)\big],\qquad G_i(k)=\big[\hat\Delta-z_\alpha\widehat{\mathrm{SE}}>\delta\big]\vee\big[\Psi^{\mathrm{kin}}_i(k)=0\wedge\hat\Delta+z_\alpha\widehat{\mathrm{SE}}\ge-\delta\big].$$

第二个析取项在回放物理上不可容许（例如深度误差导致悬浮）、且物理推演在 2D 上并未显著更差时激活物理。

### 4.3 非循环性

门控证据取自输入视频，且每折满足 $M_b\cap F_b=\varnothing$；评测证据取自留出视角、GT 点云与合成 GT。阈值 $(\tau_\cdot,\delta,z_\alpha)$ 在与全部评测场景不相交的合成校准子集上标定。最终 L3 推演可用全部帧重拟参数，判决保持不变。

### 4.4 可容许性 $\Psi$

$\Psi$ 通过 BVH/SDF 查询导出的位姿化网格：$\phi_j$ 为到物体 $j$ 的有符号距离（空心部件取壳体实体），$\ell_i=\mathrm{Vol}_i^{1/3}$，关节相邻部件豁免。

$$e_{\mathrm{pen},i}=\frac{1}{\ell_i}q_{0.99}\big\{\max(0,-\min_{j\ne i}\phi_j(x,\tau))\big\}_{x\in V_i(\tau),\tau\in I_k},\qquad e_{\mathrm{float},i}=\frac{|\{\tau:\mathrm{gap}_i>\varepsilon_c\wedge\|a_i-\mathbf g\|>\varepsilon_a\wedge\neg\mathrm{hand}_i\}|}{|I_k|},$$

其中 $\mathrm{hand}_i$ 来自所有方法共享的同一个固定手部检测器。在 $W_k$ 处，以只用拟合帧估计的去尖峰参考状态为基准，记 $\bar I_i=I_i/m_i$：

$$e_{\mathrm{jump},i}=\max\Big(\frac{\|v_i^+-v_i^{\mathrm{ref}}\|}{\max(\|v_i^{\mathrm{ref}}\|,\sqrt{g\ell_i})},\;\Big|\frac{\Delta z_i}{\ell_i}+\frac{\|v_i^+\|^2-\|v_i^{\mathrm{ref}}\|^2+\omega_i^{+\top}\bar I_i\omega_i^+-\omega_i^{\mathrm{ref}\top}\bar I_i\omega_i^{\mathrm{ref}}}{2g\ell_i}\Big|\Big).$$

第二项等于 $|\Delta E_i|/(m_ig\ell_i)$，与质量无关。$\Psi_i(k)=\mathrm{finite}\wedge\max_e e_{\cdot,i}/\tau_e\le1$，其中 $\mathrm{finite}$（状态有限且无 reset）是唯一读取求解器的量；$\Psi^{\mathrm{kin}}$ 是同一检查器作用于回放轨迹的结果。

## 5. 状态转换算子

**$\Phi_{\mathrm{bridge}}$.** 实体 $i$ 只沿射线 $\mathbf p_i(\lambda)=\mathbf c+\lambda\hat{\mathbf r}_i$ 移动，射线从标定相机中心穿过 $t_k^-$ 时刻的掩码质心。sphere tracing 加二分求根给出连续可行集及其解，其中 $\sigma_i=\sigma_0/\max(w(o_i),\epsilon)$：

$$\Lambda_i=\big\{\lambda\in[\lambda_{\min},\lambda_{\max}]:\min_{j\ne i,\,j\notin\mathrm{carrier}}\phi_j\big(\Omega_i(\mathbf p_i(\lambda),R_i)\big)\ge m_{\mathrm{clr}}\big\},\qquad\lambda_i^{*}=\arg\min_{\lambda\in\Lambda_i}\frac{(\lambda-\hat\lambda_i)^2}{\sigma_i^2}+w_E\Big[\max\Big(0,\frac{|\Delta E_i(\lambda)|}{m_ig\ell_i}-\tau_E\Big)\Big]^2.$$

$\Lambda_i=\varnothing$ 判为 `INFEASIBLE`。多个实体按观测权重降序依次放置，已放置实体作为障碍，最后复核两两间隙；任一失败则整窗回滚。carrier 碰撞豁免只在算子内部，受 `max_clearance_steps` 限制，结束时须满足 $\phi\ge m_{\mathrm{clr}}$ 并恢复碰撞。VLM 提出的耦合只在协同运动残差 $\max_{t\in E}[\|\Delta p_{ce}\|/\ell_e+\|\log\Delta R_{ce}\|]\le\tau_{\mathrm{co}}$ 时被接受。该算子从不以 $\phi=0$ 为目标，从不离开射线，也从不由 2D 邻接推断接触。

**命题 1（界面手术）.** 若 $\hat\Sigma$ 把密度均匀的 $\Omega_p^-$ 分为 $\Omega_p^+,\Omega_c^+$，$\mathcal N$ 为 $\hat\Sigma$ 周围的薄带，则 $(\Omega_p^+\setminus\mathcal N)\sqcup(\Omega_c^+\setminus\mathcal N)=\Omega_p^-\setminus\mathcal N$ 且 $m_p^++m_c^+=m_p^-$。子体以母体刚体速度场初始化，即 $v_j^+=v^-+\omega^-\times(c_j-c^-)$、$\omega_j^+=\omega^-$，由平行轴定理守恒线动量与角动量。子体只在 $t_{\mathrm{ev}}$ 之前继承母体轨迹。

## 6. 判决、可信度与复检

**定义 2.** $M_i(k)$ 取首个匹配行：

| # | 条件 | 输出 |
| :--- | :--- | :--- |
| 1 | $\neg\mathrm{N1}_i$ | `(L0, OOD)` 附缺失 token |
| 2 | $\neg\mathrm{N2}_i(k)$ | `(L1, DRIVEN)` |
| 3 | $\neg\mathrm{N3}_i(k)$ | `(L0, LOW_GAIN)` |
| 4 | refiner 后 $\Psi^{\mathrm{phys}}_i(k)=0$，或交接失败 | `(L0, INFEASIBLE)` |
| 5 | $E_i(k)=\varnothing$ | `(L0, UNVERIFIABLE)` |
| 6 | $\neg\mathrm{obs\_ok}_i(k)$ | `(L0, INCONSISTENT)` |
| 7 | $G_i(k)$ | `L3`；对应 $W_k$ 记 `L2` |
| 8 | 其余 | `(L0, LOW_GAIN)` |

其中 $\mathrm{obs\_ok}_i(k)=[\max_{t\in E}\bar\ell(\hat x^{\mathrm{phys}},t)\le\tau_{\mathrm{obs}}(o)]\wedge[\max_{t\in E,\,\mathrm{conf}_R(t)\ge c}\angle(R^{\mathrm{phys}}_t,R^{\mathrm{obs}}_t)\le\tau_{\mathrm{rot}}(o)]$。

**命题 2.** $M_i(k)$ 对任意输入恰取一个值（首个匹配加兜底项）。

**孪生可信度.** $A_i=\mathrm{N1}_i\wedge\Psi^{\mathrm{phys}}_i\wedge\mathrm{obs\_ok}_i\wedge\mathcal U(i)\subseteq\mathbb U_{\mathcal B(i)}$，与 $M_i$ 解耦：`L0/LOW_GAIN` 实体仍可有 $A_i=1$。

**复检.** 在 $\mathrm{L3}\succ\mathrm{L2}\succ\mathrm{L1}\succ\mathrm{L0}$ 下，每次对已承诺的混合模式场景做一次耦合推演，收集违反 $\Psi$ 或 $\mathrm{obs\_ok}$ 的 L3 实体，只把最严重者（并列按 `entity_id`）下调为 `INFEASIBLE` 或 `INCONSISTENT`，并改为规定轨迹碰撞体。

**命题 3.** L3 计数 $P$ 严格递减，因此复检在 $P^{(0)}+1\le|\mathcal E|n+1$ 次推演内终止，且所有保留的 L3 实体都满足 $\Psi\wedge\mathrm{obs\_ok}$。贪心不动点不作最大性声明。

**有界证伪.** 对 $\{\iota,\kappa,\rho,\text{coupling}\}$ 组合出的假设，取 VLM 排序最高的 $K\le3$ 个在完整区间上推演，按 $J(h)=(\sum_i\Psi_i,-\sum\tilde e,\log\pi(h))$ 词典序评分；最优者保留使 $J$ 单调不减。

## 7. VLM 常识编译器

零样本 VLM 输出经时间线索（流峰、掩码面积导数、接触邻近、分裂帧）精化的 `PhaseSpec` 候选、Set-of-Mark 所有权，以及关于 $\iota$、$\kappa$、耦合与 $\Theta^{(0)}$ 的排序先验。修订阶段读取图像帧与诊断，只输出排序或开关，从不修改几何或轨迹。提示模板静态且与 case 无关。

## 8. 评测与假设

- $S_{\mathrm{geo}}$：在可用分量中取留出 $\mathrm{IoU}_{\mathrm{eval}}$、$(1+\mathrm{SSIM}_{\mathrm{mask}})/2$ 与帧 0 Sim(3) 对齐下 $F_{\mathrm{3D}}@5\%$ 的均值。
- $S_{\mathrm{phys}}=\mathbf{1}[\mathrm{finite}]\exp(-\tilde e_{\mathrm{pen}}-\tilde e_{\mathrm{float}}-\tilde e_{\mathrm{jump}})$，由共享的 $\Psi$ 计算。
- $S_{\mathrm{cf}}$（只在 $A_i=1$ 处计算，其余记 `NA`）：真实数据用解析探针（移除支撑、静止保持、冲量一致性），合成数据用干预轨迹误差。

$$S_{\mathrm{recon}}=100\sqrt{S_{\mathrm{geo}}S_{\mathrm{phys}}},\qquad S_{\mathrm{twin}}=100\,(S_{\mathrm{geo}}S_{\mathrm{phys}}S_{\mathrm{cf}})^{1/3}.$$

$S_{\mathrm{recon}}$ 对所有方法报告；$S_{\mathrm{twin}}$ 只对可执行方法报告，并附覆盖率 $C$ 与 `AURC`。数据：全部 30 个 MVOIK-4D `with_gt` case、DexYCB、HOI4D、PhysTwin，以及 GT 由与被测后端不同族模拟器生成的合成场景。结果附 bootstrap 95% CI 与配对 Wilcoxon 检验。

- **H1.** Selective Real2Sim 在 $S_{\mathrm{recon}}$ 上优于 `always_l1`，并在相同覆盖率下风险低于 `always_rigid`；若两者在 MVOIK-4D 上均不成立则证伪。合成集上“自主 vs 受驱”判决 AUROC 低于 0.75 时，门控收窄为只用可容许性。
- **H2.** 所有权加 `PhaseSpec` 在复合场景上优于扁平实体表与单一 regime 标签。
- **H3.** 分别消融 $\Phi_{\mathrm{bridge}}$、空心假设竞争、任一门或复检，会使 $e_{\mathrm{jump}}$、容器类 $e_{\mathrm{pen}}$、`AURC` 或耦合稳定性的退化超出 bootstrap CI。
- **H4.** 需要未覆盖能力的实体判为 `L0_OOD` 并给出正确 token；注册覆盖该能力的后端后，只有这些实体的判决发生变化。
