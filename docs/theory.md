# Selective Real2Sim: Evidence-Gated Physics for Monocular 4D Interactions

> **Reading guide.** Above `---`: one-minute overview. Below `---`: the closed formal specification that guides implementation. Full proofs and positioning live in [paper/theory.typ](../paper/theory.typ); shipped code and schemas live in [architecture.md](architecture.md).

## Minimal Overview

**Thesis.** Monocular hand–object video under-determines an executable physical scene: human forces are unobserved, depth is ambiguous along camera rays, objects split or become enclosed, and each solver covers only part of physics. Real2Sim should simulate only what it can defend with evidence it did not fit. **Selective Real2Sim** assigns each entity, per interaction interval, one mode (kinematic replay, driven playback, handover bridge, autonomous simulation) or a typed abstention.

**Three gates** guard autonomous physics:

1. **Admissibility $\Psi$**: solver-independent penetration, floating, and mass-free energy-jump checks on exported meshes.
2. **Tri-state evidence $\mathrm{obs\_ok}$**: unknown evidence yields `UNVERIFIABLE`, never consistency.
3. **Held-out gain $\Delta_{\mathrm{phys}}$**: physics must beat kinematic interpolation on frames masked out of fitting.

**Two operators** turn kinematic evidence into dynamic state: $\Phi_{\mathrm{bridge}}$ solves SDF-feasible depth on each calibrated ray under an energy bound; interface surgery splits a parent while conserving mass and momentum.

**Capability-gated escalation.** `MuJoCo` is the CPU tier; `Newton 1.0` (Warp + MJWarp + VBD) is the high-performance GPU and cross-solver tier. Loaded continuum handover (`ContinuumHandoverState`) and non-planar peeling or cutting (`InterfaceSurgeryProtocol`) are first-class extension interfaces: v1 detects a missing capability, records it, and escalates once a covering backend registers.

**Evaluation** separates reconstruction $S_{\mathrm{recon}}$ from twin trust $S_{\mathrm{twin}}$ under risk–coverage (`AURC`) on all 30 MVOIK-4D `with_gt` cases, DexYCB, HOI4D, PhysTwin, and a cross-simulator synthetic suite. A VLM supplies phases and structural priors as ranked hypotheses that physics can veto.

![Selective Real2Sim core architecture](figures/fig_mainline.png)

---

# Formal Specification

## 1. Problem

From monocular RGB(A) video $V=\{I_t\}_{t=1}^{T}$, reconstruct $\mathcal S=(\mathcal G_{\mathrm{IR}},\Theta,X_{1:T},M,A)$: scene IR, parameters, trajectories, the per-entity-interval mode-and-reason map $M$ (Definition 2), and twin trust $A$ (§6). Reconstruction uses the full video and never forecasts unobserved human intent; fitting, gating, and evaluation evidence are pairwise disjoint (§4.3).

## 2. Factorized Scene IR

**Definition 1.** $\mathcal G_{\mathrm{IR}}=(\mathcal E,\mathcal P,\mathcal R,\mathcal C,\mathcal E_{\mathrm{ev}},\mathcal H,\mathcal W)$:

- $\mathcal E$: entities. Parts $p\in\mathcal P$ carry owner $\pi(p)$, constitutive class $\kappa(p)\in\{\texttt{rigid},\texttt{elastic\_solid},\texttt{flexible\_1d\_2d},\texttt{plastic\_or\_fracture},\texttt{fluid\_or\_multiphysics}\}$, interface $\iota(p)\in\{\texttt{solid},\texttt{hollow}\}$, watertight geometry $\Omega_p$, and parameters $\theta_p$.
- $\mathcal R$: acyclic ownership $\rho(e)\in\{\texttt{indep},\texttt{attached}(e',c),\texttt{derived}(e',ev)\}$.
- $\mathcal C$: timed constraints `bilateral_coupling`, `cohesive_interface`, `boundary_attachment`, `revolute`, `prismatic`. Contact exclusion exists only inside $\Phi_{\mathrm{bridge}}$.
- $\mathcal E_{\mathrm{ev}}$: `fission`, `grasp_engage`, `grasp_release`, `occlusion_reveal`, `field_entry` events with parents and children.
- $\mathcal H$ (`PhaseSpec`): intervals $I_1,\dots,I_n$ partitioning $[0,T]$ with forcing $f\in\{\texttt{autonomous},\texttt{agent\_grasp},\texttt{tool\_mediated},\texttt{self\_actuated}\}$, observability $o\in\{\texttt{fully\_visible},\texttt{contact\_occluded},\texttt{enclosed\_unobserved}\}$, and support $s\in\{\texttt{observed},\texttt{disproved},\texttt{unknown}\}$.
- $\mathcal W$: handover windows $W_k=[t_k^-,t_k^+]$, one per driven-to-autonomous boundary.

**Well-formedness.** Event times are interval boundaries; a `derived` child exists only after $\tau_{\mathrm{ev}}$, its matter belonging to the parent before; constraint endpoints are alive while the constraint is active. `derive_topology` computes topology deterministically from $(\mathcal C,\mathcal E_{\mathrm{ev}},\mathcal R)$; the VLM never outputs it.

## 3. Capabilities, Backends, and Extension Interfaces

**Coverage.** $\mathcal K(e)=\{\kappa(p):\pi(p)=e\}$; $\mathcal U(e)$ holds the constraint kinds touching $e$ plus tokens `hollow_shell`, `continuum_loaded_handover`, and `nonplanar_interface`. Backend $\mathcal B$ declares $(\mathbb K_{\mathcal B},\mathbb U_{\mathcal B})$ and covers $e$ iff $\mathcal K(e)\subseteq\mathbb K_{\mathcal B}\wedge\mathcal U(e)\subseteq\mathbb U_{\mathcal B}$.

**Tiers.** `MuJoCo` 3.x (CPU: rigid, articulated, hollow) and `Newton 1.0` (GPU: MJWarp batched rollouts for CV folds and counterfactual probes; VBD for deformables). Each entity lowers to the lowest covering tier. Solver-private mechanics stay below lowering, and $\Psi$ reads only exported meshes, so verdicts compare across tiers.

**Restricted support.** $(e,a)\in\mathrm{LB}$ iff a persistent constraint or `attached` ownership links them, or $a$ occupies a hollow part of $e$. With $S_0$ the covered entities and $S_{j+1}=\{e\in S_j:\forall a,(e,a)\in\mathrm{LB}\Rightarrow a\in S_j\}$, the limit $\mathrm{supp}$ is reached within $|\mathcal E|$ steps; abstention propagates only along LB. A contact-only neighbour outside $\mathrm{supp}$ becomes a one-way prescribed-trajectory collider when it has a geometry proxy and a kinematic estimate; otherwise it is omitted with a diagnostic.

**Escalation.** An uncovered entity receives `(L0, OOD)` listing its missing tokens. Registering a covering backend re-runs the decision on the unchanged IR.

**`ContinuumHandoverState`** $=(X,u,\dot u,\mathcal Q)$: rest mesh, nodal displacement and velocity, and provenance. Every provider must produce ray-consistent shapes that pass $\Psi$, including the energy bound. v1 provides the unloaded case: no driving contact on $[t_k-\Delta,t_k]$, posed-rest silhouette IoU $\ge\tau_{\mathrm{shape}}$, $u=RX+p-X$, and rigid-field $\dot u$. Otherwise the entity requires `continuum_loaded_handover`, served by a loaded-state $(u,\dot u)$ estimator on the Newton VBD tier.

**`InterfaceSurgeryProtocol`**: `estimate_interface` fits $\hat\Sigma$ from post-event child evidence; `apply` partitions and caps $\Omega_p^-$. Proposition 1 holds for any measurable partition, so conservation is a protocol-level guarantee. v1 ships a planar estimator (max-margin plane between back-projected child points); non-planar peel and cut estimators register under `nonplanar_interface`.

## 4. Evidence

### 4.1 Triggers and evidence sets

$\mathrm{N1}_i$: $i\in\mathrm{supp}$. $\mathrm{N2}_i(k)$: $f(i,k)=\texttt{autonomous}$; `self_actuated` counts as driven. $\mathrm{N3}_i(k)$: support `disproved`, a release or fission at the start of $I_k$, displacement $\ge\varepsilon_x$ or rotation $\ge\varepsilon_\theta$, or initial support gap $>\varepsilon_c$; observability never triggers. The evidence set $E_i(k)$ holds frames of $I_k$ with mask area $\ge a_{\min}$ and no occlusion, plus the first reveal frame after $I_k$.

### 4.2 Held-out gain

$$\bar\ell(\hat x,t)=\min\Big(2,\;1-\mathrm{IoU}\big(\Pi(\hat x_t),m_t\big)+\|\pi(c(\hat x_t))-c_t^{\mathrm{obs}}\|_2/d_t\Big)$$

compares the rendered silhouette $\Pi$ with mask $m_t$ and normalizes centroid error by bbox diagonal $d_t$. Observable frames split into contiguous blocks $M_b$ ($\ge0.25$ s) with complementary fitting sets $F_b$. The kinematic predictor interpolates $F_b$ (PCHIP position, $C^1$ SO(3) Lie–Hermite orientation). The physics predictor initializes from $F_b$ via $\Phi_{\mathrm{bridge}}$, grid-fits friction and restitution on $F_b$, and rolls out open-loop. With $M=\bigcup_bM_b$ and moving-block-bootstrap $\widehat{\mathrm{SE}}$:

$$\hat\Delta_i(k)=\frac{1}{|M|}\sum_{t\in M}\big[\bar\ell(\hat x^{\mathrm{kin}},t)-\bar\ell(\hat x^{\mathrm{phys}},t)\big],\qquad G_i(k)=\big[\hat\Delta-z_\alpha\widehat{\mathrm{SE}}>\delta\big]\vee\big[\Psi^{\mathrm{kin}}_i(k)=0\wedge\hat\Delta+z_\alpha\widehat{\mathrm{SE}}\ge-\delta\big].$$

The second disjunct activates physics when replay is inadmissible (e.g. floating from depth error) and physics is not significantly worse in 2D.

### 4.3 Non-circularity

Gate evidence lies in the input video with $M_b\cap F_b=\varnothing$; evaluation evidence lies in held-out views, GT point clouds, and synthetic GT. Thresholds $(\tau_\cdot,\delta,z_\alpha)$ are calibrated on a synthetic subset disjoint from every evaluation scene. The final L3 rollout may refit on all frames without revisiting the verdict.

### 4.4 Admissibility $\Psi$

$\Psi$ queries exported posed meshes via BVH/SDF: $\phi_j$ is the signed distance to body $j$ (hollow parts use the shell solid), $\ell_i=\mathrm{Vol}_i^{1/3}$, and joint-adjacent parts are exempt.

$$e_{\mathrm{pen},i}=\frac{1}{\ell_i}q_{0.99}\big\{\max(0,-\min_{j\ne i}\phi_j(x,\tau))\big\}_{x\in V_i(\tau),\tau\in I_k},\qquad e_{\mathrm{float},i}=\frac{|\{\tau:\mathrm{gap}_i>\varepsilon_c\wedge\|a_i-\mathbf g\|>\varepsilon_a\wedge\neg\mathrm{hand}_i\}|}{|I_k|},$$

with $\mathrm{hand}_i$ from one fixed hand detector shared by all methods. At $W_k$, against a de-spiked reference estimated from fitting frames, with $\bar I_i=I_i/m_i$:

$$e_{\mathrm{jump},i}=\max\Big(\frac{\|v_i^+-v_i^{\mathrm{ref}}\|}{\max(\|v_i^{\mathrm{ref}}\|,\sqrt{g\ell_i})},\;\Big|\frac{\Delta z_i}{\ell_i}+\frac{\|v_i^+\|^2-\|v_i^{\mathrm{ref}}\|^2+\omega_i^{+\top}\bar I_i\omega_i^+-\omega_i^{\mathrm{ref}\top}\bar I_i\omega_i^{\mathrm{ref}}}{2g\ell_i}\Big|\Big).$$

The second term equals $|\Delta E_i|/(m_ig\ell_i)$ and is mass-free. $\Psi_i(k)=\mathrm{finite}\wedge\max_e e_{\cdot,i}/\tau_e\le1$, where $\mathrm{finite}$ (finite state, no reset) is the only solver-read quantity; $\Psi^{\mathrm{kin}}$ applies the same checker to replay.

## 5. State-Transfer Operators

**$\Phi_{\mathrm{bridge}}$.** Entity $i$ moves only on the ray $\mathbf p_i(\lambda)=\mathbf c+\lambda\hat{\mathbf r}_i$ from the calibrated camera centre through its mask centroid at $t_k^-$. Sphere tracing and bisection give a continuous feasible set and its solution, with $\sigma_i=\sigma_0/\max(w(o_i),\epsilon)$:

$$\Lambda_i=\big\{\lambda\in[\lambda_{\min},\lambda_{\max}]:\min_{j\ne i,\,j\notin\mathrm{carrier}}\phi_j\big(\Omega_i(\mathbf p_i(\lambda),R_i)\big)\ge m_{\mathrm{clr}}\big\},\qquad\lambda_i^{*}=\arg\min_{\lambda\in\Lambda_i}\frac{(\lambda-\hat\lambda_i)^2}{\sigma_i^2}+w_E\Big[\max\Big(0,\frac{|\Delta E_i(\lambda)|}{m_ig\ell_i}-\tau_E\Big)\Big]^2.$$

$\Lambda_i=\varnothing$ yields `INFEASIBLE`. Entities are placed by descending observation weight against placed obstacles, then pairwise clearance is rechecked; any failure rolls back the whole window. Carrier collision exemption is internal, bounded by `max_clearance_steps`, and ends at $\phi\ge m_{\mathrm{clr}}$ with collisions restored. A VLM-proposed coupling is accepted only if the co-motion residual $\max_{t\in E}[\|\Delta p_{ce}\|/\ell_e+\|\log\Delta R_{ce}\|]\le\tau_{\mathrm{co}}$. The operator never targets $\phi=0$, moves off-ray, or infers contact from 2D adjacency.

**Proposition 1 (surgery).** If $\hat\Sigma$ splits uniform-density $\Omega_p^-$ into $\Omega_p^+,\Omega_c^+$ and $\mathcal N$ is a band around $\hat\Sigma$, then $(\Omega_p^+\setminus\mathcal N)\sqcup(\Omega_c^+\setminus\mathcal N)=\Omega_p^-\setminus\mathcal N$ and $m_p^++m_c^+=m_p^-$. Children initialized from the parent rigid field, $v_j^+=v^-+\omega^-\times(c_j-c^-)$ and $\omega_j^+=\omega^-$, conserve linear and angular momentum by the parallel-axis theorem. Children inherit the parent trajectory only before $t_{\mathrm{ev}}$.

## 6. Decision, Trust, and Recheck

**Definition 2.** $M_i(k)$ is the first matching row:

| # | Condition | Output |
| :--- | :--- | :--- |
| 1 | $\neg\mathrm{N1}_i$ | `(L0, OOD)` with missing tokens |
| 2 | $\neg\mathrm{N2}_i(k)$ | `(L1, DRIVEN)` |
| 3 | $\neg\mathrm{N3}_i(k)$ | `(L0, LOW_GAIN)` |
| 4 | $\Psi^{\mathrm{phys}}_i(k)=0$ after refinement, or bridge failure | `(L0, INFEASIBLE)` |
| 5 | $E_i(k)=\varnothing$ | `(L0, UNVERIFIABLE)` |
| 6 | $\neg\mathrm{obs\_ok}_i(k)$ | `(L0, INCONSISTENT)` |
| 7 | $G_i(k)$ | `L3`; its $W_k$ is `L2` |
| 8 | otherwise | `(L0, LOW_GAIN)` |

Here $\mathrm{obs\_ok}_i(k)=[\max_{t\in E}\bar\ell(\hat x^{\mathrm{phys}},t)\le\tau_{\mathrm{obs}}(o)]\wedge[\max_{t\in E,\,\mathrm{conf}_R(t)\ge c}\angle(R^{\mathrm{phys}}_t,R^{\mathrm{obs}}_t)\le\tau_{\mathrm{rot}}(o)]$.

**Proposition 2.** $M_i(k)$ is total and single-valued (first match plus fallback).

**Twin trust.** $A_i=\mathrm{N1}_i\wedge\Psi^{\mathrm{phys}}_i\wedge\mathrm{obs\_ok}_i\wedge\mathcal U(i)\subseteq\mathbb U_{\mathcal B(i)}$, decoupled from $M_i$: an `L0/LOW_GAIN` entity may have $A_i=1$.

**Recheck.** Under $\mathrm{L3}\succ\mathrm{L2}\succ\mathrm{L1}\succ\mathrm{L0}$, each coupled rollout of the committed mixed-mode scene collects L3 entities violating $\Psi$ or $\mathrm{obs\_ok}$ and lowers only the worst offender (ties by `entity_id`) to `INFEASIBLE` or `INCONSISTENT`, turning it into a prescribed collider.

**Proposition 3.** The L3 count $P$ strictly decreases, so the recheck ends within $P^{(0)}+1\le|\mathcal E|n+1$ rollouts, and every surviving L3 entity satisfies $\Psi\wedge\mathrm{obs\_ok}$. The greedy fixpoint carries no maximality claim.

**Bounded falsification.** The top $K\le3$ VLM-ranked hypotheses over $\{\iota,\kappa,\rho,\text{coupling}\}$ roll out over full intervals and are scored lexicographically by $J(h)=(\sum_i\Psi_i,-\sum\tilde e,\log\pi(h))$; best-so-far retention keeps $J$ non-decreasing.

## 7. VLM Commonsense Compiler

A zero-shot VLM emits `PhaseSpec` candidates refined by temporal cues (flow peaks, mask-area derivatives, contact proximity, split frames), Set-of-Mark ownership, and ranked priors over $\iota$, $\kappa$, coupling, and $\Theta^{(0)}$. Revisions see frames plus diagnostics and output only rankings or switches, never geometry or trajectories. Prompts are static and case-agnostic.

## 8. Evaluation and Hypotheses

- $S_{\mathrm{geo}}$: mean of available held-out $\mathrm{IoU}_{\mathrm{eval}}$, $(1+\mathrm{SSIM}_{\mathrm{mask}})/2$, and $F_{\mathrm{3D}}@5\%$ under frame-0 Sim(3) alignment.
- $S_{\mathrm{phys}}=\mathbf{1}[\mathrm{finite}]\exp(-\tilde e_{\mathrm{pen}}-\tilde e_{\mathrm{float}}-\tilde e_{\mathrm{jump}})$ from the shared $\Psi$.
- $S_{\mathrm{cf}}$ (only where $A_i=1$, else `NA`): analytic probes on real data (support removal, rest, impulse consistency) and intervention-trajectory error on synthetic data.

$$S_{\mathrm{recon}}=100\sqrt{S_{\mathrm{geo}}S_{\mathrm{phys}}},\qquad S_{\mathrm{twin}}=100\,(S_{\mathrm{geo}}S_{\mathrm{phys}}S_{\mathrm{cf}})^{1/3}.$$

$S_{\mathrm{recon}}$ covers all methods; $S_{\mathrm{twin}}$ covers executable methods only, reported with coverage $C$ and `AURC`. Data: all 30 MVOIK-4D `with_gt` cases, DexYCB, HOI4D, PhysTwin, and synthetic scenes whose GT comes from a simulator family disjoint from the tested backend. Results carry bootstrap 95% CIs and paired Wilcoxon tests.

- **H1.** Selective Real2Sim beats `always_l1` on $S_{\mathrm{recon}}$ and `always_rigid` on risk at matched coverage; falsified if both fail on MVOIK-4D. Synthetic autonomous-versus-driven AUROC below 0.75 narrows the gate to admissibility only.
- **H2.** Ownership plus `PhaseSpec` beats flat entity tables and single regime labels on composite scenes.
- **H3.** Ablating $\Phi_{\mathrm{bridge}}$, hollow competition, any gate, or the recheck degrades respectively $e_{\mathrm{jump}}$, container $e_{\mathrm{pen}}$, `AURC`, or coupled stability beyond bootstrap CIs.
- **H4.** Entities with uncovered capabilities receive `L0_OOD` naming the correct token; registering a covering backend changes only their verdicts.
