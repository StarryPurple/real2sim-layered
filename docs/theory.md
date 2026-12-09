# Theoretical Architecture

Status: working formulation (tier rules live in [docs/AGENTS.md](AGENTS.md); shipped implementation lives in [docs/architecture.md](architecture.md); bilingual Typst drafts live in [paper/theory.typ](../paper/theory.typ) and [paper/theory.zh.typ](../paper/theory.zh.typ)).

## 1. Problem Formulation

Given a monocular RGBA video $V = \{I_1, \dots, I_T\}$ observing dynamic multi-object interactions (with causal prefix $V_{1:t}$ at step $t$), our objective is to reconstruct an executable, perturbable, physically grounded 4D hybrid simulation scene:

$$
\mathcal{S} = \bigl(\mathcal{G}_{\mathrm{IR}},\, \mathcal{A},\, \Theta,\, X_{1:T},\, M_{1:T}\bigr),
$$

where $\mathcal{G}_{\mathrm{IR}}$ is a canonical, engine-agnostic **Factorized Multi-View Scene IR** (`FactorizedSceneIR`), $\mathcal{A}$ denotes decoupled visual and collision assets (including pre-bisected sub-parts, interior-carved hollow shells, and coarse continuum cages), $\Theta$ denotes discrete material tiers and calibrated physical parameters, $X_{1:T}$ denotes continuous trajectories, and $M_{1:T}$ denotes per-entity, per-interval execution modes. Zero-shot evaluation targets **MVOIK-4D** (`with_gt`, $n = 30$ scenes).

Prior monocular 4D paradigms exhibit three structural failure modes on composite multi-object interactions:

- **Visual-only 4D representations** (`HAT-4D`, `Topo-4DGS`) fit observed appearance without equations of motion, contact forces, or autonomous rollout; they degrade under $80\%$ prefix forecasting, external impulses, and zero human-in-the-loop guidance (`HIF=0`).
- **Non-layered Real2Sim and deformable-mesh reconstruction pipelines** (global rigid simulation; deformable vertex-sequence methods such as `OVOW`, `arXiv:2606.31388v1`) split along opposite limits: global rigid pipelines assume monolithic rigid bodies, invariant topology, and unconditional physics activation—diverging on topological splits, rigidifying flexible sub-parts (e.g., backpack straps), and deadlocking inside enclosed cavities—while `OVOW` reconstructs deformable mesh sequences via direct vertex deformation without autonomous forward physics rollout, on-demand layered activation gating, or conditional physical verification across topological splits and enclosed cavities.
- **One-shot VLMs and single-field estimators** (`PhysVerse`, blind zero-shot VLMs) miss discrete topological/containment transitions or exhibit severe uncalibrated overconfidence ($0.95$ confidence on misclassified regimes in local `Qwen3.5-4B` probes) when forced into mutually exclusive single-label buckets.

## 2. Two-Plane Orthogonal Entity/Part Scene IR

### Definition 1 (Factorized Multi-View Scene Graph)

Real-world interactions are cross-products of orthogonal physical axes whose natural granularity depends on the physical view. We model a scene as an **Entity $\to$ Part** hierarchy $\mathcal{G}_{\mathrm{IR}} = (\mathcal{E}, \mathcal{P}, \mathcal{C}_{\mathrm{IR}}, \mathcal{W})$ with entities $\mathcal{E} = \{e_1, \dots, e_N\}$, disjoint part partitions $\mathcal{P} = \bigsqcup_{i=1}^{N} \mathcal{P}(e_i)$, mechanics constraints $\mathcal{C}_{\mathrm{IR}}$, and handover windows $\mathcal{W}$, factorized across two strictly separated planes:

| Plane | Axis | Granularity | Domain |
| :--- | :--- | :--- | :--- |
| **Plane I (Ontology)** | **Topology** ($\tau_i$) | Entity & cross-entity edges | $\{\text{intact}, \text{detachable\_coupling}, \text{fission\_split}, \text{articulated\_joint}, \text{merging\_adhesion}\}$ |
| **Plane I (Ontology)** | **Constitutive** ($\kappa_{i,j}$) | Part $p_{i,j} \in \mathcal{P}(e_i)$ | $\{\text{rigid}, \text{elastic\_solid}, \text{flexible\_1d\_2d}, \text{plastic\_or\_fracture}, \text{fluid\_or\_multiphysics}\}$ |
| **Plane I (Ontology)** | **Interface** ($\eta_{i,j}$) | Part & internal edges | $\{\text{convex\_hull}, \text{hollow\_cavity}, \text{boundary\_attachment}, \text{friction\_support}\}$ |
| **Plane I (Ontology)** | **Forcing** ($f_i(t)$) | Entity $\times$ interval | $\{\text{autonomous}, \text{agent\_grasp}, \text{tool\_mediated}, \text{self\_actuated}\}$ |
| **Plane II (Epistemic)** | **Observability** ($o_i(t)$) | Entity $\times$ interval | $\{\text{fully\_visible}, \text{contact\_occluded}, \text{enclosed\_unobserved}\}$ |
| **Plane II (Control)** | **Activation** ($M_i(t)$) | Entity $\times$ interval | Derived: $\{\mathrm{L0}_{\mathrm{OOD}}, \mathrm{L0}_{\mathrm{LG}}, \mathrm{L0}_{\mathrm{INF}}, \mathrm{L1}, \mathrm{L2}, \mathrm{L3}\}$ |

For heterogeneous detachment (`bag_detach`), a backpack entity $e_{\mathrm{bag}}$ acts as a **single separable entity** under $\tau$ (`detachable_coupling` to the carrier, persistent internal bonds) while decomposing under $\kappa$ into a stiff `shell_body` part and `flexible_1d_2d` strap parts anchored via permanent `boundary_attachment`. Dataset regime labels (`PhysicalRegime`) serve exclusively as external evaluation strata, never as internal routing bottlenecks.

### Definition 2 (Engine-Agnostic Mechanics Primitives & Lowering)

Every constraint $c \in \mathcal{C}_{\mathrm{IR}}$ uses classical/continuum mechanics primitives rather than simulator-specific dialect:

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

A physics backend $\mathcal{B}$ declares its capability set $(\mathcal{K}_{\mathcal{B}}, \mathcal{U}_{\mathcal{B}})$. Lowering $\mathcal{L}_{\mathcal{B}}: \mathcal{G}_{\mathrm{IR}} \to \mathcal{S}_{\mathcal{B}}$ executes if and only if $\mathcal{K}(\mathcal{G}_{\mathrm{IR}}) \subseteq \mathcal{K}_{\mathcal{B}}$ and $\mathcal{U}(\mathcal{G}_{\mathrm{IR}}) \subseteq \mathcal{U}_{\mathcal{B}}$; unsupported entities fail closed or abstain explicitly to $\mathrm{L0}_{\mathrm{OOD}}$.

## 3. Causal Five-Stage Behavioral State Machine

Every entity executes a strictly causal, bounded decision loop over prefix observations $V_{1:t}$:

1. **Stage 1 (Prefix Perception & Multi-View Lift)**: Frozen specialized $0.3\text{B}\text{--}4\text{B}$ modules (`SAM2`/`SAM3`, `MoGe`, `SAM 3D Objects` or `Hunyuan3D-2` + `PartField`) extract masks, trajectories, metric depth, 3D geometry $\mathcal{A}$, and Entity/Part graphs from $V_{1:t}$.
2. **Stage 2 (Eligibility Gating, $\mathrm{N1}\text{--}\mathrm{N3}$)**:
   - $\mathrm{N1}(e_i) \iff \forall p \in \mathcal{P}(e_i),\ \kappa_p \in \mathcal{K}_{\mathcal{B}}$; failure routes directly to $\mathrm{L0}_{\mathrm{OOD}}$.
   - $\mathrm{N2}(e_i, t) \iff \neg\mathrm{carrier}(e_i) \land \bigl(f_i(t) \notin \{\text{agent\_grasp}, \text{tool\_mediated}\} \lor \mathrm{N3}(e_i, t)\bigr)$; locked intervals stay in $\mathrm{L1}$.
   - $\mathrm{N3}(e_i, t)$ fires on release, fission onset, elastic compression, or anomalous occlusion without rigid push-away.
3. **Stage 3 (Factorized IR Compilation & Lowering)**: A training-free zero-shot VLM reasoner instantiates $\mathcal{G}_{\mathrm{IR}}^{(0)}$ and compiles it via $\mathcal{L}_{\mathcal{B}}$.
4. **Stage 4 (Discontinuity Handover $\mathrm{L2}: \Phi_{\mathrm{bridge}}$ & Competing Cavity Carving $\mathcal{H}_{\mathrm{cav}}$)**:
   - *Observability-weighted 1-D camera-ray depth calibration* over blank window $W_k = [t_k^-, t_k^+]$:

$$
\mathbf{p}_i(\lambda) = \mathbf{c}_{\mathrm{cam}} + \lambda \mathbf{r}_i, \qquad
\lambda^\star = \arg\max_{\lambda \in \Lambda_{\mathrm{feas}}} \Bigl[ w(o_i)\,\mathrm{IoU}_{\mathrm{in}}(\mathbf{p}_i(\lambda)) + \bigl(1 - w(o_i)\bigr)\,S_{\mathrm{contact}}(\mathbf{p}_i(\lambda)) \Bigr],
$$

   with $w(\text{fully\_visible}) = 1.0$, $w(\text{contact\_occluded}) = 0.35$, and $w(\text{enclosed\_unobserved}) = 0.0$.
   - *Part-consistent velocity de-spiking with rigid lever-arm correction*:

$$
\hat{\mathbf{v}}_i = \operatorname{median}_{s \in \mathcal{W}_{\mathrm{pre}}} \frac{\mathbf{p}_i(s + \Delta t) - \mathbf{p}_i(s)}{\Delta t} + \boldsymbol{\omega}_{\mathrm{carrier}} \times \mathbf{r}_{\mathrm{lever}}.
$$

   - *Timeout-bounded signed-distance clearance & transactional write-back*: while $(p_A, p_B) \in \mathcal{M}_{\mathrm{excl}}$, verify $\phi_{AB}(q_t) \ge \epsilon(r_{\mathrm{cam}})$ within $\Delta n \le N_{\max}$. Passing commits $(q^\star, \dot{q}^\star)$ via `inject_state`; timeout or instability restores the pre-handover snapshot and exits to $\mathrm{L0}_{\mathrm{INF}}$.
   - *Competing $\mathcal{H}_{\mathrm{cav}}$*: under `contact_occluded` / `enclosed_unobserved` without rigid push-away, `hollow_shell_collider` competes directly against `convex_hull` under prefix containment diagnostics.
5. **Stage 5 (Occlusion-Aware Worthiness $\Delta_{\mathrm{phys}}$ & Bounded Diagnostic Refinement)**:
   - Compare matched kinematic replay against autonomous physics rollout over interval $I_k$:

$$
\Delta_{\mathrm{phys}}(I_k) = \mathcal{L}_{\mathrm{kin}}(I_k) - \mathcal{L}_{\mathrm{phys}}(I_k).
$$

   Visible intervals score input-view silhouette and contact residuals; `enclosed_unobserved` intervals substitute physical feasibility priors (zero interpenetration, support conservation) and causal re-emergence consistency.
   - *Simulator-verified iterative refiner* ($r = 0, \dots, K$, $K \in \{2, 3\}$):

$$
\mathcal{G}_{\mathrm{IR}}^{(r+1)} = \mathcal{R}_{\mathrm{VLM}}\!\Bigl(\mathcal{G}_{\mathrm{IR}}^{(r)},\, \mathbf{d}\bigl(\mathcal{L}_{\mathcal{B}}(\mathcal{G}_{\mathrm{IR}}^{(r)})\bigr)\Bigr),
$$

   halting once consistency predicate $\Psi(\mathbf{d}) = 1$ (bounded penetration, floating ratio, handover velocity jump, zero cavity conflict, zero solver warnings). Final mode commitment:

$$
M_i(I_k) = \begin{cases}
\mathrm{L3} & \text{if } \Psi(\mathbf{d}^{(r^\star)}) = 1 \text{ and } \Delta_{\mathrm{phys}}(I_k) > \delta, \\
\mathrm{L0}_{\mathrm{LG}} & \text{if } \Psi(\mathbf{d}^{(r^\star)}) = 1 \text{ and } \Delta_{\mathrm{phys}}(I_k) \le \delta, \\
\mathrm{L0}_{\mathrm{INF}} & \text{if } \Psi(\mathbf{d}^{(K)}) = 0 \text{ or clearance fails.}
\end{cases}
$$

## 4. Asymmetric Model Sizing and Training-Free Priority

- **Specialized perception & 3D/part backbones ($0.3\text{B}\text{--}4\text{B}$, frozen)**: `SAM2`, `MoGe`, `SAM 3D Objects` / `Hunyuan3D-2`, and `PartField` sit naturally in the $0.3\text{B}\text{--}4\text{B}$ band (comparable to task-pretrained visuomotor policies such as $\pi_{0.5}$) because dense tracking and 3D lifting are specialized feedforward tasks.
- **Open-world physical reasoning & diagnostic refiner ($\ge 27\text{B}$ primary; $4\text{B} / 9\text{B} / 27\text{B}$ scaling curve)**: Offline per-scene factorization does not face $50\text{ Hz}$ control latency and fails under blind $4\text{B}$ zero-shot inference. Primary validation runs training-free with `Qwen3.5-27B`, paired with a $4\text{B} / 9\text{B} / 27\text{B}$ scaling ablation testing whether $K \in \{2, 3\}$ simulator diagnostics rescue smaller VLMs.
- **No fast-layer neural dynamics training before falsification**: Analytical $\Phi_{\mathrm{bridge}}$ plus explicit solver equations replace learned flow-matching handover networks; distilling verified trajectories into a $4\text{B}\text{--}9\text{B}$ reasoner is deferred strictly until $\mathbf{H1}\text{--}\mathbf{H3}$ pass zero-shot evaluation.

## 5. Falsifiable Assumptions, Hypotheses, and Protocol

- **A1 (Factorized sufficiency)**: Two-plane orthogonal axes plus Entity/Part primitives express composite detachment, fission, containment, articulation, and rigid-flexible motion without mid-rollout remeshing — *Falsification*: composite scenes diverge or deadlock despite valid part geometry.
- **A2 (Handover basin controllability)**: Observability-weighted $\Phi_{\mathrm{bridge}}$ with $\boldsymbol{\omega}\times\mathbf{r}$ de-spiking and state write-back lands transitions inside the solver stability basin — *Falsification*: no velocity-jump reduction or worse held-out IoU than direct switching.
- **A3 (Diagnostic disambiguation)**: Structured simulator diagnostics resolve single-pass VLM overconfidence within $K \le 3$ rounds — *Falsification*: no consistency or held-out IoU gain over $K = 0$.
- **H1–H3 *(open hypotheses)***: ($\mathbf{H1}$) beats `HAT-4D (HIF=0)`, `OVOW + physics`, and always-on rigid on Track A and Track B; ($\mathbf{H2}$) orthogonal Entity/Part beats single-label 5-way routing on composite interactions; ($\mathbf{H3}$) ablating $\Phi_{\mathrm{bridge}}$, $\mathcal{H}_{\mathrm{cav}}$, worthiness gating, or $K \in \{0, 1, 2\text{--}3\}$ degrades stability and forecasting.
- **Leak-free dual-track evaluation (`MVOIK-4D/with_gt`, $n = 30$; 6-fixture fast conformance gate)**: *Track A ($100\%$ recon)* reports held-out `eval_0..eval_3` IoU/PSNR/LPIPS, normalized max penetration, floating ratio, handover velocity jump, impulse survival, and explicit $\mathrm{L0}$ accounting; *Track B ($80\%$ prefix forecast)* restricts all inference strictly to $V_{1:0.8T}$ (locked by tail-corruption invariance tests) and scores held-out tail frames with fixed lineage matching and missing-child penalties. Case names, ground-truth regime tags, and held-out views are stripped from inference.

## 6. Evidence and Revision Trail

- **Empirical records**: [.agents/records/](../.agents/records/README.md).
- **Decision and falsification notes**: [.agents/notes/](../.agents/notes/README.md).
- **Typst paper drafts (`i18n-en-zh`)**: [paper/theory.typ](../paper/theory.typ), [paper/theory.zh.typ](../paper/theory.zh.typ), [paper/theory.i18n.yaml](../paper/theory.i18n.yaml), and [paper/references.bib](../paper/references.bib).
