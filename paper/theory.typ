// Two-column paper-style Typst formulation for Discontinuity-Aware Factorized Real2Sim.
// Compiles offline with Typst 0.15+ using local Nimbus Roman + New Computer Modern Math.

#set page(
  paper: "us-letter",
  margin: (top: 0.78in, bottom: 0.8in, left: 0.75in, right: 0.75in),
  columns: 2,
  numbering: "1",
  number-align: center + bottom,
)
#set columns(gutter: 0.3in)
#set text(font: "Nimbus Roman", size: 9.4pt, lang: "en")
#set par(justify: true, leading: 0.50em, first-line-indent: 1em)
#show math.equation: set text(font: "New Computer Modern Math", size: 9.2pt)
#set math.equation(numbering: "(1)")
#set heading(numbering: "1.1.")
#show heading.where(level: 1): it => {
  v(0.75em, weak: true)
  block(sticky: true, text(size: 11.2pt, weight: "bold", it))
  v(0.4em, weak: true)
}
#show heading.where(level: 2): it => {
  v(0.6em, weak: true)
  block(sticky: true, text(size: 10.1pt, weight: "bold", it))
  v(0.3em, weak: true)
}
#show heading.where(level: 3): it => {
  v(0.4em, weak: true)
  text(size: 9.6pt, weight: "bold", it.body + [. ])
}
#show figure.caption: set text(size: 8.6pt)
#show raw: set text(font: "DejaVu Sans Mono", size: 8.1pt)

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
    *Definition #context def-counter.display() (#title).* #body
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
    *Assumption #context assump-counter.display() (#title, #label-tag).* #body
  ]
}

// Full-width title banner + CVPR Page-1 Teaser Figure
#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 0.9em)[
    #align(center)[
      #text(size: 14pt, weight: "bold")[
        Discontinuity-Aware Factorized Real2Sim for \
        Dynamic 4D Multi-Object Interactions
      ]
      #v(0.42em)
      #text(size: 9.8pt)[
        Working Theoretical Formulation
      ]
      #v(0.18em)
      #text(size: 8.6pt, fill: rgb("#444444"))[
        Synchronized with `docs/theory.md` — Target Benchmark: MVOIK-4D (`with_gt`, $n = 30$)
      ]
    ]
    #v(0.75em)
    #figure(
      placement: none,
      image("figures/fig1_spatial_overview.png", width: 92%),
      caption: [
        *Spatial overview of two-plane orthogonal Entity/Part factorization and competing cavity carving.* *(a)* Monocular 4D tabletop interactions with topological detachment and containment. *(b)* Under `FactorizedSceneIR`, the same `bag_detach` backpack is a single separable entity under Topology (`bilateral_coupling` released at $t_("rel")$) while decomposing under Constitutive mechanics into a rigid shell and flexible straps anchored via `boundary_attachment`. *(c)* Under anomalous occlusion, `hollow_shell_collider` ($cal(H)_("cav")$) resolves convex-hull deadlock while preserving outer contact geometry.
      ],
    ) <fig:overview>
  ],
)

// Abstract
#block(above: 0.15em, below: 0.75em)[
  #align(center)[#text(size: 10.6pt, weight: "bold")[Abstract]]
  #v(0.28em)
  #set text(size: 9.0pt)
  #set par(first-line-indent: 0pt)
  _Reconstructing executable, perturbable 4D physical scenes from monocular videos of dynamic multi-object interactions remains unsolved for both visual-only 4D representations and monolithic rigid Real2Sim pipelines. We formalize a discontinuity-aware factorized Real2Sim architecture resting on two pillars: (i) a two-plane orthogonal Entity/Part intermediate representation ($cal(G)_("IR")$) expressed strictly in engine-agnostic classical and continuum mechanics primitives, and (ii) a causal five-stage behavioral decision loop combining observability-weighted handover bridging ($Phi_("bridge")$), competing hollow-cavity carving ($cal(H)_("cav")$), occlusion-aware counterfactual worthiness ($Delta_("phys")$), and bounded simulator-verified diagnostic refinement ($K in {2, 3}$). This document locks the formal definitions, equations, falsifiable hypotheses, and leak-free dual-track evaluation protocol prior to full-scale MVOIK-4D experiments._
]

= Problem Formulation <sec:problem>

Given a monocular RGBA video $V = {I_1, dots, I_T}$ capturing dynamic multi-object interactions—with causal prefix $V_(1:t)$ available at decision step $t$—our objective is to reconstruct an executable, perturbable, physically grounded 4D hybrid simulation scene:
$
  cal(S) = (cal(G)_("IR"), cal(A), Theta, X_(1:T), M_(1:T)),
$ <eq:scene>
where $cal(G)_("IR")$ is an engine-agnostic _Factorized Multi-View Scene IR_, $cal(A)$ denotes decoupled visual and collision assets (including pre-bisected sub-parts, interior-carved hollow shells, and coarse continuum cages), $Theta$ denotes discrete material tiers and calibrated physical parameters, $X_(1:T)$ denotes continuous state trajectories, and $M_(1:T)$ denotes per-entity, per-interval execution modes.

Existing monocular 4D paradigms exhibit three structural failure modes on composite interactions:
1. *Visual-only 4D representations* (HAT-4D @hat4d, Topo-4DGS) fit observed appearance without equations of motion, contact forces, or autonomous rollout; they degrade sharply under $80\%$ prefix forecasting, external impulses, and zero human-in-the-loop correction (`HIF=0`).
2. *Non-layered Real2Sim and deformable-mesh reconstruction pipelines* (global rigid simulation; deformable vertex-sequence methods such as OVOW, `arXiv:2606.31388v1`) split along opposite limits: global rigid pipelines assume monolithic rigid bodies, invariant topology, and unconditional physics activation—diverging on topological splits, rigidifying flexible attachments (e.g., backpack straps), and deadlocking inside enclosed cavities—while OVOW reconstructs deformable mesh sequences via direct vertex deformation without autonomous forward physics rollout, on-demand layered activation gating, or conditional physical verification across topological splits and enclosed cavities.
3. *Single-pass VLMs and single-field estimators* miss discrete topological/containment events or exhibit severe uncalibrated overconfidence ($0.95$ confidence on misclassified regimes in local `Qwen3.5-4B` probes) when forced into mutually exclusive single-label buckets.

= Two-Plane Orthogonal Entity/Part Scene IR <sec:ir>

#definition("Factorized Multi-View Scene Graph")[
  A scene is modeled as a two-level *Entity $arrow.r$ Part* hierarchy $cal(G)_("IR") = (cal(E), cal(P), cal(C)_("IR"), cal(W))$ with entities $cal(E) = {e_1, dots, e_N}$, disjoint part partitions $cal(P) = union.sq_(i=1)^N cal(P)(e_i)$, engine-agnostic mechanics constraints $cal(C)_("IR")$, and handover windows $cal(W)$. Physical properties factorize across two strictly separated planes (@tab:axes): *Plane I (Physical Ontology)* assigns entity-level topology $tau_i in cal(T)$, part-level constitutive mechanics $kappa_(i,j) in cal(K)$, part/interface geometry $eta_(i,j) in cal(H)$, and interval forcing $f_i (t) in cal(F)$; *Plane II (Epistemic & Control)* tracks visual observability $o_i (t) in cal(O)$ and derives execution mode $M_i (t) in {upright("L0")_("OOD"), upright("L0")_("LG"), upright("L0")_("INF"), upright("L1"), upright("L2"), upright("L3")}$.
]

#place(
  top,
  scope: "parent",
  float: true,
  [
    #figure(
      placement: none,
      caption: [
        *Two-plane orthogonal factorization and multi-view granularity.* Plane I models physical ontology at each axis's natural Entity/Part granularity; Plane II tracks visual observability and derives activation modes without collapsing heterogeneous assemblies into mutually exclusive regime tags.
      ],
      {
        set text(size: 8.3pt)
        set par(first-line-indent: 0pt, justify: false)
        table(
          columns: (auto, auto, auto, 1fr),
          inset: (x: 5pt, y: 4pt),
          stroke: none,
          align: left + horizon,
          table.hline(stroke: 1pt),
          [*Plane*], [*Axis*], [*Granularity*], [*Orthogonal Domain*],
          table.hline(stroke: 0.6pt),
          [Plane I (Ontology)], [1. Topology ($tau_i$)], [Entity & cross-entity], [`intact`, `detachable_coupling`, `fission_split`, `articulated_joint`, `merging_adhesion`],
          [Plane I (Ontology)], [2. Constitutive ($kappa_(i,j)$)], [Part $p_(i,j) in cal(P)(e_i)$], [`rigid`, `elastic_solid`, `flexible_1d_2d`, `plastic_or_fracture`, `fluid_or_multiphysics`],
          [Plane I (Ontology)], [3. Interface ($eta_(i,j)$)], [Part & internal edges], [`convex_hull`, `hollow_cavity` ($cal(H)_("cav")$), `boundary_attachment`, `friction_support`],
          [Plane I (Ontology)], [4. Forcing ($f_i (t)$)], [Entity $times$ interval], [`autonomous`, `agent_grasp`, `tool_mediated`, `self_actuated`],
          table.hline(stroke: (thickness: 0.4pt, dash: "dashed")),
          [Plane II (Epistemic)], [5. Observability ($o_i (t)$)], [Entity $times$ interval], [`fully_visible`, `contact_occluded`, `enclosed_unobserved`],
          [Plane II (Control)], [Activation ($M_i (t)$)], [Entity $times$ interval], [Derived: $upright("L0")_("OOD")$, $upright("L0")_("LG")$, $upright("L0")_("INF")$, $upright("L1")$, $upright("L2")$, $upright("L3")$],
          table.hline(stroke: 1pt),
        )
      },
    ) <tab:axes>
  ],
)

Under Definition 1, the same assembly decomposes differently across physical views (@fig:overview). In heterogeneous detachment (`bag_detach`), a backpack $e_("bag")$ acts as a _single separable entity_ under topology $tau$ (`detachable_coupling` to its carrier, zero internal fracture), while splitting under constitutive mechanics $kappa$ into a stiff `shell_body` part and `flexible_1d_2d` straps anchored permanently via `boundary_attachment`. Dataset regime tags (`PhysicalRegime`) serve strictly as external evaluation strata, never as internal routing bottlenecks.

#definition("Engine-Agnostic Mechanics Primitives & Lowering")[
  Every constraint $c in cal(C)_("IR")$ uses classical and continuum mechanics primitives rather than solver-specific dialect:
  #set par(justify: false)
  - `bilateral_coupling`: $g(q_A, q_B) = bold(0) in RR^6$ for $t < t_("rel")$.
  - `cohesive_interface`: $g_("coh")(q_(p_1), q_(p_2)) = bold(0)$ for $t < t_("fis")$.
  - `boundary_attachment`: $bold(x)_v (t) = R_A (t) overline(bold(x))_v + bold(p)_A (t)$, $forall v in cal(V)_("pin")$.
  - `revolute` / `prismatic_joint`: $q_J in [q_min, q_max]$ along axis $hat(bold(a))$.
  - `pairwise_contact_exclusion`: $(p_A, p_B) in cal(M)_("excl")(t)$ for $t in W_k$.
  - `hollow_shell_collider` ($cal(H)_("cav")$): $Omega_("shell") = Omega_("outer") without Omega_("inner")$.

  #set par(justify: true)
  Given a backend $cal(B)$ declaring supported constitutive classes and constraints $(cal(K)_cal(B), cal(U)_cal(B))$, lowering $cal(L)_cal(B) : cal(G)_("IR") arrow.r cal(S)_cal(B)$ executes if and only if
  $
    cal(K)(cal(G)_("IR")) subset.eq cal(K)_cal(B) quad "and" quad cal(U)(cal(G)_("IR")) subset.eq cal(U)_cal(B).
  $ <eq:lowering>
  Unsupported entities fail closed or abstain explicitly to $upright("L0")_("OOD")$.
]

= Causal Five-Stage Behavioral State Machine <sec:behavioral>

Every entity follows a strictly causal, bounded five-stage decision state machine over prefix observations $V_(1:t)$ (@fig:loop and Algorithm 1).

#place(
  top,
  scope: "parent",
  float: true,
  [
    #figure(
      placement: none,
      image("figures/fig3_behavioral_loop.png", width: 92%),
      caption: [
        *Causal five-stage closed-loop behavioral architecture.* All perception, IR compilation, discontinuity bridging, and worthiness evaluation run strictly inside the causal prefix scope $V_(1:t)$ (locked at $80\%$ for Track B forecasting). Simulator diagnostics $bold(d)$ drive a bounded $K in {2, 3}$ training-free refinement arc back to Stage 3 before committing $upright("L3")$ or explicit $upright("L0")$ exits.
      ],
    ) <fig:loop>
  ],
)

=== Stage 1: Prefix Perception and Multi-View Lift
Frozen specialized 0.3B–4B perception and 3D modules (SAM 2 @sam2, MoGe @moge, SAM 3D Objects @sam3d or Hunyuan3D-2 @hunyuan3d2 with PartField @partfield) extract causal masks, trajectories, metric depth, 3D assets $cal(A)$, and Entity/Part graphs strictly from $V_(1:t)$.

=== Stage 2: Eligibility Gating ($upright("N1")$–$upright("N3")$)
Three hierarchical gates prevent unstable or out-of-domain physics activation:
$
  upright("N1")(e_i) &<==> forall p in cal(P)(e_i), space kappa_p in cal(K)_cal(B), \
  upright("N2")(e_i, t) &<==> not "carrier"(e_i) \
  &quad and (f_i (t) in.not {#raw("agent_grasp"), #raw("tool_mediated")} \
  &quad quad or upright("N3")(e_i, t)),
$ <eq:eligibility>
where $upright("N3")(e_i, t)$ fires on release, fission onset, elastic compression, or anomalous occlusion without rigid push-away. Failing $upright("N1")$ routes directly to $upright("L0")_("OOD")$; intervals failing $upright("N2")$ stay kinematically driven ($upright("L1")$).

=== Stage 3: Orthogonal IR Compilation and Lowering
A training-free zero-shot VLM reasoner instantiates $cal(G)_("IR")^((0))$ over the orthogonal axes of @tab:axes and lowers it via $cal(L)_cal(B)$ (e.g., MuJoCo @mujoco).

=== Stage 4: Discontinuity Handover ($upright("L2") : Phi_("bridge")$) and Competing $cal(H)_("cav")$
Across each handover blank window $W_k = [t_k^-, t_k^+]$, $Phi_("bridge")$ stabilizes kinematic-to-dynamic transfer in three coupled steps (@fig:handover):

#place(
  top,
  scope: "parent",
  float: true,
  [
    #figure(
      placement: none,
      image("figures/fig2_handover_geometry.png", width: 88%),
      caption: [
        *3D spatial geometry of discontinuity handover ($Phi_("bridge")$).* *(a)* Observability-weighted 1-D camera-ray depth calibration along $bold(p)_i (lambda) = bold(c)_("cam") + lambda bold(r)_i$ shifts occluded frames (`contact_occluded`) from silhouette IoU toward contact stability. *(b)* Rigid lever-arm velocity compensation ($bold(omega)_("carrier") times bold(r)_("lever")$) combined with median finite differences eliminates single-frame depth derivative spikes. *(c)* Timeout-bounded signed-distance clearance ($phi_(A B) >= epsilon$) under `pairwise_contact_exclusion` preserves active floor support and executes transactional `inject_state` or snapshot rollback ($upright("L0")_("INF")$).
      ],
    ) <fig:handover>
  ],
)
- _Observability-weighted 1-D camera-ray depth calibration:_ Candidate release positions along ray $bold(p)_i (lambda) = bold(c)_("cam") + lambda bold(r)_i$ maximize
$
  lambda^* = arg max_(lambda in Lambda_("feas")) & [ w(o_i) "IoU"_("in")(bold(p)_i (lambda)) \
  & + (1 - w(o_i)) S_("contact")(bold(p)_i (lambda)) ],
$ <eq:ray>
with $w(#raw("fully_visible")) = 1.0$, $w(#raw("contact_occluded")) = 0.35$, and $w(#raw("enclosed_unobserved")) = 0.0$, shifting occluded transitions from noisy silhouettes to contact-stability priors.
- _Part-consistent velocity de-spiking:_ Robust median finite differences suppress single-frame depth spikes while retaining rigid lever-arm velocity from rotating carriers:
$
  hat(bold(v))_i = "median"_(s in cal(W)_("pre")) (bold(p)_i (s + Delta t) - bold(p)_i (s)) / (Delta t) + bold(omega)_("carrier") times bold(r)_("lever").
$ <eq:vel>
- _Timeout-bounded clearance and transactional write-back:_ While separating parts satisfy $(p_A, p_B) in cal(M)_("excl")$, calibrated $(q^*, dot(q)^*)$ is written into simulator state via `inject_state` and checked for signed-distance clearance $phi_(A B)(q_t) >= epsilon(r_("cam"))$ within $Delta n <= N_max$ steps. Timeout or solver divergence restores the pre-handover snapshot and exits to $upright("L0")_("INF")$.
- _Competing cavity carving ($cal(H)_("cav")$):_ Whenever an entity undergoes anomalous occlusion without rigid push-away (`contact_occluded` / `enclosed_unobserved`), `hollow_shell_collider` competes directly against `convex_hull` under prefix containment diagnostics rather than assuming solid hulls.

=== Stage 5: Occlusion-Aware Worthiness ($Delta_("phys")$) and Diagnostic Refinement
Over interval $I_k$, autonomous physics rollout is compared against matched kinematic replay:
$
  Delta_("phys")(I_k) = cal(L)_("kin")(I_k) - cal(L)_("phys")(I_k).
$ <eq:delta>
Visible intervals evaluate input-view silhouette and contact residuals; `enclosed_unobserved` intervals substitute physical feasibility priors (zero interpenetration, support conservation, causal re-emergence). Physical anomalies (interpenetration, floating, velocity spikes, cavity conflicts, solver warnings) feed structured diagnostics $bold(d)$ to a training-free VLM refiner for at most $K in {2, 3}$ rounds:
$
  cal(G)_("IR")^((r+1)) &= cal(R)_("VLM")(cal(G)_("IR")^((r)), bold(d)(cal(L)_cal(B)(cal(G)_("IR")^((r))))), \
  r &= 0, dots, K - 1,
$ <eq:refiner>
halting once consistency predicate $Psi(bold(d)^((r^*))) = 1$. Final execution mode commits strictly as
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
  #set text(size: 8.4pt)
  #set par(first-line-indent: 0pt, leading: 0.46em, justify: false)
  *Algorithm 1:* Causal Five-Stage Factorized Real2Sim Execution
  #line(length: 100%, stroke: 0.5pt)
  *Input:* Prefix video $V_(1:t)$, backend $cal(B)$ with $(cal(K)_cal(B), cal(U)_cal(B))$, budget $K in {2, 3}$, threshold $delta$. \
  1. Extract causal masks, depth, assets $cal(A)$, and Entity/Part graph from $V_(1:t)$. _(Stage 1)_ \
  2. Instantiate $cal(G)_("IR")^((0))$; route $not upright("N1") arrow.r upright("L0")_("OOD")$ and $not upright("N2") arrow.r upright("L1")$. _(Stages 2–3)_ \
  3. *for* $r = 0, dots, K$ *do* \
  #h(1.0em) Lower reachable subgraph $cal(S) arrow.l cal(L)_cal(B)(cal(G)_("IR")^((r)))$. \
  #h(1.0em) *for* each handover window $W_k subset [1, t]$ *do* _(Stage 4)_ \
  #h(2.0em) Calibrate $(q^*, dot(q)^*)$ via @eq:ray–@eq:vel; `inject_state` & verify $phi_(A B) >= epsilon$. \
  #h(2.0em) *if* clearance fails *then* restore snapshot; mark $upright("L0")_("INF")$. \
  #h(1.0em) Collect diagnostics $bold(d)^((r))$; *if* $Psi(bold(d)^((r))) = 1$ *then break*. \
  #h(1.0em) *if* $r < K$ *then* $cal(G)_("IR")^((r+1)) arrow.l cal(R)_("VLM")(cal(G)_("IR")^((r)), bold(d)^((r)))$. _(Stage 5)_ \
  4. Score $Delta_("phys")(I_k)$ via @eq:delta and commit $M_i (I_k)$ via @eq:commit. \
  *Return:* $cal(S) = (cal(G)_("IR")^((r^*)), cal(A), Theta, X_(1:t), M_(1:t))$.
]

= Asymmetric Model Sizing & Training-Free Priority <sec:sizing>

Our architecture separates _specialized perceptual/geometric muscles_ from the _open-world physical reasoning brain_:
- *Perception and 3D/part backbones (0.3B–4B, frozen):* Dense tracking, metric depth, and single-image 3D/part lifting (SAM 2, MoGe, SAM 3D Objects / Hunyuan3D-2, PartField) operate naturally in the 0.3B–4B band—comparable to task-pretrained visuomotor policies such as $pi_(0.5)$ @pi05—because they are specialized feedforward models trained on massive task-specific corpora.
- *Zero-shot physical reasoning & diagnostic refiner ($>= 27"B"$ primary; 4B/9B/27B scaling curve):* Offline per-scene factorization does not face 50 Hz control latency and fails under blind 4B zero-shot inference. Primary validation runs training-free with `Qwen3.5-27B`, paired with a 4B/9B/27B scaling ablation testing whether $K in {2, 3}$ diagnostic rounds recover small-VLM errors.
- *No fast-layer neural dynamics training before falsification:* Analytical $Phi_("bridge")$ and explicit solver equations replace learned flow-matching handover networks; distilling verified closed-loop trajectories into a 4B–9B reasoner is deferred strictly until *H1–H3* pass zero-shot evaluation.

= Falsifiable Hypotheses & Dual-Track Protocol <sec:protocol>

#assumption("A1", "Factorized Sufficiency")[
  Two-plane orthogonal axes and Entity/Part primitives (Definition 2) express composite detachment, fission, containment, articulation, and rigid-flexible motion without mid-rollout remeshing. _Falsification:_ composite scenes diverge or deadlock despite valid part geometry.
]
#assumption("A2", "Handover Basin Controllability")[
  Observability-weighted $Phi_("bridge")$ with $bold(omega) times bold(r)$ de-spiking and transactional write-back places transitions inside the solver stability basin. _Falsification:_ no velocity-jump reduction or worse held-out IoU over direct switching.
]
#assumption("A3", "Diagnostic Disambiguation")[
  Structured simulator diagnostics resolve single-pass VLM overconfidence and monocular occlusion/material ambiguity within $K <= 3$ rounds. _Falsification:_ no consistency or held-out IoU gain over $K = 0$.
]

=== Testable Hypotheses
*H1 (Unified Real2Sim lift):* outperforms HAT-4D (`HIF=0`), non-layered `OVOW + physics`, and always-on rigid simulation on Track A and Track B.
*H2 (Orthogonal multi-view gain):* factorized Entity/Part representation outperforms mutually exclusive 5-way single-label routing on composite rigid-flexible and topological scenes.
*H3 (Closed-loop necessity):* ablating $Phi_("bridge")$, $cal(H)_("cav")$, worthiness gating, or refinement rounds ($K = 0$ vs. $1$ vs. $2$–$3$) degrades handover stability, physical validity, and tail forecasting.

=== Leak-Free Dual-Track Protocol on MVOIK-4D
All inference strips case names, ground-truth regime tags, and held-out viewpoints on `MVOIK-4D/with_gt` ($n = 30$ scenes; fast conformance gate uses 6 named fixtures covering rigid fall, cup containment, apple fission, elastic compression, heterogeneous `bag_detach`, and OOD abstention):
1. *Track A ($100\%$ reconstruction):* held-out `eval_0..eval_3` IoU/PSNR/LPIPS, scale-normalized max interpenetration, floating ratio, handover velocity jump ($"m/s"$), fixed-time external-impulse survival, and explicit $upright("L0")$ accounting.
2. *Track B ($80\%$ prefix forecasting):* perception, IR compilation, cavity carving, and refinement consume strictly $V_(1:0.8T)$—enforced by an automated tail-corruption invariance test—and score held-out tail frames with fixed lineage matching and missing-child penalties.

#set text(size: 8.6pt)
#bibliography("references.bib", style: "ieee")
