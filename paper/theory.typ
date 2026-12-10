#set document(
  title: [Simulate What You Can Defend: Evidence-Gated Selective Physics for Monocular 4D Interaction Real2Sim],
  author: "Anonymous Authors",
)
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(font: ("New Computer Modern", "Libertinus Serif"), size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 0.95em)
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
// Environments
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
  #text(fill: accent, weight: "bold")[#kind#if num != none [ #num]#if title != none [ (#title)].] #body
]

#let definition(num, title: none, body) = envbox("Definition", num, accent-def, title, body)
#let proposition(num, title: none, body) = envbox("Proposition", num, accent-prop, title, body)
#let theorem(num, title: none, body) = envbox("Theorem", num, accent-prop, title, body)
#let lemma(num, title: none, body) = envbox("Lemma", num, accent-lem, title, body)
#let corollary(num, title: none, body) = envbox("Corollary", num, accent-lem, title, body)
#let remark(title: none, body) = envbox("Remark", none, accent-rem, title, body)
#let proof(body) = block(width: 100%, breakable: true, inset: (left: 10pt, right: 4pt, top: 2pt, bottom: 4pt))[#emph[Proof.] #body #h(1fr) $square$]

#let algorithm(caption, body) = figure(
  kind: "algorithm",
  supplement: [Algorithm],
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
// Title
// ---------------------------------------------------------------------------
#align(center)[
  #text(size: 16pt, weight: "bold")[Simulate What You Can Defend:] \
  #v(0.15em)
  #text(size: 13pt, weight: "bold")[Evidence-Gated Selective Physics for Monocular 4D Interaction Real2Sim]
  #v(0.7em)
  #text(size: 10.5pt)[Anonymous Authors] \
  #text(size: 9pt, style: "italic")[Technical manuscript: formulation, guarantees, and pre-registered evaluation protocol]
]

#v(0.6em)
#block(inset: (x: 2.2em))[
  #align(center, text(weight: "bold")[Abstract])
  #v(0.2em)
  #text(size: 9.5pt)[
    Turning a monocular video of hand--object interactions into an executable physical scene is ill-posed: human forces are unobserved, depth is ambiguous along camera rays, objects split or become enclosed, and any given simulator covers only part of the physical world. We argue that a Real2Sim system should not simulate everything it reconstructs, but should _defend_ every autonomous-physics decision with evidence it did not fit. We formulate *Selective Real2Sim* over the full, bidirectionally observed video: for each entity and each interaction phase, the system chooses kinematic replay, driven playback, or autonomous simulation, or abstains with a typed reason, including a typed escalation to a higher-tier solver when the scene requires capabilities the active backend lacks. Each activation is gated by (i) a solver-independent admissibility check on exported geometry, (ii) tri-state observation evidence that never treats "unknown" as "consistent", and (iii) a predictive gain measured on video frames masked out of fitting. Kinematic evidence becomes dynamic state through operators with explicit guarantees: a per-entity, SDF-feasible ray solve with a mass-free energy bound and a closed-form precision-weighted optimum; planar fission surgery that exactly conserves mass, linear and angular momentum, and kinetic energy; and two first-class higher-tier interfaces, `ContinuumHandoverState` for loaded elastic release and `InterfaceSurgeryProtocol` for non-planar cutting and peeling, whose conservation and identifiability properties we prove. A vision-language model compiles phases and structural priors only as ranked hypotheses that physics can veto. Lowering is engine-agnostic and capability-checked, with MuJoCo and the GPU engine Newton 1.0 (Warp, MuJoCo Warp, VBD) as interchangeable backends. We separate reconstruction fidelity from twin trustworthiness and score the latter by risk--coverage over analytic and cross-simulator counterfactual probes, on all 30 MVOIK-4D cases with ground truth and on DexYCB, HOI4D, and PhysTwin. This manuscript fixes the formulation, proofs, and evaluation protocol; it reports no empirical numbers.
  ]
]

#v(0.4em)

// ---------------------------------------------------------------------------
= Introduction <sec:intro>
// ---------------------------------------------------------------------------

Monocular 4D interaction reconstruction seeks an executable scene from a single video in which hands grasp, press, cut, carry, and release several objects. The default ambition is to "reconstruct everything, then simulate everything". For monocular input this ambition is ill-posed for five separate reasons: (i) the human agent applies forces that are never observed; (ii) depth is ambiguous along each camera ray, so a geometrically plausible placement may float or interpenetrate in 3D while matching every 2D silhouette; (iii) objects change topology through cutting, peeling, or separation; (iv) objects become enclosed or occluded, so absence of evidence is frequent and must not be read as evidence of consistency; (v) any simulator covers only a subset of the constitutive and topological phenomena present in the scene.

A simulated twin is valuable only where its autonomous physics can be defended. Elsewhere, kinematic replay of the observed trajectory is more faithful than a simulator that must guess unobserved forces. This observation recasts Real2Sim as a _selective prediction_ problem in the sense of selective classification [14]: the system may decline to simulate, and quality must then be reported jointly with coverage. Declining must be typed, because "the backend lacks the capability", "the evidence is empty", "the evidence contradicts the simulation", and "simulation offers no gain over replay" have different consequences for downstream users and for future solver upgrades.

Four technical obstacles separate this view from a working system. First, the activation decision must not reuse the evidence it was fitted on, otherwise the gate is circular. Second, admissibility must not depend on the solver that produced the rollout, otherwise competing methods cannot be judged on equal terms. Third, handing over an object from the hand to autonomous physics must not inject energy, shift the object off its calibrated ray, or rely on muted collisions. Fourth, the set of available solver capabilities is finite but growing, so a scene that today exceeds the backend (loaded elastic rebound, non-planar peeling) must be represented completely now and activated cleanly when a capable solver is plugged in.

*Contributions.* Each contribution is stated at the scope its evidence supports.

+ *Selective Real2Sim: formulation and decision procedure (C1).* We define activation over entity $times$ interval with ordered levels $"L3" succ "L2" succ "L1" succ "L0"$ and typed abstention and escalation codes. The decision procedure is provably total and single-valued (Proposition 2), non-circular with respect to trajectory-level fitted quantities (Lemma 5), and its coupled recheck is monotone and terminates (Proposition 3). Its support set is the greatest fixpoint of a load-bearing closure operator (Lemma 1) that grows monotonically with backend capability (Lemma 4), which makes escalation to higher-tier solvers sound by construction.
+ *State-transfer operators with guarantees and higher-tier interfaces (C2).* $Phi_"bridge"$ solves a per-entity, continuous, SDF-feasible depth along the calibrated ray, with sound and $2 eta$-complete feasible-set enumeration (Proposition 5), a closed-form precision-weighted optimum (Proposition 6), and a mass-free energy-jump bound. Planar fission surgery conserves mass, linear and angular momentum, and kinetic energy exactly (Proposition 1). `ContinuumHandoverState` and `InterfaceSurgeryProtocol` extend both operators to loaded continua and non-planar surgery, with release continuity (Proposition 7), specific-stiffness identifiability (Propositions 8 and 9), and partition conservation with an energy budget (Theorem 1).
+ *Anti-gaming evaluation protocol (C3).* Reconstruction fidelity $S_"recon"$ is separated from twin trustworthiness $S_"twin"$; non-executable entities score N/A rather than zero; twin quality is scored by risk--coverage (AURC) over analytic probes and cross-simulator synthetic ground truth generated by a different engine than the one executing the method. The protocol covers all 30 MVOIK-4D cases with ground truth, a pre-declared hard-case stratum, and DexYCB, HOI4D, and PhysTwin.

The factorized scene representation (ownership, forcing, observability) is a necessary substrate, not a separate contribution. Threshold values are calibrated on a synthetic calibration subset that is disjoint from every evaluation set; no numerical results are claimed in this manuscript.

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
      stage[*Perception & lifting* \ tracks, masks, metric depth, watertight assets],
      arr,
      stage[*VLM compiler* \ PhaseSpec + ranked hypotheses; no geometry],
      arr,
      stage[*Factorized Scene IR* \ WF1--WF6, derived topology],
      arr,
      stage[*Capability-restricted lowering* \ $"supp"$, $"LB"$, typed ESCALATE / OOD],
      arr,
      stage[*Evidence gate* \ $Psi$, tri-state $E_i (k)$, held-out $Delta_"phys"$],
    ),
    grid(
      columns: 7,
      align: horizon + center,
      column-gutter: 2pt,
      stage[*State transfer* \ $Phi_"bridge"$, planar fission, continuum / surgery interfaces],
      arr,
      stage[*Bounded refiner + monotone recheck* \ physics veto over priors],
      arr,
      stage[*Backends* \ MuJoCo $|$ Newton 1.0 (MJWarp, VBD) $|$ higher tiers],
      arr,
      stage[*Evaluation* \ $S_"recon"$, $S_"twin"$, coverage, AURC],
    ),
  ),
  caption: [Selective Real2Sim pipeline. Every stage below the VLM compiler is deterministic given its inputs; the compiler only ranks discrete hypotheses that the physics stages may veto.],
) <fig:pipeline>

// ---------------------------------------------------------------------------
= Related Work <sec:related>
// ---------------------------------------------------------------------------

*Monocular 4D interaction reconstruction.* Harness4D [1] lifts monocular RGB video of multi-object interactions into an editable scene through a closed-loop agent with BVH collision and solid-containment verification, regression-gated rollback, and interaction-specific kernels for cutting, pressing, and grasping, evaluated on MVOIK-4D. It is the closest prior work: same benchmark family, closed loop, geometric verification. From the abstract-level reading available to us, we find no per-entity decision of _whether_ to run autonomous dynamics and no typed abstention; whether it runs autonomous forward dynamics is pending full-text verification, and our claimed increment is restricted accordingly (see below). OVOW [9] performs open-vocabulary discovery with kinematic motion classification and support assembly but does not run autonomous forward physics. 4DCodeBench [11] evaluates monocular-to-code 4D reconstruction with synthetic ground truth including fracture. PSG-4D [13] introduces 4D panoptic scene graphs whose nodes and temporal relations resemble our ownership and event structure, without physics.

*Physics-grounded Real2Sim and digital twins.* PhysTwin [5] inversely fits spring--mass continua from sparse multi-view RGB-D and evaluates future prediction. CRISP [7] recovers humans and static scenes from monocular video with contact-guided completion and RL humanoid control. Support2Sim [8] estimates stable support configurations for static scenes. PhysGraph [3] and PhysX-Omni [6] infer physical properties with vision-language models for static scenes and generated assets. USDCraft [2] composes typed simulation-ready parts with re-check loops. OmniPhysGS [4] couples Gaussian representations to MPM constitutive families for generative dynamics. None of these decides per entity and per phase whether autonomous physics is warranted, and none reports abstention-aware twin quality.

*Kinematic--dynamic switching.* Zordan et al. [12] switch motion-capture characters from kinematic playback to simulation on impact and back. Our handover differs in three respects: the state to be handed over is monocular and therefore ray-ambiguous, the target configuration must be SDF-feasible, and the transfer carries a mass-free energy bound. We position $Phi_"bridge"$ as a method component, not a paradigm.

*Physics-fidelity evaluation and selective prediction.* GaussianBench [10] scores physical plausibility with PASS / FAIL / NA / INVALID outcomes on analytic probes; we adopt its outcome taxonomy for real-data counterfactual probes. Selective classification [14] frames abstention as a risk--coverage trade-off; we transfer that framing to twin trustworthiness.

*Simulators.* MuJoCo [15] provides a CPU multibody engine with complementarity-style contact. Newton 1.0 [16] is an open-source GPU engine built on NVIDIA Warp that hosts MuJoCo Warp for rigid and articulated bodies and Vertex Block Descent (VBD) [17] for deformables; we designate it as the high-performance and cross-solver tier behind the same lowering boundary as MuJoCo.

#figure(
  {
    set text(size: 7.4pt)
    set par(justify: false)
    table(
      columns: (1.25fr, 1.1fr, 1fr, 1.05fr, 0.95fr, 0.9fr, 0.9fr, 1.05fr),
      align: left + horizon,
      toprule,
      [*Work*], [*Input*], [*Dynamic multi-object video*], [*Autonomous forward dynamics*], [*Entity $times$ interval select / abstain*], [*Kin. $arrow.r$ dyn. handover*], [*Topology events*], [*Held-out / counterfactual eval.*],
      midrule,
      [Harness4D [1]], [mono RGB], [#cY MVOIK-4D], [#cP cut / press / grasp kernels; to verify], [#cN], [#cN], [#cY cutting kernel], [#cP violation metrics],
      [USDCraft [2]], [scan / image / text], [#cN static assets], [#cY sim-ready assets], [#cN], [#cN], [#cN], [#cN],
      [PhysGraph [3]], [multi-view RGB-D], [#cN static scenes], [#cP property inference], [#cN], [#cN], [#cN], [#cN],
      [OmniPhysGS [4]], [text / 3DGS], [#cN generative], [#cY MPM], [#cN], [#cN], [#cP], [#cN],
      [PhysTwin [5]], [sparse multi-view RGB-D], [#cP single object + hand], [#cY spring--mass], [#cN], [#cN], [#cN], [#cY future prediction],
      [PhysX-Omni [6]], [image], [#cN generative], [#cY assets], [#cN], [#cN], [#cN], [#cP benchmark],
      [CRISP [7]], [mono], [#cP human + static scene], [#cY RL humanoid], [#cN], [#cN], [#cN], [#cY tracking failure],
      [Support2Sim [8]], [video / image], [#cN static support], [#cP stable initial state], [#cN], [#cN], [#cN], [#cP],
      [OVOW [9]], [mono], [#cY], [#cN kinematic + support], [#cP VLM motion class], [#cN], [#cN], [#cP],
      [GaussianBench [10]], [benchmark], [--], [--], [--], [--], [--], [#cY PASS / FAIL / NA / INVALID],
      [4DCodeBench [11]], [benchmark, mono $arrow.r$ code], [#cY], [#cP], [#cN], [#cN], [#cY fracture], [#cY synthetic GT],
      [Zordan et al. [12]], [motion capture], [humans], [#cY], [#cN], [#cY], [#cN], [#cN],
      [PSG-4D [13]], [RGB-D / point cloud], [#cY], [#cN], [#cN], [#cN], [#cN], [#cN],
      midrule,
      [*Ours*], [mono RGB(A)], [#cY], [#cY where activated], [#cY typed], [#cY on-ray + energy bound], [#cY planar; non-planar via escalation], [#cY risk--coverage],
      bottomrule,
    )
  },
  caption: [Positioning. #cY: supported by the abstract; #cP: partial or requires full-text verification; #cN: not found in the abstract. Entries reflect abstract-level reading as of 2026-12-11.],
) <tab:compare>

*Increment over Harness4D.* The admissibility checker $Psi$ (@sec:psi) is of the same family as Harness4D's BVH and containment checks and is not claimed as a contribution; our increments inside $Psi$ are the non-ballistic floating definition that excludes hand-contact frames and the mass-free energy-jump term. Best-so-far hypothesis enumeration is likewise not claimed. The claimed increments are (a) the held-out, admissibility-first activation gate with typed abstention and escalation (C1), (b) the state-transfer operators with guarantees (C2), and (c) counterfactual risk--coverage evaluation (C3). If full-text reading shows that Harness4D already performs selective autonomous simulation, C1 narrows to the non-circular gate and the typed abstention semantics.

// ---------------------------------------------------------------------------
= Factorized Scene IR and Capability-Restricted Lowering <sec:ir>
// ---------------------------------------------------------------------------

== Problem setting <sec:setting>

The input is a full monocular video $V_(1:T) = {I_1, dots, I_T}$ (RGB, or RGBA where alpha mattes are provided) with calibrated intrinsics $bold(K)_"cam"$ and camera center $bold(c)$. Reconstruction is _full-video and bidirectional_: estimates at time $t$ may use frames before and after $t$, as in smoothing rather than filtering. The output is an executable hybrid scene
$ cal(S) = (cal(G)_"IR", cal(A)(t), Theta, X_(1:T), M) , $ <eq:scene>
where $cal(G)_"IR"$ is the factorized scene IR, $cal(A)(t)$ are piecewise-constant, event-evolving assets, $Theta$ are physical parameters, $X_(1:T)$ are trajectories, and $M$ assigns a mode and reason code to every entity--interval pair. Frames inside the video are masked from fitting only for the internal activation gate (@sec:gain); evaluation evidence comes from held-out cameras, ground-truth point clouds, and synthetic ground truth, never from the input frames.

== The factorized scene IR <sec:irdef>

#definition(1, title: [Factorized Scene IR])[
  A factorized scene IR is a tuple $cal(G)_"IR" = (cal(E), cal(P), cal(R), cal(C)_"IR", cal(E)_"ev", cal(H), cal(W))$ with the following components.
  - $cal(E)$ is a finite set of entities.
  - $cal(P)$ is a finite set of parts with owner map $pi: cal(P) -> cal(E)$. Each part $p$ carries a constitutive class $kappa(p) in bb(K) = {"rigid", "elastic_solid", "flexible_1d_2d", "plastic_or_fracture", "fluid_or_multiphysics"}$, an interface type $iota(p) in {"solid", "hollow"}$, a watertight geometry $Omega_p$, and parameters $theta_p$.
  - $cal(R)$ is the ownership map $"own": cal(E) -> {"indep"} union {"attached"(e', c)} union {"derived"(e', "ev")}$; the parent relation it induces is a forest.
  - $cal(C)_"IR"$ is a set of constraints $c = ("kind", p_a, p_b, T_c, "params")$ with activity interval $T_c = [tau_"on", tau_"off")$ and $"kind" in {"bilateral_coupling", "cohesive_interface", "boundary_attachment", "revolute", "prismatic"}$. The IR contains no contact-exclusion primitive; collision exemption exists only inside the handover operator (@sec:bridge). Hollow-shell colliders are derived from $iota$, not declared.
  - $cal(E)_"ev"$ is a set of events $"ev" = ("kind", tau_"ev", "parents", "children")$ with $"kind" in {"fission", "grasp_engage", "grasp_release", "occlusion_reveal", "field_entry"}$.
  - $cal(H)$ (PhaseSpec) is a partition of $[0, T]$ into intervals $I_1, dots, I_n$ together with forcing, observability, and support tables
  $ f: cal(E) times [n] -> bb(F), quad o: cal(E) times [n] -> bb(O), quad s: cal(E) times [n] -> {"observed", "disproved", "unknown"}, $
  where $bb(F) = {"autonomous", "agent_grasp", "tool_mediated", "self_actuated"}$ and $bb(O) = {"fully_visible", "contact_occluded", "enclosed_unobserved"}$.
  - $cal(W)$ is a set of handover windows $W_k = [t_k^(-), t_k^(+)]$, placed only at boundaries where $f(i, k-1) != "autonomous"$ and $f(i, k) = "autonomous"$ for some entity $i$.
]

Observability is orthogonal to the interface type: contents of a transparent hollow container are `fully_visible`. Support is tri-state so that occlusion yields `unknown`, never `disproved`.

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    toprule,
    [*Condition*], [*Statement*],
    midrule,
    [WF1], [The intervals are disjoint and half-open and $union.sq.big_(k=1)^n I_k = [0, T]$.],
    [WF2], [Every event time $tau_"ev"$ is an interval boundary.],
    [WF3], [Alive set $A(tau)$: a `derived` child exists only for $tau >= tau_"ev"$; before $tau_"ev"$ its matter belongs to the parent.],
    [WF4], [Both endpoints of every constraint are alive throughout $T_c$.],
    [WF5], [The ownership relation $cal(R)$ is acyclic.],
    [WF6], [Each window $W_k$ corresponds to exactly one driven-to-autonomous boundary.],
    bottomrule,
  ),
  caption: [Well-formedness conditions, enforced by schema validators.],
) <tab:wf>

*Derived topology.* Topology is not an input. The function $"top"(e)$ returns the first applicable label in the order: (1) `fission` if $e$ is the parent of a fission event; (2) `articulated` if a revolute or prismatic constraint acts on $e$ or $e$ has an `attached` child; (3) `detachable` if a coupling or cohesive constraint on $e$ has $tau_"off" < infinity$; (4) `merging` if a `grasp_engage` event acts on $e$ without a later release; (5) `intact` otherwise. Because the last label is a catch-all and the order is fixed, $"top"$ is total and deterministic, and topology carries no information beyond $(cal(C)_"IR", cal(E)_"ev", cal(R))$.

== Capability domain and the load-bearing graph <sec:cap>

The constitutive demand of an entity is $cal(K)(e) = {kappa(p) : pi(p) = e}$. Its constraint demand $cal(U)(e)$ contains the kinds of all constraints touching $e$; the token `hollow_shell` if $e$ has a hollow part; the token `continuum_loaded_handover` if $e$ has a continuum part and some window $W_k$ violates the unloaded precondition of @sec:continuum; and the token `nonplanar_cut` if $e$ is the parent of a fission event whose separating surface is not planar. A backend $cal(B)$ declares capabilities $(bb(K)_cal(B), bb(U)_cal(B))$, and coverage is the predicate
$ "cov"_cal(B) (e) = [cal(K)(e) subset.eq bb(K)_cal(B)] and [cal(U)(e) subset.eq bb(U)_cal(B)] . $ <eq:cov>

The _load-bearing_ relation $"LB" subset.eq cal(E)^2$ contains $(e, a)$ whenever (i) a persistent constraint joins $e$ and $a$; (ii) $e$ and $a$ are related by `attached` ownership; (iii) $a$ occupies a hollow part of $e$; or (iv) $e$ and $a$ are related by `derived` ownership, in either direction, because surgery transfers matter between them. Mere contact adjacency is not load-bearing.

#definition(2, title: [Capability-restricted reachable subgraph])[
  For a backend $cal(B)$ let
  $ S_0 = {e in cal(E) : "cov"_cal(B) (e)}, quad S_(j+1) = {e in S_j : forall a, (e, a) in "LB" => a in S_j} . $ <eq:supp>
  The sequence is non-increasing; its limit is $"supp"_cal(B)$. The restriction $cal(G)|_("supp")$ keeps the entities in $"supp"_cal(B)$, their parts, the constraints with both endpoints in $"supp"_cal(B)$, the windows of retained entities, and $cal(H)$ restricted to the retained entities.
]

Let $F(S) = {e in S_0 : forall a, (e, a) in "LB" => a in S}$ for $S subset.eq S_0$. $F$ is monotone: $S subset.eq S'$ implies $F(S) subset.eq F(S')$.

#lemma(1, title: [Greatest fixpoint])[
  The sequence @eq:supp stabilizes after at most $abs(S_0) <= abs(cal(E))$ strict decreases, and $"supp"_cal(B)$ is the greatest fixpoint of $F$.
]
#proof[
  By construction $S_(j+1) = S_j inter F(S_j) subset.eq S_j$; a strictly decreasing chain of subsets of $S_0$ has length at most $abs(S_0)$, so the sequence stabilizes at some $S^*$. We show $F(S_j) subset.eq S_j$ for all $j$ by induction. For $j = 0$ this holds since $F$ maps into $S_0$. If $F(S_j) subset.eq S_j$, then monotonicity and $S_(j+1) subset.eq S_j$ give $F(S_(j+1)) subset.eq F(S_j)$, hence $F(S_(j+1)) subset.eq S_j inter F(S_j) = S_(j+1)$. At the limit, $S^* = S^* inter F(S^*)$ gives $S^* subset.eq F(S^*)$, and the induction gives $F(S^*) subset.eq S^*$, so $S^*$ is a fixpoint. For maximality, let $X subset.eq S_0$ satisfy $X subset.eq F(X)$. If $X subset.eq S_j$ then $X subset.eq F(X) subset.eq F(S_j)$, so $X subset.eq S_(j+1)$. Hence $X subset.eq S^*$ for every post-fixpoint $X$, and by the Knaster--Tarski characterization $S^*$ is the greatest fixpoint.
]

#lemma(2, title: [Reachability characterization])[
  Let $"Reach"(e)$ be the set of entities reachable from $e$ by directed $"LB"$-paths, including $e$. Then $e in "supp"_cal(B)$ if and only if $"Reach"(e) subset.eq S_0$.
]
#proof[
  ($arrow.l.double$) Let $R = {e : "Reach"(e) subset.eq S_0}$. Then $R subset.eq S_0$, and for $e in R$ and $(e, a) in "LB"$ we have $"Reach"(a) subset.eq "Reach"(e) subset.eq S_0$, so $a in R$; thus $R subset.eq F(R)$, and Lemma 1 gives $R subset.eq "supp"_cal(B)$. ($arrow.r.double$) Since $"supp"_cal(B) subset.eq F("supp"_cal(B))$, every $"LB"$-successor of an element of $"supp"_cal(B)$ lies in $"supp"_cal(B)$; by induction on path length $"Reach"(e) subset.eq "supp"_cal(B) subset.eq S_0$.
]

Lemma 2 states the propagation rule precisely: abstention propagates only along load-bearing relations. A liquid inside a cup makes the cup abstain; an object merely touched by the hand does not.

#lemma(3, title: [Restriction preserves well-formedness and coverage])[
  If $cal(G)_"IR"$ satisfies WF1--WF6, then $cal(G)|_("supp")$ satisfies WF1--WF6 and $"cov"_cal(B) (e)$ holds for every retained entity. Moreover, no $"LB"$ edge leaves $"supp"_cal(B)$.
]
#proof[
  WF1 and WF2 concern the interval partition, which is unchanged. WF3: a retained `derived` child has its parent retained, because derived ownership is in $"LB"$ and Lemma 2 applies. WF4 holds because only constraints with both endpoints retained are kept. WF5: a sub-relation of an acyclic relation is acyclic. WF6: retained windows are a subset of the original windows and keep their boundaries. Coverage follows from $"supp"_cal(B) subset.eq S_0$, and closure under $"LB"$ from $"supp"_cal(B) subset.eq F("supp"_cal(B))$.
]

== Abstained neighbors <sec:neighbors>

#definition(3, title: [Abstained-neighbor boundary semantics])[
  Let $a in.not "supp"_cal(B)$ be contact-adjacent to $"supp"_cal(B)$; by Lemma 3 the adjacency is not load-bearing. If $a$ has a geometric proxy and a kinematic estimate, it is inserted into the lowered scene as a _one-way prescribed-trajectory collider_ $chi_a (tau)$ of infinite effective mass, whose pose follows the replayed trajectory. Otherwise $a$ is omitted and the omission is recorded in the diagnostics.
]

The retained subsystem is then an open mechanical system with a time-varying, Lipschitz boundary; momentum exchanged with $chi_a$ is not conserved within the subsystem, so energy-jump checks (@sec:psi) are not applied to colliders. The same construction is used when the coupled recheck (@sec:recheck) demotes an entity.

== Engine-agnostic lowering and the backend registry <sec:lowering>

A lowering $cal(L)_cal(B): cal(G)|_("supp") -> cal(S)_cal(B)$ maps the restricted IR to a backend scene. By Lemma 3 it is always applicable. All solver-private mechanics (contact parameters, constraint stabilization, decomposition into convex pieces such as CoACD [22]) remain strictly below $cal(L)_cal(B)$; everything above it, including the admissibility checker $Psi$, reads only exported posed meshes and a finiteness flag. This is the _Lowering Isolation_ invariant.

The active registry $frak(B)$ contains MuJoCo 3.x [15] (CPU; rigid, articulated, hollow via bounded convex shells) and Newton 1.0 [16] (GPU; MuJoCo Warp for rigid and articulated bodies, VBD [17] for deformables), and admits higher tiers (pre-stressed continua, interface surgery) as they become available. A coupled scene runs on one backend, selected by
$ cal(B)^* = argmax_(cal(B) in frak(B)) ( abs("supp"_cal(B)), - "cost"_cal(B) ) $ <eq:backend>
in lexicographic order, with ties broken by a fixed registry order. Newton additionally serves as the batched GPU engine for the fold-wise rollouts of @sec:gain and the counterfactual probes of @sec:eval.

#lemma(4, title: [Capability monotonicity])[
  If $bb(K)_cal(B) subset.eq bb(K)_(cal(B)')$ and $bb(U)_cal(B) subset.eq bb(U)_(cal(B)')$, then $"supp"_cal(B) subset.eq "supp"_(cal(B)')$.
]
#proof[
  Coverage is monotone in the declared capabilities, so $S_0^cal(B) subset.eq S_0^(cal(B)')$, and therefore $F_cal(B) (S) subset.eq F_(cal(B)') (S)$ for every $S$. A post-fixpoint $X subset.eq F_cal(B) (X)$ is then a post-fixpoint of $F_(cal(B)')$, and Lemma 1 gives $"supp"_cal(B) subset.eq "supp"_(cal(B)')$.
]

#corollary(1, title: [Clean escalation])[
  Registering a backend whose capabilities extend those of $cal(B)^*$ never removes an entity from the support; entities whose only obstruction was a newly covered token enter it without any change to $cal(G)_"IR"$.
]

// ---------------------------------------------------------------------------
= Evidence-Gated Selective Activation and Admissibility <sec:gate>
// ---------------------------------------------------------------------------

This section defines, for every entity $i$ and interval $k$, the evidence used to decide the mode, the decision function itself, and the two loops (refiner and coupled recheck) that interact with it. @alg:overall summarizes the procedure.

#algorithm([Selective Real2Sim compilation over the full video])[
  *Input:* full video $V_(1:T)$, calibration, active backend registry $frak(B)$. \
  *Output:* mode map $M$ with reason codes, twin flags $A$, executable scene $cal(S)$.
  + Perception and lifting through external oracles (tracks, masks, metric depth, watertight assets).
  + The VLM compiler emits PhaseSpec proposals and ranked structural hypotheses (Definition 6).
  + Assemble $cal(G)_"IR"$, validate WF1--WF6, derive topology.
  + For each $cal(B) in frak(B)$ compute $"supp"_cal(B)$ (Definition 2); select $cal(B)^*$ by @eq:backend.
  + *for each* $(i, k)$ with $i in "supp"$, $f(i, k) = "autonomous"$, and $"N3"_i (k)$ *do*
    + Run the bounded refiner (@alg:refiner) to obtain $h^*$ and $Psi_i^"phys" (k)$.
    + Build blocked folds on $O_i (k)$; compute $hat(Delta)_i (k)$ and $hat("SE")_i (k)$ (@sec:gain).
    + Evaluate $"obs_ok"_i (k)$ and $G_i (k)$.
  + Assign $M_i (k)$ for all $(i, k)$ by Definition 4; apply $Phi_"bridge"$ on each window preceding an $"L3"$ interval.
  + Run the monotone coupled recheck (@alg:recheck); compute $A_i$ (Definition 5).
  + Final $"L3"$ rollouts may refit parameters on all frames; modes are frozen.
] <alg:overall>

== Necessary conditions <sec:necessary>

- $"N1"_i := i in "supp"_(cal(B)^*)$ (reachability under the active backend).
- $"N2"_i (k) := f(i, k) = "autonomous"$. Both `self_actuated` and `tool_mediated` count as driven.
- $"N3"_i (k)$ (non-trivial dynamics) is the disjunction of: $s(i, k) = "disproved"$; a release or fission event at the start of $I_k$; observed displacement $>= epsilon_x$ or rotation $>= epsilon_theta$ within $I_k$; a support gap $> epsilon_c$ at the start of $I_k$. $"N3"$ does not depend on observability: occlusion alone never triggers activation.

== Tri-state observation evidence <sec:evidence>

The observable frames of $i$ in $I_k$ are $O_i (k) = {t in I_k : "area"(m_t^i) >= a_"min" and not "occluded"_i (t)}$, and the evidence set adds the first reveal frame after $I_k$:
$ E_i (k) = O_i (k) union {"first reveal of" i "after" I_k} . $ <eq:evidence>
Observation consistency is three-valued, $"obs_ok"_i (k) in {top, bot, "unk"}$, with $"obs_ok"_i (k) = "unk"$ if and only if $E_i (k) = emptyset$. Otherwise
$ "obs_ok"_i (k) = [ max_(t in E_i (k)) macron(ell) (hat(x)^"phys", t) <= tau_"obs" (o) ] and [ max_(t in E_i (k), "conf"_R (t) >= c_R) angle (R_t^"phys", R_t^"obs") <= tau_"rot" (o) ] , $ <eq:obsok>
with observability-dependent tolerances and rotation compared only on frames with rotation confidence at least $c_R$. "Unknown" is never conflated with "consistent": the decision function branches on $"unk"$ before it reads $top$ or $bot$.

== Non-circular held-out predictive gain <sec:gain>

*Per-frame loss.* For a predicted posed mesh $hat(x)_t$, observed mask $m_t$, observed centroid $c_t^"obs"$, and bounding-box diagonal $d_t$ (pixels),
$ macron(ell) (hat(x), t) = min ( 2, [1 - "IoU" (Pi_"sil" (hat(x)_t), m_t)] + norm("proj" (c(hat(x)_t)) - c_t^"obs")_2 / d_t ) . $ <eq:lbar>
The loss is dimensionless and bounded. The IoU term captures rotation-only failures (for instance toppling) whose centroid error is small.

*Blocked masked-frame cross-validation.* Split $O_i (k)$ into $B$ contiguous blocks $M_1, dots, M_B$ of at least 0.25 s each and set the fitting set of fold $b$ to $F_b = O_i (k) without M_b$. The kinematic predictor $hat(x)_b^"kin"$ interpolates the poses on $F_b$ with PCHIP for position and $C^1$ Lie--Hermite interpolation on $"SO"(3)$ for orientation, with constant-velocity extrapolation at the ends. The physics predictor $hat(x)_b^"phys"$ estimates its initial state only from $F_b$ (through $Phi_"bridge"$ when $I_k$ starts at a handover), fits friction and restitution on a grid of at most nine points using only $F_b$, and then rolls out open-loop over $I_k$.

*Gain estimate.* With $M = union.big_b M_b$ and $b(t)$ the fold whose mask contains $t$,
$ hat(Delta)_i (k) = 1 / abs(M) sum_(t in M) d_t, quad d_t = macron(ell) (hat(x)_(b(t))^"kin", t) - macron(ell) (hat(x)_(b(t))^"phys", t) . $ <eq:gain>
Because $d_t$ is serially correlated, $hat("SE")_i (k)$ is computed by the moving-block bootstrap [18]: with block length $L = ceil(0.25 "s" dot "fps")$, draw $ceil(abs(M) / L)$ overlapping blocks of consecutive $d_t$ with replacement, average, repeat 1000 times, and take the standard deviation of the replicates.

*Admissibility-first gate.*
$ G_i (k) = [ hat(Delta)_i (k) - z_alpha hat("SE")_i (k) > delta ] or [ Psi_i^"kin" (k) = 0 and hat(Delta)_i (k) + z_alpha hat("SE")_i (k) >= -delta ] . $ <eq:gate>
The gate compares replay and physics lexicographically: first by admissibility, then by held-out prediction. The first disjunct is a one-sided superiority test with margin $delta$. The second is a non-inferiority test with margin $delta$, admitted only when replay is physically inadmissible ($Psi^"kin" = 0$, for instance floating caused by depth error) and physics is not significantly worse in 2D. A physically impossible replay therefore cannot win merely by being accurate in projection. When replay is admissible and physics shows no significant gain, the entity is `L0/LOW_GAIN`: replay suffices, and twin trustworthiness is judged separately (Definition 5). The margin $delta$ is dimensionless ($delta = 0.02$ corresponds to roughly 2% IoU); $delta$ and $z_alpha$ are calibrated on the synthetic calibration subset only.

#lemma(5, title: [Non-circularity])[
  For every fold $b$, all trajectory-level quantities fitted by $hat(x)_b^"kin"$ and $hat(x)_b^"phys"$ (interpolation knots, initial state, friction, restitution) are functions of the observations on $F_b$ and of fold-independent inputs shared by both predictors (IR, asset geometry). Hence perturbing the observations on $M_b$ leaves both fold-$b$ predictors unchanged, and the scoring frames of fold $b$ are disjoint from its fitting frames. Evaluation evidence (held-out cameras, ground-truth point clouds, synthetic ground truth) is never an input of the method, so gate evidence and evaluation evidence are disjoint.
]
#proof[
  By construction the fold-$b$ fitting routines receive only the observation sequence restricted to $F_b$, and $M_b inter F_b = emptyset$. The shared inputs enter both predictors identically and therefore cannot favor either in @eq:gain. The method's data interface admits only input-video frames and calibration; evaluation artifacts are read only by the evaluation code. Final $"L3"$ rollouts may refit on all frames after the decision, but the decision is frozen at that point and does not depend on the refit.
]

== Solver-independent admissibility $Psi$ <sec:psi>

$Psi$ reads only the exported posed collision meshes, sampled at every frame and at simulation rate inside handover windows, and queries them with BVH-accelerated signed distances (Open3D ray-casting scenes on CPU; Warp meshes on GPU). Let $phi_j (x, tau)$ be the signed distance from $x$ to the posed surface of object $j$, negative inside. For hollow parts, $phi_j$ is the distance to the shell solid, so the cavity counts as exterior and occupants are not mistaken for penetration. The ground has $phi(x) = x_z - z_"floor"$. Let $ell_i = "Vol"_i^(1 slash 3)$. Adjacent parts of the same entity joined by an articulation are exempt from mutual penetration, as is standard.

*Penetration.*
$ e_("pen",i) (k) = 1 / ell_i q_(0.99) { max(0, - min_(j != i) phi_j (x, tau)) : x in V_i (tau), tau in I_k } . $ <eq:epen>

*Non-ballistic floating.* With $"gap"_i (tau)$ the distance from $i$ to the nearest other surface (ground included), $a_i (tau)$ the centre-difference acceleration of the Savitzky--Golay-smoothed centre of mass, and $"hand"_i (tau)$ a hand-proximity mask produced by one fixed hand detector shared by all evaluated methods,
$ "float"_i (tau) = ["gap"_i (tau) > epsilon_c] and [norm(a_i (tau) - bold(g)) > epsilon_a] and [not "hand"_i (tau)], quad e_("float",i) (k) = abs({tau in I_k : "float"_i (tau)}) / abs(I_k) . $ <eq:efloat>
Free flight ($a_i approx bold(g)$) is not floating, and hand-contact frames are excluded with a mask that is not the method's own forcing label, so the definition is not circular.

*Mass-free energy jump.* At a window $W_k$, let $v_i^(+)$, $omega_i^(+)$ be the post-handover velocities and $v_i^"ref"$, $omega_i^"ref"$ the de-spiked observed reference estimated only from fitting frames. With $macron(I)_i = I_i slash m_i$ the gyration tensor and $Delta z_i$ the change of centre-of-mass height,
$ e_("jump",i) = max ( norm(v_i^(+) - v_i^"ref") / max(norm(v_i^"ref"), sqrt(g ell_i)), abs( (Delta z_i) / ell_i + (norm(v_i^(+))^2 - norm(v_i^"ref")^2) / (2 g ell_i) + (omega_i^(+ top) macron(I)_i omega_i^(+) - omega_i^("ref" top) macron(I)_i omega_i^"ref") / (2 g ell_i) ) ) . $ <eq:ejump>
The floor $sqrt(g ell_i)$ is the characteristic free-fall speed and prevents division by zero at rest.

#lemma(6, title: [Mass independence and dimensional consistency])[
  The second argument of @eq:ejump equals $abs(Delta E_i) slash (m_i g ell_i)$, where $E_i = m_i g z_i + 1/2 m_i norm(v_i)^2 + 1/2 omega_i^top I_i omega_i$. Under uniform density, $e_("jump",i)$ is invariant under $m_i |-> s m_i$ for every $s > 0$, and all terms of @eq:epen, @eq:efloat, @eq:ejump are dimensionless.
]
#proof[
  Factor $m_i$ out of $E_i$: $E_i = m_i (g z_i + 1/2 norm(v_i)^2 + 1/2 omega_i^top macron(I)_i omega_i)$. Dividing $Delta E_i$ by $m_i g ell_i$ yields exactly the second argument. Under uniform density $I_i$ scales with $m_i$, so $macron(I)_i$ depends only on shape and the expression contains no mass. Lengths are divided by $ell_i$, squared speeds by $g ell_i$, and the gyration tensor carries units of length squared, so every term is dimensionless.
]

Since the monocular setting does not identify mass, this normalization is what makes the energy check well defined. Thresholds are applied to normalized errors $tilde(e)_(dot.op) = e_(dot.op) slash tau_(dot.op)$, and
$ Psi_i (k) = "finite" and tilde(e)_("pen",i) <= 1 and tilde(e)_("float",i) <= 1 and tilde(e)_("jump",i) <= 1 , $ <eq:psi>
where "finite" states that every exported state is finite and no solver reset occurred; it is the only solver-sourced quantity. $Psi^"kin"$ applies the same checker to the replayed trajectory and $Psi^"phys"$ to the simulated one.

#lemma(7, title: [Solver independence])[
  If two backends export identical posed-mesh sequences and finiteness flags, they receive identical $Psi$ values; $Psi$ is therefore applicable unchanged to any method that exports meshes, including baselines.
]
#proof[
  @eq:epen, @eq:efloat, @eq:ejump, and @eq:psi are functions of the exported meshes, the shared hand mask, the reference estimates, and the finiteness flag alone.
]

== Ordered decision function <sec:decision>

Let $"Miss"(i) = union.big_(a in "Reach"(i)) [(cal(K)(a) without bb(K)_(cal(B)^*)) union (cal(U)(a) without bb(U)_(cal(B)^*))]$ be the missing capabilities along load-bearing paths, and let $cal(T)_"esc"$ be the set of tokens that have a registered higher-tier interface (@sec:highertier), for instance `continuum_loaded_handover`, `nonplanar_cut`, and `elastic_solid` when no deformable backend is active. Define $"esc"(i) = ["Miss"(i) != emptyset and "Miss"(i) subset.eq cal(T)_"esc"]$.

#definition(4, title: [Mode decision])[
  For $i in cal(E)$ and $k in [n]$, $M_i (k)$ is the output of the first row of @tab:decision whose condition holds.
]

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (center, left, left),
    toprule,
    [*Row*], [*Condition (first match)*], [*Output (level, reason)*],
    midrule,
    [1a], [$not "N1"_i and "esc"(i)$], [`(L0, ESCALATE[Miss(i)])` with interface payload],
    [1b], [$not "N1"_i and not "esc"(i)$], [`(L0, OOD)`],
    [2], [$not "N2"_i (k)$], [`(L1, DRIVEN)`],
    [3], [$not "N3"_i (k)$], [`(L0, LOW_GAIN·no_trigger)`],
    [4], [$Psi_i^"phys" (k) = 0$ for the refiner's best hypothesis, including a failed handover transaction], [`(L0, INFEASIBLE)`],
    [5], [$E_i (k) = emptyset$], [`(L0, UNVERIFIABLE)`],
    [6], [$"obs_ok"_i (k) = bot$], [`(L0, INCONSISTENT)`],
    [7], [$G_i (k)$], [`(L3, ACTIVE)`; the preceding window, if any, is `L2`],
    [8], [otherwise], [`(L0, LOW_GAIN)`],
    bottomrule,
  ),
  caption: [Ordered decision function. `ESCALATE` differs from `OOD` in that it carries a complete `ContinuumHandoverState` or `InterfaceSurgeryProtocol` payload and is lifted automatically when a conforming backend is registered (Corollary 1).],
) <tab:decision>

#proposition(2, title: [Totality and single-valuedness])[
  For every input, $M_i (k)$ takes exactly one value. Moreover, $"obs_ok"_i (k)$ is read only when it is defined ($!= "unk"$).
]
#proof[
  Let $C_1, dots, C_8$ denote the row conditions in order, with rows 1a and 1b merged into $C_1 = not "N1"_i$ and split by the Boolean $"esc"(i)$, which partitions $C_1$ into two disjoint cases. Row 8 is the complement of $C_1 or dots or C_7$, so at least one row applies (existence). The output is that of the smallest index $j$ with $C_j$ true, which is unique (uniqueness). Row 6 is reached only if row 5 failed, that is $E_i (k) != emptyset$, which by definition implies $"obs_ok"_i (k) in {top, bot}$.
]

#corollary(2, title: [Every activation is defended])[
  $M_i (k) = "L3"$ implies $"N1"_i and "N2"_i (k) and "N3"_i (k) and Psi_i^"phys" (k) = 1 and E_i (k) != emptyset and "obs_ok"_i (k) = top and G_i (k)$.
]
#proof[
  Row 7 is reached only if the conditions of rows 1--6 are all false, and row 7 requires $G_i (k)$.
]

== Twin trustworthiness, decoupled from mode <sec:twin>

#definition(5, title: [Twin trustworthiness])[
  Let $cal(K)_i = {k : f(i, k) = "autonomous", E_i (k) != emptyset}$. Define $A_i (k) = "N1"_i and Psi_i^"phys" (k) = 1 and "obs_ok"_i (k) = top$, and $A_i = and.big_(k in cal(K)_i) A_i (k)$, with $A_i = 0$ when $cal(K)_i = emptyset$.
]

$A_i$ does not require $"N3"$ or the gain gate, so an entity in `L0/LOW_GAIN` (replay suffices for reconstruction) may still be a trustworthy twin for counterfactual queries. Conversely, $A_i = 0$ whenever there is no autonomous evidence at all. Reconstruction mode and twin trustworthiness answer different questions and are reported separately (@sec:eval).

== Bounded best-so-far refiner and the VLM compiler <sec:refiner>

#definition(6, title: [Commonsense compiler contract])[
  The vision-language compiler outputs only (i) PhaseSpec proposals, that is intervals with forcing, observability, support, and event kinds, each with boundary evidence from $\{$flow peak, contact proximity, split frame, VLM only$\}$; and (ii) a prior ranking $p_"VLM"$ over a finite hypothesis space $cal(H)_i$ generated by discrete switches over interface type $iota$, constitutive class $kappa$, ownership, and coupling. It cannot output geometry, poses, trajectories, collision exemptions, or topology labels. Prompts are case-independent templates.
]

Coupling hypotheses are accepted only if a co-motion test on the evidence frames passes: with $Delta(dot.op)$ the deviation of the relative transform $T_c^(-1) T_e$ from its temporal mean,
$ max_(t in E) [ norm(Delta p_(c e) (t)) / ell_e + norm(log Delta R_(c e) (t)) ] <= tau_"co" . $ <eq:comotion>

#algorithm([Bounded best-so-far refiner with physics veto])[
  *Input:* IR $cal(G)$, entity--interval $(i, k)$, hypothesis space $cal(H)_i$, prior $p_"VLM"$, budget $K <= 3$. \
  *Output:* committed hypothesis $h^*$ with diagnostics $bold(d)$.
  + Sort $cal(H)_i$ by $p_"VLM"$ in descending order; let $h_1, dots, h_K$ be the top $K$.
  + $h^* <- "none"$; $J^* <- (-infinity, -infinity, -infinity)$.
  + *for* $r = 1, dots, K$ *do*
    + Lower $cal(G)[h_r]$ through $cal(L)_(cal(B)^*)$ and roll out over the full interval $I_k$.
    + Compute $J(h_r) = (sum_i Psi_i, - sum_(i, e) tilde(e)_(i, e), log p_"VLM" (h_r))$.
    + *if* $J(h_r) succ_"lex" J^*$ *then* $h^* <- h_r$, $J^* <- J(h_r)$.
    + Send frames and $bold(d)$ to the compiler, which may only re-rank or toggle switches in $cal(H)_i$.
  + *return* $h^*$ and $bold(d) (h^*)$.
] <alg:refiner>

#proposition(4, title: [Best-so-far monotonicity and physics veto])[
  (i) The committed score $J^*_r$ after iteration $r$ is non-decreasing in $r$. (ii) If $sum_i Psi_i (h) > sum_i Psi_i (h')$, then $h'$ is never committed over $h$, whatever $p_"VLM"$ says. (iii) The refiner performs at most $K$ rollouts per entity--interval.
]
#proof[
  (i) $J^*$ is replaced only by a strictly lexicographically larger value. (ii) The lexicographic order compares $sum_i Psi_i$ first; the prior is the last component and can only break ties among hypotheses with equal admissibility and equal normalized error. (iii) The loop runs over $K$ hypotheses.
]

== Monotone coupled recheck <sec:recheck>

Entity-wise decisions use decoupled rollouts; the committed mixed-mode scene couples them. The recheck repairs coupling failures by demotion only.

#algorithm([Monotone coupled fixpoint recheck])[
  *Input:* committed modes $M^((0))$. *Output:* final modes $M$.
  + $r <- 0$.
  + *loop*
    + Assemble the mixed-mode IR for $M^((r))$; run one coupled rollout on $cal(B)^*$.
    + $cal(V)^((r)) <- {i : exists k, M_i^((r)) (k) = "L3" and (Psi_i (k) = 0 or "obs_ok"_i (k) = bot) "in the coupled rollout"}$.
    + *if* $cal(V)^((r)) = emptyset$ *then return* $M^((r))$.
    + $i^* <- argmax_(i in cal(V)^((r))) max_e tilde(e)_(i, e)$, ties broken by entity identifier.
    + Demote every violating $"L3"$ interval of $i^*$ to `INFEASIBLE` if $Psi = 0$, else to `INCONSISTENT`; revoke the associated $"L2"$ windows; insert $i^*$ as a prescribed collider (Definition 3).
    + $r <- r + 1$.
] <alg:recheck>

#proposition(3, title: [Monotone termination])[
  Let $P^((r)) = abs({(i, k) : M_i^((r)) (k) = "L3"})$. Whenever $cal(V)^((r)) != emptyset$, $P^((r+1)) < P^((r))$. Hence @alg:recheck terminates after at most $P^((0)) + 1 <= abs(cal(E)) n + 1$ coupled rollouts, never raises any mode, and at termination every remaining $"L3"$ pair satisfies $Psi = 1$ and $"obs_ok" = top$ in the coupled rollout.
]
#proof[
  Each iteration with $cal(V)^((r)) != emptyset$ demotes at least one $"L3"$ pair of $i^*$ to $"L0"$ and promotes nothing, so $P$ is a non-negative integer that strictly decreases; at most $P^((0))$ such iterations occur, plus one final rollout with $cal(V) = emptyset$. Demotion maps only $"L3" arrow.r "L0"$ (with the paired $"L2"$ windows revoked), so no mode rises. Termination occurs only when $cal(V)^((r)) = emptyset$, which is the stated property. Finally, $P^((0)) <= abs(cal(E)) n$ because there are $abs(cal(E)) n$ pairs.
]

#remark[
  The fixpoint is a deterministic greedy solution. It is not guaranteed to be a maximum feasible set of $"L3"$ activations; that is a combinatorial selection problem, and no optimality claim is made.
]

// ---------------------------------------------------------------------------
= State-Transfer Operators and Higher-Tier Interfaces <sec:transfer>
// ---------------------------------------------------------------------------

== On-ray handover $Phi_"bridge"$ <sec:bridge>

For entity $i$ at window $W_k$, let $hat(bold(r))_i$ be the unit back-projection direction of the 2D mask centroid at $t_k^(-)$ and define the calibrated ray $bold(p)_i (lambda) = bold(c) + lambda hat(bold(r))_i$. Orientation $R_i$ is fixed to its estimate at $t_k^(-)$. Let $Omega_i^0$ be the shape posed at $bold(c)$ with orientation $R_i$, $phi_i^0$ its signed distance, and $cal(O)_i$ the obstacle set (environment, already placed entities, prescribed colliders) excluding the carrier, that is the hand or tool holding $i$. The clearance function is
$ g_i (lambda) = min_(j in cal(O)_i) min ( min_(x in partial Omega_i^0) phi_j (x + lambda hat(bold(r))_i), min_(y in partial Omega_j) phi_i^0 (y - lambda hat(bold(r))_i) ) , $ <eq:clearance>
symmetric so that an obstacle entirely inside $Omega_i$ is detected. The feasible set is $Lambda_i = {lambda in [lambda_"min", lambda_"max"] : g_i (lambda) >= m_"clr"}$ with $m_"clr" > 0$: contact is never targeted.

#lemma(8, title: [Lipschitz clearance])[
  $g_i$ is 1-Lipschitz on $RR$. If $partial Omega$ is replaced by a surface sample of spacing $h$, the sampled function $tilde(g)_i$ is also 1-Lipschitz and satisfies $tilde(g)_i - h <= g_i <= tilde(g)_i$.
]
#proof[
  Signed distance functions are 1-Lipschitz. Translating every point by $lambda hat(bold(r))_i$ with $norm(hat(bold(r))_i) = 1$ changes each term by at most $abs(Delta lambda)$, and a minimum of 1-Lipschitz functions is 1-Lipschitz. A sample is a subset of the surface, so $g_i <= tilde(g)_i$; every surface point lies within $h$ of a sample, so $g_i >= tilde(g)_i - h$.
]

Replacing $m_"clr"$ by $m_"clr" + h$ when using $tilde(g)_i$ therefore keeps the guarantee on the true surface; we state the next result for $g_i$.

#algorithm([Continuous ray-feasibility solve and placement])[
  *Input:* entities at $W_k$ sorted by observation weight $w(o)$ in descending order; step floor $eta > 0$.
  + *for each* entity $i$ in this order *do*
    + $lambda <- lambda_"min"$; $R_i <- emptyset$.
    + *repeat*: $s <- g_i (lambda) - m_"clr"$; *if* $s >= 0$ *then* $R_i <- R_i union ([lambda - s, lambda + s] inter [lambda_"min", lambda_"max"])$; *if* $lambda = lambda_"max"$ *then break*; $lambda <- min(lambda + max(abs(s), eta), lambda_"max")$.
    + *if* $R_i = emptyset$ *then* abort the window transaction with `INFEASIBLE`.
    + Compute $lambda_i^dagger$ by @eq:dagger; set $lambda_i^* <- lambda_i^dagger$ if $lambda_i^dagger in R_i$, else the better of the nearest endpoints of $R_i$ on either side of $lambda_i^dagger$.
    + Place $i$ at $bold(p)_i (lambda_i^*)$ and add it to the obstacle sets of the remaining entities.
  + Verify pairwise $phi >= m_"clr"$ among all placed entities; enable collision exemption only for carrier pairs and only for at most `max_clearance_steps`.
  + At the end of the exemption require $phi >= m_"clr"$ for carrier pairs, re-enable all collisions, and require $Psi = 1$ (including $tilde(e)_"jump" <= 1$); otherwise roll back the whole window atomically.
] <alg:bridge>

#proposition(5, title: [Sound and $2 eta$-complete feasible set])[
  The marching loop of @alg:bridge evaluates $g_i$ at most $ceil((lambda_"max" - lambda_"min") slash eta) + 1$ times and returns a finite union of closed intervals $R_i$ with
  $ {lambda in [lambda_"min", lambda_"max"] : g_i (lambda) >= m_"clr" + 2 eta} subset.eq R_i subset.eq Lambda_i . $
]
#proof[
  _Termination._ Every unclipped step has length at least $eta$, and the final evaluation is at $lambda_"max"$.

  _Soundness._ If $s = g_i (lambda) - m_"clr" >= 0$ and $abs(t) <= s$, Lemma 8 gives $g_i (lambda + t) >= g_i (lambda) - abs(t) >= m_"clr"$, so each certified interval lies in $Lambda_i$.

  _Completeness._ Let $lambda'$ satisfy $g_i (lambda') >= m_"clr" + 2 eta$, let $lambda_j$ be the last evaluated point with $lambda_j <= lambda'$, and set $d = lambda' - lambda_j >= 0$ and $s_j = g_i (lambda_j) - m_"clr"$. Lemma 8 gives $s_j >= 2 eta - d$. If $s_j >= d$, then $lambda' in [lambda_j - s_j, lambda_j + s_j]$, which is certified. Otherwise $s_j < d$, and the actual step $lambda_(j+1) - lambda_j$ exceeds $d$ because $lambda_j$ is the last evaluated point not exceeding $lambda'$; the step is at most $max(abs(s_j), eta)$. If $s_j >= eta$, the step is at most $s_j < d$, a contradiction. If $s_j < 0$, then $d >= 2 eta + abs(s_j) > max(abs(s_j), eta)$, again a contradiction. Hence $0 <= s_j < eta$, the step is at most $eta$, and $0 < lambda_(j+1) - lambda' < eta$. Then $s_(j+1) >= 2 eta - (lambda_(j+1) - lambda') > eta > lambda_(j+1) - lambda'$, so $lambda' in [lambda_(j+1) - s_(j+1), lambda_(j+1)]$, which is certified.
]

*Objective.* Let $hat(lambda)_i$ be the depth from the metric depth estimator, $sigma_i = sigma_0 slash max(w(o_i), epsilon)$ its observability-weighted uncertainty, and $epsilon_i (lambda) = Delta E_i (lambda) slash (m_i g ell_i)$ the normalized energy residual relative to the reference state. In v1 the release velocities are estimated in metric space from fitting frames and held fixed during the ray solve, so $lambda$ enters $Delta E_i$ only through the height $z(lambda) = c_z + lambda hat(r)_(i,z)$ plus a fixed centroid offset, and $epsilon_i (lambda) = a_i lambda + b_i$ with $a_i = hat(r)_(i,z) slash ell_i$. The objective is
$ J_i (lambda) = (lambda - hat(lambda)_i)^2 / sigma_i^2 + w_E [ max(0, abs(a_i lambda + b_i) - tau_E) ]^2 . $ <eq:bridgeobj>

#proposition(6, title: [Closed-form precision-weighted optimum])[
  Let $S_E = {lambda : abs(a_i lambda + b_i) <= tau_E}$. (i) $J_i$ is strictly convex, coercive, and $C^1$, with a unique unconstrained minimizer $lambda_i^dagger$. (ii) If $a_i = 0$, then $lambda_i^dagger = hat(lambda)_i$. Otherwise, with $lambda_i^E$ the projection of $hat(lambda)_i$ onto the interval $S_E$,
  $ lambda_i^dagger = (sigma_i^(-2) hat(lambda)_i + w_E a_i^2 lambda_i^E) / (sigma_i^(-2) + w_E a_i^2) . $ <eq:dagger>
  (iii) The minimizer of $J_i$ over $R_i$ is $lambda_i^dagger$ if $lambda_i^dagger in R_i$; otherwise it is the better of the largest point of $R_i$ below $lambda_i^dagger$ and the smallest point above it, whichever exist.
]
#proof[
  (i) The first term is strictly convex and coercive. The map $lambda |-> max(0, abs(a_i lambda + b_i) - tau_E)$ is convex and non-negative, and squaring a non-negative convex function preserves convexity; the squared hinge is $C^1$. (ii) If $a_i = 0$ the penalty is constant and the minimizer is $hat(lambda)_i$. Let $a_i != 0$. If $hat(lambda)_i in S_E$, then $J_i (hat(lambda)_i) = 0$ is minimal, and @eq:dagger returns $hat(lambda)_i$ because $lambda_i^E = hat(lambda)_i$. If $a_i hat(lambda)_i + b_i > tau_E$, then $lambda_i^E = (tau_E - b_i) slash a_i$, and on the segment between $lambda_i^E$ and $hat(lambda)_i$ the affine residual satisfies $a_i lambda + b_i >= tau_E$, so there $J_i (lambda) = (lambda - hat(lambda)_i)^2 slash sigma_i^2 + w_E a_i^2 (lambda - lambda_i^E)^2$. Its stationary point is the precision-weighted average @eq:dagger, which lies on that segment. A stationary point of a differentiable convex function is its global minimizer. The case $a_i hat(lambda)_i + b_i < -tau_E$ is symmetric with $lambda_i^E = (-tau_E - b_i) slash a_i$. (iii) A convex function of one variable is non-increasing on $(-infinity, lambda_i^dagger]$ and non-decreasing on $[lambda_i^dagger, infinity)$, so over a closed set the minimum is attained at $lambda_i^dagger$ or at the nearest feasible point on either side.
]

The optimum fuses the depth estimate with the energy-consistent depth in proportion to their precisions. If the release velocity is instead scaled with depth, $epsilon_i$ becomes quadratic in $lambda$, and the one-dimensional minimization over each interval of $R_i$ reduces to the real roots of a cubic; the guarantees of Proposition 5 are unaffected.

#lemma(9, title: [Sequential placement])[
  If entities $i_1, dots, i_m$ are placed in order and each $lambda_(i_r)^* in R_(i_r)$ is computed with $i_1, dots, i_(r-1)$ among its obstacles, then every non-carrier pair satisfies $phi >= m_"clr"$ at $t_k^(+)$.
]
#proof[
  By induction on $r$: Proposition 5 gives $g_(i_r) (lambda_(i_r)^*) >= m_"clr"$ against all earlier entities and the environment, and later placements treat $i_r$ as an obstacle. Carrier pairs are excluded from $cal(O)_i$ and are checked at the end of the exemption.
]

#corollary(3, title: [Guarantees of a committed handover])[
  If a window transaction commits, then (a) every placed entity lies exactly on its calibrated ray, $norm(bold(p)_i - bold(c) - lambda_i^* hat(bold(r))_i) = 0$; (b) every pair has clearance at least $m_"clr"$ once the exemption ends, and the exemption was confined to carrier pairs within `max_clearance_steps`; (c) $e_("jump",i) <= tau_"jump"$ for every entity, a mass-free bound on the normalized energy jump by Lemma 6.
]
#proof[
  (a) holds by construction of the placement. (b) follows from Lemma 9 and the end-of-exemption check. (c) is the $Psi$ condition required for commit.
]

The collision exemption is an internal, timed device of $Phi_"bridge"$; no IR field and no compiler output can request it. Together with $m_"clr" > 0$ and the restriction to the ray, this rules out forced contact, off-ray shifts, artificial penetration, and trajectory locking.

== Planar fission surgery <sec:fission>

Inverse estimation and forward surgery are kept separate. In v1, the separating plane $hat(Sigma) = {x : hat(n)^top x = hat(d)}$ is fitted as the maximum-margin separator of the back-projected point sets of the two children after $tau_"ev"$. Forward surgery takes the watertight parent mesh $Omega_0$ in the parent frame and sets $Omega^(+) = Omega_0 inter H^(+)$ and $Omega^(-) = Omega_0 inter H^(-)$ with closed half-spaces $H^(plus.minus) = {x : plus.minus (hat(n)^top x - hat(d)) >= 0}$, capped on $hat(Sigma)$. Let $cal(N) = {x : abs(hat(n)^top x - hat(d)) <= epsilon}$.

#definition(7, title: [Rigid velocity inheritance])[
  Let the parent have mass $m_0$, centre of mass $c_0$, linear and angular velocity $v_0$, $omega_0$, and inertia $I_0^((c_0))$. Child $j in {+, -}$ has mass $m_j$, centre of mass $c_j$, offset $r_j = c_j - c_0$, and initial velocities $v_j = v_0 + omega_0 times r_j$, $omega_j = omega_0$.
]

#proposition(1, title: [Far-field invariance and exact conservation])[
  Assume uniform density $rho$. Then
  + $(Omega^(+) without cal(N)) union.sq (Omega^(-) without cal(N)) = Omega_0 without cal(N)$;
  + $m_(+) + m_(-) = m_0$ and $m_(+) c_(+) + m_(-) c_(-) = m_0 c_0$;
  + under Definition 7, linear momentum, angular momentum about $c_0$, and kinetic energy are conserved at $tau_"ev"$.
]
#proof[
  _(1)_ $H^(+) union H^(-) = RR^3$ and $H^(+) inter H^(-) = hat(Sigma) subset cal(N)$, so removing $cal(N)$ makes the two pieces disjoint with union $Omega_0 without cal(N)$. The caps lie in $hat(Sigma) subset cal(N)$.

  _(2)_ The pieces overlap only on $hat(Sigma) inter Omega_0$, a set of Lebesgue measure zero, so integrals are additive: $m_(+) + m_(-) = integral_(Omega_0) rho dif x = m_0$ and $sum_j m_j c_j = sum_j integral_(Omega^(j)) rho x dif x = integral_(Omega_0) rho x dif x = m_0 c_0$. Consequently $sum_j m_j r_j = sum_j m_j c_j - m_0 c_0 = 0$.

  _(3a) Linear momentum._ $sum_j m_j v_j = m_0 v_0 + omega_0 times sum_j m_j r_j = m_0 v_0$.

  _Parallel-axis theorem._ For a body $Omega$ with mass $m$ and centre of mass $c$, write $I^((o)) = integral_(Omega) rho (norm(x - o)^2 bold(E)_3 - (x - o)(x - o)^top) dif x$, where $bold(E)_3$ is the identity. Put $y = x - c_j$ and $x - c_0 = y + r_j$. Expanding $norm(y + r_j)^2 = norm(y)^2 + 2 y^top r_j + norm(r_j)^2$ and $(y + r_j)(y + r_j)^top = y y^top + y r_j^top + r_j y^top + r_j r_j^top$, and using $integral_(Omega^(j)) rho y dif x = 0$ (definition of $c_j$), every cross term vanishes and
  $ I_j^((c_0)) = I_j^((c_j)) + m_j (norm(r_j)^2 bold(E)_3 - r_j r_j^top) . $ <eq:pat>

  _(3b) Angular momentum._ The angular momentum of child $j$ about $c_0$ is its orbital part plus its spin about its own centre of mass, $L_j = m_j r_j times v_j + I_j^((c_j)) omega_0$. With $r_j times (omega_0 times r_j) = (norm(r_j)^2 bold(E)_3 - r_j r_j^top) omega_0$,
  $ sum_j L_j = (sum_j m_j r_j) times v_0 + sum_j [I_j^((c_j)) + m_j (norm(r_j)^2 bold(E)_3 - r_j r_j^top)] omega_0 = sum_j I_j^((c_0)) omega_0 = I_0^((c_0)) omega_0 , $
  using $sum_j m_j r_j = 0$, @eq:pat, and additivity of the inertia integral over the partition.

  _(3c) Kinetic energy._ $T_j = 1/2 m_j norm(v_0 + omega_0 times r_j)^2 + 1/2 omega_0^top I_j^((c_j)) omega_0$. Summing, the cross term $v_0 dot.op (omega_0 times sum_j m_j r_j)$ vanishes and $norm(omega_0 times r_j)^2 = omega_0^top (norm(r_j)^2 bold(E)_3 - r_j r_j^top) omega_0$, so $sum_j T_j = 1/2 m_0 norm(v_0)^2 + 1/2 omega_0^top sum_j I_j^((c_0)) omega_0 = T_0$.

  Finally, the tool force is bounded, so its impulse over the zero-duration event vanishes: no external impulse acts at $tau_"ev"$.
]

The children do not exist before $tau_"ev"$ (WF3), and their matter belongs to the parent, so inheriting the parent trajectory up to $tau_"ev"$ is physical fact, not trajectory locking. After $tau_"ev"$, a child without its own observations has $E = emptyset$ and is `UNVERIFIABLE`. A volume consistency check $abs(V_(+) + V_(-) - V_"children"^"lift") slash V_0 <= tau_V$ is diagnostic only.

== Higher-tier escalation stratum: continuum handover and interface surgery <sec:highertier>

Loaded elastic release, such as a pressed plush toy or spring rebounding after the hand withdraws, and non-planar cutting, such as peeling a pear, are not out of domain. They form a higher-tier escalation stratum whose interfaces are defined completely from the outset. A backend declares the corresponding token only after passing the conformance tests of Definition 10. Until then, row 1a of @tab:decision emits `ESCALATE` with a complete payload, and Corollary 1 guarantees that registering a conforming backend lifts the escalation without changing the IR.

=== `ContinuumHandoverState` <sec:continuum>

We state the interface in the semi-discrete form shared by every finite-element or vertex-based backend. Let $X in RR^(3N)$ be the rest configuration, $u$ the nodal displacement, $bold(M) = rho tilde(bold(M))$ the mass matrix with geometry-only factor $tilde(bold(M))$, $f_"int" (u)$ the internal elastic force with stored energy $U(u)$, and $f_c (t)$ the contact forces.

#definition(8, title: [`ContinuumHandoverState`])[
  A continuum handover state at window $W_k$ is a tuple $(X, u, dot(u), sigma_0, Gamma_c, t_c, theta)$ consisting of the rest configuration $X$; nodal displacement $u$ and velocity $dot(u)$ at $t_k^(-)$; pre-stress $sigma_0$; active contact patch $Gamma_c$ with traction $t_c$; and specific constitutive parameters $theta = (E slash rho, nu)$ or their hyperelastic analogues. It must satisfy:
  - (C1) _kinematic compatibility_: the deformed visible surface $X + u$ matches the observed surface within $tau_"shape"$;
  - (C2) _quasi-static equilibrium at_ $t_k^(-)$: $nabla dot.op sigma_0 + rho bold(g) = 0$ in $Omega$, $sigma_0 n = t_c$ on $Gamma_c$, and $sigma_0 n = 0$ on the free boundary;
  - (C3) _constitutive consistency_: $sigma_0 = hat(sigma)(F(u); theta) + sigma_"res"$, where $sigma_"res"$ is residual stress not derivable from $u$;
  - (C4) _velocity consistency_: $dot(u)$ restricted to tracked surface points matches observed surface velocities.
  The rigid case is $u = R X + p - X$ with $sigma_0 = 0$; the unloaded continuum case additionally requires no driving contact in $[t_k - Delta, t_k]$ and silhouette IoU at least $tau_"shape"$, and has $sigma_0 = 0$. If the unloaded precondition fails, `continuum_loaded_handover` enters $cal(U)(e)$; if $sigma_"res" != 0$ is required, `residual_prestress` enters as well.
]

*Population from monocular video.* The rest configuration $X$ is lifted from frames before the loading contact; surface correspondences between rest and loaded states come from point tracks; interior displacements come from an elastostatic extension that minimizes stored energy subject to Dirichlet data on the observed surface and the contact patch. Propositions 8 and 9 show that this procedure identifies everything the dynamics depends on except $(E slash rho, nu)$, which are calibrated on rebound frames by the same blocked cross-validation as @sec:gain.

#proposition(7, title: [Release continuity])[
  Let $bold(M) dot.double(u) = f_"int" (u) + bold(M) bold(g) + f_c (t)$ with $f_"int"$ continuous and $f_c$ bounded, and let the contact be released at $t_k$. Then $u$ and $dot(u)$ are continuous at $t_k$, only $dot.double(u)$ jumps (by $-bold(M)^(-1) f_c (t_k^(-))$), and the mechanical energy $cal(E) = 1/2 dot(u)^top bold(M) dot(u) + U(u) - bold(g)^top bold(M) u$ is continuous at $t_k$. The rebound energy budget is therefore fixed by the handover state alone.
]
#proof[
  Integrating the equation of motion over $[t_k - epsilon, t_k + epsilon]$ gives $bold(M) (dot(u)(t_k + epsilon) - dot(u)(t_k - epsilon)) = integral (f_"int" + bold(M) bold(g) + f_c) dif t = O(epsilon)$, because every term is bounded on a neighbourhood of $t_k$ (the trajectory is bounded and $f_"int"$ is continuous). Letting $epsilon -> 0$ yields continuity of $dot(u)$, and continuity of $u$ follows by integration. The acceleration jump is read off the equation of motion. $cal(E)$ is a continuous function of $(u, dot(u))$, hence continuous at $t_k$.
]

Consequently, the energy-jump check @eq:ejump extends to continua by adding the normalized stored energy $U(u) slash (m g ell)$ to both the pre- and post-handover energies.

#proposition(8, title: [Specific-stiffness invariance])[
  Let $f_"int" = E tilde(f)_"int" (u; nu)$ and assume contact forces against prescribed colliders are computed by a mass-scaled model (complementarity impulses, or penalty forces normalized by mass) with Coulomb friction. Then trajectories are invariant under $(E, rho) |-> (s E, s rho)$ for all $s > 0$, and depend on the material only through $E slash rho$, $nu$, friction, and restitution. The same holds for several bodies whose densities and stiffnesses are scaled by a common $s$.
]
#proof[
  Dividing the equation of motion by $rho$ gives $tilde(bold(M)) dot.double(u) = (E slash rho) tilde(f)_"int" (u; nu) + tilde(bold(M)) bold(g) + f_c slash rho$. For a mass-scaled contact model, the contact forces solve a problem whose data scale linearly with $bold(M)$, so $f_c slash rho$ is invariant; Coulomb cones are homogeneous of degree one in the normal force and are therefore preserved. The rescaled equation contains only the invariant quantities. For several bodies, the common factor $s$ cancels in every pairwise contact problem.
]

#proposition(9, title: [Young's-modulus independence of the displacement extension])[
  For homogeneous isotropic linear elasticity with Poisson ratio $nu in (-1, 1 slash 2)$ and Dirichlet data on a boundary portion of positive measure, the displacement minimizing the stored energy is independent of $E > 0$, and the resulting pre-stress scales linearly with $E$. The stored energy per unit mass is $(E slash rho) Q_nu (u) slash "Vol"$.
]
#proof[
  With Lamé parameters $mu = E slash (2(1 + nu))$ and $lambda_L = E nu slash ((1 + nu)(1 - 2 nu))$, the stored energy is $U(u) = integral_Omega (mu epsilon : epsilon + lambda_L / 2 (tr epsilon)^2) dif X = E Q_nu (u)$ with $Q_nu (u) = integral_Omega ( (epsilon : epsilon) / (2(1 + nu)) + (nu (tr epsilon)^2) / (2(1 + nu)(1 - 2 nu)) ) dif X$. The factor $E > 0$ does not change the minimizer over the affine space defined by the Dirichlet data. The minimizer is unique by Korn's inequality, since $Q_nu$ is coercive for $nu$ in the stated range. The stress $hat(sigma) = 2 mu epsilon + lambda_L (tr epsilon) bold(E)_3$ is linear in $E$, and dividing $U$ by $m = rho "Vol"$ gives the stated expression. For hyperelastic models with energy density $mu tilde(psi)(F; nu)$ the same scaling argument applies.
]

Together, Propositions 8 and 9 make the interface well posed under monocular identifiability: geometry determines $u$ up to the choice of $nu$, and the dynamics depend on stiffness and density only through $E slash rho$. This matches the mass-free normalization of @eq:ejump.

=== `InterfaceSurgeryProtocol` <sec:surgery>

#definition(9, title: [`InterfaceSurgeryProtocol`])[
  An interface surgery request is a tuple $(e_0, tau_"ev", psi, c_"coh", "inherit", "tool")$ consisting of the parent entity $e_0$ and event time; a separating surface $Sigma = {psi = 0}$ given as the zero level set of a signed distance $psi$ (planar or not), with pieces $Omega^(plus.minus) = Omega_0 inter {plus.minus psi >= 0}$ and neighbourhood $cal(N) = {abs(psi) <= epsilon}$; a cohesive law $c_"coh"$, either instantaneous separation or a cohesive zone with traction--separation potential $G(delta)$ and fracture energy $G_c$; the inheritance rule, which restricts the parent's displacement, velocity, and pre-stress fields to each piece; and the tool boundary condition on $[tau_"on", tau_"ev"]$, under which the parent is `tool_mediated` and therefore driven. Peeling instantiates $Omega^(-)$ as a thin layer $\{x in Omega_0 : "dist"(x, partial Omega_0) <= h(x)\}$ bounded laterally by the tracked peel boundary curve.
]

#theorem(1, title: [Conservation under arbitrary measurable partitions, and energy budget])[
  Let the parent carry density $rho$, velocity field $v(x)$, and stress field $sigma_0 (x)$, and let $psi$ be measurable. Under the inheritance rule:
  + $(Omega^(+) without cal(N)) union.sq (Omega^(-) without cal(N)) = Omega_0 without cal(N)$;
  + mass, linear momentum, angular momentum about any point, kinetic energy, and stored elastic energy are equal before and after $tau_"ev"$;
  + for $t > tau_"ev"$, $dif / (dif t) (cal(E)_"mech" + D_"coh" + D_"visc") = P_"ext"$, where $D_"coh" (t) = integral_Sigma G(delta(x, t)) dif A$ satisfies $D_"coh" <= G_c abs(Sigma)$ for a cohesive zone and $D_"coh" equiv 0$ for instantaneous separation;
  + for a rigid parent with a planar $psi$, the inherited fields reduce to Definition 7, and items 1--2 reduce to Proposition 1.
]
#proof[
  _(1)_ As in Proposition 1, with $Sigma subset cal(N)$ and $\{psi >= 0\} union \{psi <= 0\} = RR^3$.

  _(2)_ The pieces overlap only on $Sigma inter Omega_0$; assume this set has measure zero, as for any level set of a non-degenerate signed distance. Mass, momentum $integral rho v$, angular momentum $integral rho (x - o) times v$, kinetic energy $integral 1/2 rho norm(v)^2$, and stored energy $integral W(epsilon)$ are integrals of fields that are restricted pointwise without change, so they are additive over the partition.

  _(3)_ Multiply the momentum balance by $v$ and integrate over $Omega^(+) union Omega^(-)$. The bulk terms give $dif (K + U) slash dif t$ plus viscous dissipation and external power. The new interface contributes $-integral_Sigma t dot.op [[dot(u)]] dif A$, where $[[dot(u)]]$ is the jump of velocity across $Sigma$, which by definition of the cohesive potential ($t = partial G slash partial delta$) equals $-dif D_"coh" slash dif t$. The bound $D_"coh" <= G_c abs(Sigma)$ holds because $G(delta) <= G_c$. For instantaneous separation the interface is traction-free and contributes nothing.

  _(4)_ The restriction of a rigid velocity field to a child is rigid, with velocity $v_0 + omega_0 times (c_j - c_0)$ at $c_j$ and angular velocity $omega_0$, which is Definition 7.
]

At $tau_"ev"^(+)$ the new boundary is traction-free while the inherited stress is generally not, so the state leaves equilibrium. Item 3 makes the resulting release of stored energy an auditable budget rather than an unconstrained solver artifact.

#definition(10, title: [Capability conformance])[
  A backend may declare a token in $cal(T)_"esc"$ only after passing, within declared tolerances: (T1) exact state round-trip (import, then export, of the interface payload); (T2) release continuity, $abs(cal(E)(t_k^(+)) - cal(E)(t_k^(-))) <= epsilon_E cal(E)_"ref"$ (Proposition 7); (T3) momentum drift in free flight; and, for surgery tokens, (T4) the integrals of Theorem 1 item 2 to relative precision $10^(-9)$ at $tau_"ev"$, together with the energy budget of item 3 afterwards.
]

Newton's VBD solver keeps vertex positions and velocities separately from a rest configuration, so the hyperelastic part of the state, with $sigma_0 = hat(sigma)(F(u))$, is representable in principle. We designate it as the first target for `continuum_loaded_handover` and declare the token only upon conformance. General residual stress ($sigma_"res" != 0$) and non-planar surgery are targets for continuum FEM or MPM tiers. Inverse estimation of a non-planar $Sigma$ from monocular video remains open; the protocol fixes what any such estimator must deliver.

// ---------------------------------------------------------------------------
= Anti-Gaming Evaluation Protocol and Multi-Backend Verification <sec:eval>
// ---------------------------------------------------------------------------

== Scores <sec:scores>

*Geometry.* $S_"geo"$ is the mean of the components available for a dataset: held-out-view mask IoU $"IoU"_"eval"$; normalized mask SSIM $tilde("SSIM") = (1 + "SSIM"_"mask") slash 2 in [0, 1]$; and 3D F-score $F_"3D"$ at a threshold of 5% of the ground-truth frame-0 bounding-box diagonal (10% reported as secondary), after a Sim(3) alignment fitted on frame 0 only. With predicted points $hat(cal(P))$ and ground truth $cal(P)^"gt"$,
$ P = 1 / abs(hat(cal(P))) sum_(x in hat(cal(P))) bb(1) [d(x, cal(P)^"gt") <= theta], quad R = 1 / abs(cal(P)^"gt") sum_(y in cal(P)^"gt") bb(1) [d(y, hat(cal(P))) <= theta], quad F_"3D" = (2 P R) / (P + R) . $ <eq:f3d>

*Physics.* $S_"phys" = bb(1) ["finite"] exp(-(tilde(e)_"pen" + tilde(e)_"float" + tilde(e)_"jump"))$, computed by the same $Psi$ checker (Lemma 7) on every method's exported meshes, with the shared hand mask.

*Counterfactual.* $S_"cf"$ is computed only for entities with $A_i = 1$ and is N/A otherwise. On real data we use three analytic probes with PASS / FAIL / NA / INVALID outcomes in the style of GaussianBench [10]: (a) after support removal, $norm(a - bold(g)) <= epsilon_a$; (b) under zero perturbation, the entity stays at rest for $T_"probe"$; (c) after an impulse $J$, the model's own momentum change satisfies $norm(m Delta v - J) <= epsilon_J norm(J)$ without penetration. Probe (c) tests internal consistency, not absolute mass. The real-data score is $\#"PASS" slash (\#"PASS" + \#"FAIL" + \#"INVALID")$. On synthetic data, $S_"cf" = exp(-"err" slash tau_"cf")$ for the normalized trajectory error under ground-truth interventions (support removal, impulse, doubled mass, changed friction).

*Composites.*
$ S_"recon" = 100 sqrt(S_"geo" S_"phys"), quad S_"twin" = 100 (S_"geo" S_"phys" S_"cf")^(1 slash 3) . $ <eq:composite>
$S_"recon"$ is reported for every method and entity, with `L0` and `L1` entities scored on their replayed trajectories. $S_"twin"$ is reported only for executable methods, with "--" for non-executable baselines, together with coverage $C$ and AURC. We do not use a coverage-times-quality product, because it conflates the two.

*Risk--coverage.* Let $u = (i, k)$ range over the $N$ entity--interval units of a dataset. A selective method commits a twin on a unit when $A_i = 1$, with confidence $kappa_u = hat(Delta)_u - z_alpha hat("SE")_u$ (ties broken by the $Psi$ margin $1 - max tilde(e)$). Sorting the units by decreasing $kappa_u$, the risk at coverage $n slash N$ is $r(n slash N) = 1/n sum_(m <= n) (1 - S_"cf" (u_((m))))$, and
$ "AURC" = 1 / N sum_(n = 1)^N r(n slash N) . $ <eq:aurc>
A method without a confidence score contributes the single operating point $(C, r(C))$, and comparisons are made at matched coverage [14].

#remark(title: [Anti-gaming properties])[
  (P1) Multiplicative composites vanish when any axis vanishes, so visual quality cannot mask physical violations. (P2) The N/A semantics prevents non-executable baselines from scoring $S_"twin" = 0$, so hypotheses about twin quality cannot hold by construction. (P3) Abstention cannot raise $S_"twin"$ without lowering $C$, and AURC exposes the trade-off. (P4) All methods are checked by one solver-independent $Psi$ with one hand detector. (P5) Thresholds are calibrated only on the synthetic calibration subset. (P6) Forecasting beyond the observed video is not scored, because it would conflate physical fidelity with prediction of unobserved human intent; the masked frames of @sec:gain are internal to the gate.
]

== Datasets and strata <sec:datasets>

#figure(
  {
    set text(size: 8.5pt)
    table(
      columns: (1.2fr, 1.3fr, 1.5fr, 1.6fr),
      align: left + horizon,
      toprule,
      [*Dataset*], [*Input / reference*], [*$S_"geo"$ components*], [*Role*],
      midrule,
      [MVOIK-4D `with_gt`, all 30 cases], [monocular RGBA; held-out views `eval_0..3`; GT point clouds], [$"IoU"_"eval"$, $tilde("SSIM")$, $F_"3D"$], [primary benchmark: full-30 aggregate plus pre-declared hard-case stratum; oracle alpha vs. predicted masks ablation],
      [DexYCB [20]], [RGB; held-out camera rendered from GT pose and YCB meshes], [$"IoU"_"eval"$, $tilde("SSIM")$, $F_"3D"$], [external generalization, driven-dominant],
      [HOI4D [21]], [egocentric RGB], [view metrics N/A; $F_"3D"$ from pose and mesh], [external generalization; per-frame camera pose availability is a stated risk],
      [PhysTwin [5]], [RGB-D, three views], [two held-out views; $F_"3D"$ partial], [deformables: correctness of `ESCALATE` vs. activation of loaded handover],
      [Cross-simulator synthetic suite], [scenes rendered with GT from a different engine than the method's], [all], [$S_"cf"$ ground truth; disjoint calibration subset for thresholds],
      bottomrule,
    )
  },
  caption: [Evaluation datasets. All MVOIK-4D results are computed over the full set of 30 cases with ground truth.],
) <tab:datasets>

*Hard-case stratum.* Before any run, a stratum $cal(H) subset$ of the 30 MVOIK-4D cases is fixed from annotations, not from method outputs, as the union of: (a) free flight after grasp release with depth-ambiguous placement; (b) intervals labelled `enclosed_unobserved`; (c) fission events; (d) hollow containment; and (e) loaded-continuum rebound. Every table reports the full-30 aggregate and the $cal(H)$ aggregate side by side, and a per-case table lists every case. Cases inspected during system development are marked in the per-case table. During development, gains concentrated on cases in which depth error made replay float while physics settled the object onto its support, which is invisible in input-view projection; this observation motivates stratum (a) and the admissibility branch of @eq:gate and is not a reported result.

*Cross-simulator ground truth.* Synthetic ground truth is never produced by the backend that executes the method. When the method runs on MuJoCo, ground truth comes from Newton (MuJoCo Warp for rigid scenes, VBD for deformables), and vice versa; both directions are reported. This removes same-simulator bias, which would otherwise favour the method's own contact model.

*Statistics.* We report paired bootstrap 95% confidence intervals over cases (10,000 resamples) and paired Wilcoxon signed-rank tests across the 30 cases with Holm correction for multiple comparisons. Denominators are fixed in advance: a failed run counts as a failure attributed to the environment or the method and is never silently dropped.

== Baselines, ablations, and backend verification <sec:baselines>

#figure(
  {
    set text(size: 8.5pt)
    table(
      columns: (1.6fr, 1fr, 2.4fr),
      align: left + horizon,
      toprule,
      [*Method*], [*Scores*], [*Notes*],
      midrule,
      [OVOW [9]], [$S_"recon"$], [kinematic; $S_"twin"$ "--"],
      [OVOW + unconditional rigid], [$S_"recon"$, $S_"twin"$], [simulate every entity rigidly],
      [Harness4D [1]], [as available], [cited if protocol-compatible, otherwise reproduced when code is available],
      [Support2Sim [8] init + unconditional rigid], [$S_"recon"$, $S_"twin"$], [component baseline],
      [`always_rigid`], [$S_"recon"$, $S_"twin"$], [our pipeline without selection],
      [`always_L1`], [$S_"recon"$], [our pipeline, replay everywhere],
      [Ours (MuJoCo / Newton)], [all], [identical IR lowered to both backends],
      bottomrule,
    )
  },
  caption: [Comparison set. No numbers are reported in this manuscript.],
) <tab:baselines>

#figure(
  {
    set text(size: 8.5pt)
    table(
      columns: (1.8fr, 2fr),
      align: left + horizon,
      toprule,
      [*Removed or varied component*], [*Expected degradation*],
      midrule,
      [$Phi_"bridge"$ (inject observed state directly)], [$e_"jump"$, $S_"phys"$],
      [hollow hypothesis competition], [container $e_"pen"$, $S_"geo"$],
      [gain gate / $"N3"$ / admissibility branch (each alone)], [AURC, over-activation rate],
      [monotone coupled recheck], [coupled instability rate],
      [PhaseSpec prior (release frames only)], [boundary error in frames],
      [ownership IR vs. flat entity table vs. single-label regimes], [composite-scene $S_"recon"$],
      [refiner budget $K in {0, 1, 2, 3}$; compiler size; no compiler], [falsification curve; compiler increment],
      [oracle alpha vs. predicted masks], [dependence on RGBA input],
      bottomrule,
    )
  },
  caption: [Mechanism and representation ablations, run on frozen IR caches where the compiler is not varied.],
) <tab:ablations>

*Pre-registered falsification.* If, over the 30 MVOIK-4D cases, our method does not exceed `always_L1` on $S_"recon"$ and does not achieve lower risk than `always_rigid` at matched coverage, then the empirical part of C1 is falsified and the contribution reduces to C2 and C3.

*Multi-backend verification.* Because lowering is engine-agnostic (@sec:lowering), the identical IR is executed on MuJoCo and Newton, and the trajectory discrepancy between the two is reported per entity as a solver-sensitivity diagnostic. It is not used as a gate, which keeps the gate solver-independent. Newton's GPU batching makes the gate affordable: one entity--interval requires at most $B times 9 times K$ fold-wise rollouts (for example $5 times 9 times 3 = 135$), which run as a single batch.

// ---------------------------------------------------------------------------
= Logical Closure Invariants and Honest Scope <sec:scope>
// ---------------------------------------------------------------------------

#figure(
  {
    set text(size: 8.3pt)
    set par(justify: false)
    table(
      columns: (1.25fr, 1.9fr, 1fr, 1.6fr),
      align: left + horizon,
      toprule,
      [*Invariant*], [*Mechanism*], [*Argument*], [*Automated check*],
      midrule,
      [No physics-bypassing contact fitting], [on-ray motion only; $m_"clr" > 0$; internal timed exemption; coupling only via co-motion test @eq:comotion], [Prop. 5, Cor. 3], [property test $norm(bold(p) - bold(c) - lambda hat(bold(r))) = 0$; schema test: no exemption in compiler contract],
      [Lowering isolation], [$cal(K)$, $cal(U)$ checks; solver logic below $cal(L)_cal(B)$; $Psi$ reads exported meshes], [Lemmas 3, 7], [import-boundary constraints between packages],
      [Load-bearing abstention], [$"supp"$ as greatest fixpoint over $"LB"$], [Lemmas 1, 2], [fixture: touched object stays active, filled container abstains],
      [Clean escalation], [capability monotonicity; typed `ESCALATE` payloads], [Lemma 4, Cor. 1], [registering a mock conforming backend lifts escalations, never removes support],
      [Non-circularity], [fold-disjoint fitting and scoring; separate evaluation data; disjoint calibration subset], [Lemma 5], [provenance audit: empty frame-ID intersections],
      [Decision well-defined], [first match with catch-all; tri-state ordering], [Prop. 2], [exhaustive enumeration of Boolean combinations],
      [Termination], [potential $P$], [Prop. 3], [chained-instability fixture: rollouts $<= P^((0)) + 1$],
      [Fission conservation], [planar surgery with rigid inheritance], [Prop. 1, Thm. 1], [$abs(Delta m)$, $norm(Delta bold(p))$, $norm(Delta bold(L))$, $abs(Delta T) < 10^(-9)$],
      [Tri-state evidence], [$E = emptyset => "UNVERIFIABLE"$], [Def. 4, row 5], [`enclosed_unobserved` cannot reach `L3` directly],
      [Dimensional consistency], [dimensionless $macron(ell)$, $tilde(e)$; mass-free $e_"jump"$], [Lemma 6], [unit-scaling tests],
      [Continuum handover], [state continuity; specific stiffness], [Props. 7--9], [conformance tests T1--T3],
      [No prompt leakage], [case-independent templates; forbidden-term list], [Def. 6], [forbidden-term scan; held-out-category ablation],
      bottomrule,
    )
  },
  caption: [Logical closure: each invariant, its mechanism, the result that establishes it, and the automated check that guards it.],
) <tab:invariants>

#figure(
  {
    set text(size: 8.3pt)
    set par(justify: false)
    table(
      columns: (1fr, 1.5fr, 1.6fr, 1.4fr),
      align: left + horizon,
      toprule,
      [*Category*], [*Solved in v1*], [*Typed abstention or escalation*], [*Higher-tier target*],
      midrule,
      [Rigid], [free motion and contact; handover `L2` $arrow.r$ `L3`], [empty evidence $arrow.r$ `L0/UNVERIFIABLE`], [--],
      [Articulated], [revolute / prismatic from co-motion and compiler priors], [low joint confidence $arrow.r$ `L1` replay], [joint parameter inversion],
      [Hollow container], [bounded convex walls; solid / hollow competition], [opening probe failure $arrow.r$ fallback walls with diagnostic], [--],
      [Planar fission], [exact surgery on $hat(Sigma)$ (Prop. 1)], [--], [inverse estimation of $Sigma$ from video],
      [Non-planar cut / peel], [--], [`ESCALATE[nonplanar_cut]` with `InterfaceSurgeryProtocol` payload], [surgery-capable tier conforming to Thm. 1],
      [Elastic, unloaded start], [`L3` on deformable backend (Newton VBD)], [`ESCALATE[elastic_solid]` if no deformable backend is active], [--],
      [Elastic, loaded release], [--], [`ESCALATE[continuum_loaded_handover]` with `ContinuumHandoverState` payload], [Newton VBD upon conformance; residual pre-stress in a continuum FEM tier],
      [Driven continuum], [rigid-proxy pose replay; $S_"geo"$ penalizes shape honestly], [--], [per-frame deformation reconstruction],
      [Fluid / granular / combustion / plastic], [--], [`L0/OOD` on mechanical backends], [MPM tier],
      bottomrule,
    )
  },
  caption: [Honest scope. Escalated entities are represented completely and lifted automatically when a conforming backend is registered.],
) <tab:scope>

*Limitations.* (i) The recheck fixpoint is greedy and not maximal (@sec:recheck). (ii) Thirty benchmark cases give limited statistical power; we therefore report confidence intervals and paired tests rather than point estimates alone. (iii) All thresholds ($delta$, $z_alpha$, $tau_(dot.op)$, $epsilon_(dot.op)$) are meaningful only after calibration on the synthetic calibration subset; no numerical values are asserted here. (iv) The positioning in @tab:compare rests on abstract-level reading; in particular, whether Harness4D [1] runs autonomous forward dynamics must be verified from its full text, and C1 narrows as stated in @sec:related if it does. (v) Inverse estimation of non-planar separating surfaces and of residual pre-stress from monocular video remains open; the interfaces of @sec:highertier specify what such estimators must deliver but do not solve them. (vi) The fixed release-velocity assumption of Proposition 6 can be relaxed at the cost of a cubic root solve per interval. (vii) Licences: MVOIK-4D (CC-BY-NC-4.0), PartField [25] (NVIDIA non-commercial), CoTracker3 (CC-BY-NC), and SAM 3 [24] (SAM License) permit academic use and are declared accordingly.

*Summary of the logical closure.* Activation is decided per entity and interval by a total, single-valued function (Proposition 2) whose $"L3"$ outputs are defended by admissibility, non-empty evidence, consistency, and held-out gain (Corollary 2). The evidence is non-circular (Lemma 5) and solver-independent (Lemma 7). The coupled scene is repaired monotonically and the repair terminates (Proposition 3). State transfers stay on the calibrated ray with certified clearance and bounded energy jump (Propositions 5--6, Corollary 3) and conserve mass, momentum, and kinetic energy across topology events (Proposition 1, Theorem 1). Capabilities the backend lacks lead to typed escalation rather than silent failure, and escalations are lifted monotonically as conforming solvers are registered (Lemma 4, Corollary 1).

// ---------------------------------------------------------------------------
#heading(numbering: none)[References]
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
