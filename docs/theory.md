# Theoretical Architecture

Status: working formulation (tier rules live in [docs/AGENTS.md](AGENTS.md); shipped code and [docs/architecture.md](architecture.md) own `HEAD` implementation state).

## Problem formulation

Given a monocular RGBA video `V = {I_1, ..., I_T}` observing dynamic multi-object interactions, reconstruct an executable, perturbable, physically grounded 4D hybrid simulation scene `S = (G_ir, A, Theta, X_{1:T}, M_{1:T})`. Here `G_ir` denotes a canonical, engine-agnostic **Factorized Multi-View Scene Graph** (`FactorizedSceneIR`) over entities and mechanical parts, `A` denotes decoupled visual and collision assets (including pre-bisected sub-parts, carved hollow shells, and coarse continuum cages), `Theta` denotes discrete material tiers and calibrated physical parameters, `X_{1:T}` denotes continuous state trajectories, and `M_{1:T}` denotes per-entity, per-interval execution modes. Primary zero-shot evaluation targets **MVOIK-4D** (`with_gt`, `n = 30` scenes).

Prior monocular 4D paradigms leave three structural gaps on complex multi-object interactions:

- **Visual-only 4D representations** (`HAT-4D`, `Topo-4DGS`) fit observed appearance and trajectories but lack equations of motion, contact forces, and autonomous rollout; they break under future forecasting (`80%` prefix truncation) and external perturbations, while `HAT-4D` degrades without human-in-the-loop correction (`HIF=0`).
- **Static rigid Real2Sim pipelines** (`OVOW`, always-on global rigid simulation) assume monolithic rigid bodies, invariant topology, and unconditional physics activation; they explode on topological splits, force flexible sub-parts (such as backpack straps) into rigid proxies, and deadlock on enclosed cavities.
- **One-shot VLMs and single-field estimators** (`PhysVerse`, zero-shot VLMs) either miss discrete topological/containment events or exhibit severe uncalibrated overconfidence (`0.95` confidence on misclassified regimes in local `Qwen3.5-4B` probes) when forced into mutually exclusive regime labels.

## Two-plane orthogonal representation and multi-view granularity

Real-world interactions are cross-products of orthogonal physical properties rather than mutually exclusive regime buckets, and the same physical assembly decomposes at different granularities depending on the physical view. Each object is modeled as a two-level **Entity -> Part** hierarchy across two strictly separated planes:

| Plane | Axis | Granularity | Orthogonal domain |
| :--- | :--- | :--- | :--- |
| **Plane I (Physical World)** | **1. Topology & Connectivity** | Entity & cross-entity edges | `intact`, `detachable_coupling`, `fission_split`, `articulated_joint`, `merging_adhesion` |
| **Plane I (Physical World)** | **2. Constitutive Mechanics** | Part (heterogeneous per entity) | `rigid`, `elastic_solid`, `flexible_1d_2d`, `plastic_or_fracture`, `fluid_or_multiphysics` |
| **Plane I (Physical World)** | **3. Contact & Interface** | Part & internal edges | `convex_hull`, `hollow_cavity` (`H_cav`), `boundary_attachment`, `friction_support` |
| **Plane I (Physical World)** | **4. Forcing & Agency** | Entity x interval | `autonomous`, `agent_grasp`, `tool_mediated`, `self_actuated` |
| **Plane II (Epistemic & Control)** | **5. Visual Observability** | Entity x interval | `fully_visible`, `contact_occluded`, `enclosed_unobserved` |
| **Plane II (Epistemic & Control)** | **Derived Activation (`M_k`)** | Entity x interval | Derived from Plane I + Plane II + backend capability: `L0` (`OOD` / `Low-Gain` / `Infeasible`), `L1`, `L2`, `L3` |

For example, a turtle backpack detached from a capybara (`bag_detach`) is a **single separable entity** under the Topology view (`detachable_coupling` to the capybara, persistent internal bonds inside the backpack) while decomposing under the Constitutive view into a stiff `shell_body` part and two `flexible_1d_2d` strap parts joined by permanent `boundary_attachment` constraints. Dataset regime tags (`PhysicalRegime`) serve strictly as external evaluation strata, never as internal routing bottlenecks.

### Engine-agnostic mechanics primitives (`FactorizedSceneIR`)

`FactorizedSceneIR` expresses physical constraints solely in classical and continuum mechanics primitives—never simulator-specific dialect—and lowers them to a target solver via explicit capability negotiation:

- **`bilateral_coupling`**: 6-DoF bilateral rigid coupling `g(q_A, q_B) = 0` between distinct entities with an explicit release instant `t_rel`.
- **`cohesive_interface`**: pre-bisected parent split plane binding watertight sub-parts until a fission trigger.
- **`boundary_attachment`**: persistent anchoring of flexible-part boundary nodes to a parent rigid/stiff part frame within the same entity.
- **`revolute_joint` / `prismatic_joint`**: 1-DoF rotational or translational kinematic pair with actuator bounds.
- **`pairwise_contact_exclusion`**: temporary contact suppression strictly between separating parts during clearance, preserving support and unrelated contacts.
- **`hollow_shell_collider` (`H_cav`)**: interior-carved multi-wall collision shell preserving outer pushing surfaces while permitting interior occupancy.

## Behavioral decision logic and three core mechanisms

Every entity follows a causal, bounded five-stage decision state machine operating strictly on prefix observations `V_{1:t}`:

1. **Eligibility gating (`N1–N3`)**:
   - **N1 (Solver-domain reachability)**: constitutive mechanics lie within the target solver's declared capability set (e.g., solid/shell mechanics); unsupported continuum/multiphysics regimes route directly to `L0 (OOD)`.
   - **N2 (Active dynamical coordinates)**: relevant rigid, articulated, or elastic DoFs are not fully locked by an external carrier; locked intervals remain in `L1 (Externally Driven)` while monitoring for release, split, or occlusion triggers.
   - **N3 (Observable physical trigger)**: release, fission onset, contact compression, or anomalous occlusion without rigid displacement activates Stage 3 orthogonal compilation.
2. **Discontinuity handover bridging (`L2: Phi_bridge` over blank window `W_k = [t_k^-, t_k^+]`)**:
   - *Observability-weighted 1-D camera-ray & depth projection*: calibrates candidate depth along `p_i(lambda_i) = c_cam + lambda_i r_i` against input-view silhouettes and metric depth, down-weighting frames marked `contact_occluded`.
   - *Part-consistent velocity de-spiking*: estimates release twist from pre-release motion with rigid lever-arm velocity (`omega x r`) while preserving flexible-node velocities across unloading.
   - *Timeout-bounded clearance gating*: evaluates pairwise signed distance `phi_AB(q_t) >= epsilon(r_cam)` independently of suppressed contacts; clearance injects calibrated `(q, v)` into autonomous rollout, whereas timeout or solver divergence exits cleanly to `L0 (Infeasible)`.
3. **Occlusion-aware counterfactual worthiness (`Delta_phys`) and diagnostic closed-loop refinement**:
   - Compares matched kinematic replay against autonomous physics rollout via `Delta_phys(I_k) = L_kin(I_k) - L_phys(I_k)` with threshold `delta` frozen on development data. Visible intervals score input-view silhouette and contact residuals; `enclosed_unobserved` intervals substitute physical feasibility priors (zero interpenetration, support conservation) and re-emergence consistency (strictly causal on prefix tracks).
   - **Simulator-verified iterative refiner**: physical anomalies (interpenetration, excessive floating, handover velocity spikes, cavity collisions, solver warnings) feed structured diagnostics back to the VLM reasoner for at most `K = 2–3` bounded revision rounds—revising orthogonal axes, toggling `H_cav`, adjusting part flexibility, or escalating to `L0 (Infeasible)`.
   - Physically consistent rollouts commit `L3 (Autonomous Physics)` when `Delta_phys > delta` and exit to `L0 (Low-Gain)` otherwise.

## Core assumptions and falsifiable hypotheses

- **A1 (Factorized sufficiency)**: Two-plane orthogonal axes plus two-level Entity/Part mechanics primitives express composite tabletop detachment, fission, containment, articulation, and heterogeneous rigid-flexible motion without mid-rollout remeshing — *Falsification*: composite cases collapse or deadlock despite valid part geometry.
- **A2 (Handover basin controllability)**: Observability-weighted `Phi_bridge` with `omega x r` de-spiking and state write-back places transitions inside the solver stability basin — *Falsification*: `Phi_bridge` fails to reduce handover velocity jumps or degrades held-out visual accuracy over direct switching.
- **A3 (Diagnostic disambiguation)**: Structured simulator diagnostics resolve single-pass VLM overconfidence and monocular occlusion/material ambiguity within `K <= 3` rounds — *Falsification*: iterative refinement fails to improve physical consistency or held-out IoU over `K = 0`.
- **H1 (Unified Real2Sim lift)**: Discontinuity-aware factorized Real2Sim outperforms `HAT-4D (HIF=0)`, `OVOW (+ physics)`, and always-on rigid simulation on both full reconstruction and `80%` prefix forecasting *(open hypothesis)*.
- **H2 (Orthogonal multi-view gain)**: Factorized Entity/Part representation outperforms mutually exclusive single-label regime routing on composite rigid-flexible and topological interactions *(open hypothesis)*.
- **H3 (Closed-loop component necessity)**: Removing `Phi_bridge`, `H_cav`, worthiness gating, or diagnostic refinement (`K = 0` vs `1` vs `2–3`) degrades handover stability, physical validity, and tail forecasting *(open hypothesis)*.

## Scope boundary and experimental protocol

- **Scope boundary**: Targets single-video executable 4D Real2Sim across rigid, articulated, pre-bisected fission, detachable heterogeneous rigid-flexible assemblies, and volumetric/shell elasticity. Unsupported multiphysics (e.g., combustion or fluid solvers absent from the active backend capability spec) route explicitly to `L0 (OOD)`. Case names, ground-truth regime tags, and held-out views are stripped from inference.
- **Leak-free dual-track evaluation** on `data/MVOIK-4D/with_gt/` (`n = 30` scenes; rapid conformance gate uses 6 named fixtures covering rigid fall, cup containment, apple fission, elastic compression, heterogeneous `bag_detach`, and OOD abstention):
  1. *Track A (`100%` reconstruction)*: held-out `eval_0..eval_3` `IoU`/`PSNR`/`LPIPS`, scale-normalized max interpenetration, floating ratio, handover velocity jump (`m/s`), external-impulse perturbation survival, and explicit `L0` (`OOD` / `Low-Gain` / `Infeasible`) accounting.
  2. *Track B (`80%` prefix forecasting)*: perception, routing, cavity carving, and refinement consume strictly `[1, 0.8T]`, verified by an automated tail-corruption invariance test; scored on held-out tail frames with fixed lineage matching and missing-child penalties.
- **Controlled comparison axes**: (1) external baselines (`HAT-4D (HIF=0)`, `OVOW + physics`, always-on rigid); (2) representation ablation (single-label 5-way vs. orthogonal Entity/Part); (3) behavioral mechanism ablation (`w/o Phi_bridge`, `w/o H_cav`, `w/o Worthiness gate`, and refiner rounds `K = 0, 1, 2–3`).

## Evidence and revision trail

- **Empirical records**: benchmark runs live under [.agents/records/](../.agents/records/README.md).
- **Decision and falsification notes**: active proposals and concluded records live under [.agents/notes/](../.agents/notes/README.md).
