# Theoretical Architecture

Status: working formulation (tier rules live in [docs/AGENTS.md](AGENTS.md); shipped code and [docs/architecture.md](architecture.md) own `HEAD` implementation state; concrete engine versions, API bindings, and target module evolution live in [2026-12-04-layered-topology-handover-dual-system.md](../.agents/notes/proposed/architecture/2026-12-04-layered-topology-handover-dual-system.md)).

## Problem formulation

Given a monocular RGBA video `V = {I_1, ..., I_T}` observing dynamic multi-object interactions, reconstruct an executable, editable, physically grounded 4D hybrid simulation scene `S = (A, Theta, C_{1:T}, X_{1:T}, M_{1:T})` inside a unified rigid–articulated–elastic physics engine. Here `A` denotes decoupled visual and collision assets (including pre-bisected sub-parts, carved container walls, and coarse elastic cages), `Theta` denotes physical and material parameters, `C_{1:T}` denotes time-varying kinematic, articulated, and cohesive constraints, `X_{1:T}` denotes continuous state trajectories, and `M_{1:T}` denotes per-object, per-interval execution modes. Primary zero-shot evaluation targets **MVOIK-4D** (`with_gt`, `n = 30` scenes).

Real-world interactions in MVOIK-4D `with_gt` span five physically heterogeneous regimes:

1. **Rigid-body dynamics** (`2/30`): gravity, tipping, collision, and support transfer (`0004_brick_fall_1`).
2. **Occluded kinematics and articulation** (`8/30`): covering, uncovering, cup shuffling, and hinged opening (`0029_cups_uncover_object`, `box_open`).
3. **Elastic deformation** (`6/30`): contact compression, squeezing, bending, and rebound (`0014_press_ball_1`).
4. **Topological splitting and detachment** (`12/30`): cutting, peeling, and detaching mechanically coupled objects (`0000_cut_apple_1`).
5. **Multiphysics out-of-distribution (OOD)** (`2/30`): combustion and fluid draw/ejection (`0038_match_lit`, `0039_syringe_draw_eject_cola`).

Prior monocular 4D paradigms leave three structural gaps across these regimes:

- **Visual-only 4D representations** (`HAT-4D` memory-augmented 4DGS; `Topo-4DGS` event-tree 4DGS) lack equations of motion, contact forces, and autonomous rollout; `HAT-4D` degrades without human-in-the-loop correction (`HIF=0`), and `Topo-4DGS` main reconstructions rely on manual event annotations (with a standalone automatic event proposal in its supplement).
- **Static-topology rigid pipelines** (source-available `OVOW` per-frame static alignment or always-on rigid simulation) deadlock on topological splits and detachments, lack autonomous mode switching, and diverge at transitions where monocular depth drift meets overlapping convex hulls.
- **Zero-shot VLMs** struggle on continuous physical dynamics (`Qwen2.5-VL-72B` scores `28.1%` on four-choice next-frame selection in `Scene Dynamic Field`), while compact zero-shot VLMs exhibit severe overconfidence (`0.95` confidence on misclassified regimes in local `Qwen3.5-4B` MVOIK-4D probes).

## Definitions and notation

| Symbol | Definition | Domain / Constraints |
| :--- | :--- | :--- |
| `V` | Input monocular foreground-segmented RGBA sequence `{I_1, ..., I_T}` | Single camera, dynamic multi-object interaction |
| `G_int` | Structured Interaction Knowledge Graph (entities, lineage, joints, intervals, regime tags) | Discrete structural prior; excludes raw 6D floats |
| `B_asset` | Pluggable 3D geometry backend producing decoupled render and collision assets `A` | `{sim_proxy, procedural_blender, image_to_3d_sim}` |
| `M_k` | Per-object execution mode on interval `I_k` | `{L0 (OOD / Low-Gain / Infeasible), L1, L2, L3-Rigid, L3-Flex}` |
| `Delta_phys` | Counterfactual physics-worthiness gain `L_kin(I_k) - L_phys(I_k)` | Matched initial state, horizon, and units; threshold `delta` frozen on dev |
| `W_k` | Bounded handover blank window `[t_k^-, t_k^+]` spanning a mode or constraint switch | Exits into `L3-*` on clearance or `L0 (Infeasible)` on timeout |
| `Phi_bridge` | Handover state-projection operator over `W_k` | Full-silhouette ray calibration, lever-arm velocity de-spiking, clearance gate |
| `H_cav` | Interaction-induced hollow cavity collision hypothesis | Envelope-bounded interior carving + convex wall decomposition |
| `Pi_vlm` | Trainable discrete physical router VLM (`7B/8B`, pluggable via `PhysicsRouter`) | Outputs `M_k`, lineage/joint primitives, and coarse stiffness tier |
| `F_flow` | Continuous Flow-Matching Physics Expert (`~100M`) | Predicts handover `(SE(3), v, omega)` and positive `(E, zeta)` |

## Physics-worthiness and unified non-rigid scope

Autonomous simulation on interval `I_k` for object `i` activates through a two-stage decision: first verify three non-circular eligibility conditions (`N1–N3`) to nominate physics candidates, then commit autonomous physics only when counterfactual simulation on matched initial state, observations, and horizon yields `Delta_phys(I_k) = L_kin(I_k) - L_phys(I_k) > delta` (with `L`, `delta`, and tie rules frozen on development data):

- **N1 (Single-engine reachability)**: governing mechanics lie within rigid, articulated, or elastic solid/shell dynamics; fluid flow, combustion, and phase change fail N1 and route to `L0 (OOD)`.
- **N2 (Active dynamical coordinates)**: relevant coordinates (free 6 DoF, internal hinge/slide DoF, or elastic deformation modes) are not fully locked by an external manipulator.
- **N3 (Observable physical trigger)**: contact onset/release, loss of support, occluded motion, or silhouette compression is observed, warranting counterfactual physics testing.

Within a single unified solid-mechanics engine, a predeclared scene graph compiles all atomic bodies, joints, and chosen collision proxies into one executable model. Target regime scope spans `28/30` (`93.3%`) of MVOIK-4D `with_gt` across four executable layers, with explicit abstention on `2/30` (`6.7%`) OOD clips (actual execution coverage is reported empirically):

| Mode | Unified physical abstraction | Transition & failure semantics |
| :--- | :--- | :--- |
| **`L0 Abstain`** | Visual 4D replay with three distinct outcomes: `OOD`, `Low-Gain`, `Infeasible` | Separates unsupported physics, negligible gain (`Delta_phys <= delta`), and bridge/geometry failure |
| **`L1 Carry / Articulated`** | Separate kinematic carrier coupled via bounded constraint to a persistent dynamic payload; 1-DoF hinge/slide joints | Controlled execution; transitions to `L2` on release or topological split |
| **`L2 Handover Bridge`** | `Phi_bridge` state projection over bounded window `W_k` | Enters `L3-Rigid` / `L3-Flex` on clearance success, or `L0 (Infeasible)` on timeout |
| **`L3-Rigid`** | Persistent dynamic rigid bodies with runtime-toggleable cohesive constraints | Autonomous rigid and pre-bisected split rollout |
| **`L3-Flex`** | Coarse elastic finite-element cage driving high-resolution render mesh via skinning; compliant-rigid fallback lives in a separate recompiled model | Autonomous elastic compression/rebound; fallback migration counted separately from elastic success |

## Theoretical architecture

The system separates **scene compilation** from **causal hybrid rollout** across four mechanisms:

1. **Lineage-aware switchable constraint-topology compilation**: Commodity bidirectional mask tracking and maximum-visibility frame selection populate the object inventory (treated as perception frontend, not a claimed novelty). Common-sense lineage disambiguation compiles visual events into predeclared physical structures: *mechanically coupled detachment* (e.g., worn bag removal) compiles independent dynamic meshes joined by a toggleable cohesive weld; *parent fission* (e.g., fruit cutting) pre-bisects one parent mesh along the observed cut plane into watertight halves bound by a cohesive weld; *geometric containment* (e.g., cup over block) relies on carved collision geometry without a synthetic weld; *articulated assemblies* compile hinge/slide joints; and *elastic bodies* compile element-validated coarse elastic cages. Runtime separation disables the cohesive constraint at a step boundary and suppresses collision strictly between the separating rigid pair while preserving support contacts and sibling hypotheses.
2. **Handover blank-window bridging (`Phi_bridge`)**: Across `W_k = [t_k^-, t_k^+]`, `Phi_bridge` projects noisy monocular estimates into the next mode's feasibility basin with full simulator state snapshots per hypothesis branch:
   - *Full-silhouette 1-D camera-ray depth calibration*: slides candidate depth along `p_i(lambda_i) = c_cam + lambda_i r_i`, scores full projected silhouettes on the input view plus contact stability, rejects infeasible rays, and prunes to top-2 branches without accessing held-out views.
   - *Part-consistent velocity de-spiking*: skips mask-tearing frames, estimates each released body's twist from pre-release motion (including carrier `omega x r` lever-arm velocity in the free-body frame for rigid grasps), and preserves elastic node positions and velocities across unloading.
   - *Timeout-bounded clearance gating*: evaluates pairwise signed distance independently of suppressed contacts (accounting for margins and closing speed) until `phi_AB(q_t) >= epsilon(r_cam)`, with a finite timeout and explicit fallback when coincident cut faces descend together.
3. **Envelope-bounded hollow cavity hypothesis (`H_cav`)**: When a stationary body `B` overlaps a container `A` without rigid displacement, an interior cavity bounded within `A`'s shell envelope (preserving outer pushing walls) is carved from `A`'s collision proxy and decomposed into convex wall pieces before rollout while retaining `A`'s render mesh. Competing solid and carved precompiled models are evaluated against unoccluded motion so lifting-in-place and wall-pushed transport emerge from contact dynamics.
4. **Sim-as-Oracle dual-system learning (`Pi_vlm` + `F_flow`)**: A unified `PhysicsRouter` interface decouples discrete planning from continuous estimation and permits swapping zero-shot VLM baselines with trained checkpoints:
   - *Leakage-free `SimTrans` data & real-video bootstrapping*: `SimTrans` generates a `5k–10k` clip budget via procedural physics and rendering, split by asset family, event template, and controller, using inference-quality masks/depth/contact cues and external OOD negatives (strictly disjoint from MVOIK-4D). Optional external real-video bootstrapping retains only counterfactual-verified plans and leaves ambiguous clips unlabeled.
   - *Staged VLM Brain (`Pi_vlm`, `7B/8B`)*: processes frames overlaid with dynamic visual cues (optical flow, mask deltas, 3D contact proximity) to output discrete modes, lineage/joint primitives, and stiffness tiers (never raw 6D floats). Training stages SFT + simulator reranking before simulator-verified Reinforcement Fine-Tuning (RFT/GRPO). RFT applies hard validity gates (rejecting missing children, forbidden resets/contact muting, or abstention hacks) and scores matched-checkpoint branches with a frozen bridge so rewards attribute cleanly to discrete routing decisions.
   - *Flow-Matching Physics Expert (`F_flow`, `~100M`)*: trained on noisy/predicted router tokens and uncertain event times to predict continuous handover `(SE(3), v, omega)` and positive `(E, zeta)` mapped to engine damping, warm-starting `Phi_bridge` and benchmarked against deterministic regression and ray search at matched accuracy and end-to-end latency.

## Core assumptions and hypotheses

- **A1 (Predeclared constraint sufficiency)**: Tabletop split, detachment, containment, and hinged interactions compile onto predeclared cohesive, articulated, and carved-wall collision graphs without mid-rollout remeshing — *Falsification*: predeclared graphs deadlock or collapse silhouettes on MVOIK-4D split or containment cases.
- **A2 (Handover basin controllability)**: Full-silhouette ray calibration, `omega x r` de-spiking, and timeout-bounded clearance gating place transitions inside the target solver basin — *Falsification*: `Phi_bridge` fails to curb velocity jumps or degrades held-out visual accuracy relative to direct switching.
- **A3 (Verified elastic cage fidelity)**: Element-validated coarse elastic cages capture compression, unloading, and rebound without solver warnings or auto-resets — *Falsification*: elastic cages diverge on press-release conformance tests or trail rigid contact on MVOIK-4D `deformable` clips.
- **A4 (Sim-as-Oracle transfer)**: `Pi_vlm` and `F_flow` trained on `SimTrans` plus validity-gated RFT transfer zero-shot to MVOIK-4D — *Falsification*: trained `7B/8B` `Pi_vlm` fails to beat untuned `7B/8B` and pinned `72B` VLMs under matched cues and solver.
- **H1 (Unified layered Real2Sim gain)**: Switchable topology plus `Phi_bridge` outperforms native `HAT-4D (HIF=0)`, `OVOW` (`+ physics` adapter), and always-on rigid simulation *(open hypothesis)*.
- **H2 (Component necessity)**: Removing switchable constraints, `Phi_bridge`, or `H_cav` degrades prefix-only tail forecasting and handover stability on identical assets *(open hypothesis)*.
- **H3 (Single-engine non-rigid lift)**: `L3-Flex` improves MVOIK-4D `deformable` accuracy over rigid-only physics without regressing rigid clips *(open hypothesis)*.
- **H4 (Closed-loop small-VLM leverage)**: `Sim-as-Oracle` SFT + validity-gated RFT + `F_flow` lets a `7B/8B` router outperform a pinned zero-shot `72B` VLM at lower handover latency *(open hypothesis)*.

## Scope boundary

This formulation targets single-video executable 4D Real2Sim across rigid, articulated, topological-split, and elastic solid/shell regimes. Fluid simulation (SPH/MPM), combustion, arbitrary dynamic fracture FEM, and dense cloth self-entanglement route to `L0 (OOD)`. Case names, inferred regime tags, and held-out views are stripped from inference; training and RFT never touch `MVOIK-4D`.

## Experimental protocol and ablation axes

- **Two leak-free evaluation tracks** on `data/MVOIK-4D/with_gt/` (`n = 30`, stratified across 5 regimes; rapid conformance gate uses 5 executable fixtures — `0004_brick_fall_1`, `0029_cups_uncover_object`/`0021_shuffle_2`, `0000_cut_apple_1`, `0014_press_ball_1`, and coexisting bag detachment — plus 1 abstention fixture `0039_syringe_draw_eject_cola`):
  1. *Full-video reconstruction (`100%` input view)*: scores held-out `eval_0..eval_3` `IoU`/`PSNR`/`LPIPS`, scale-normalized max interpenetration (checked across all required pairs including suppressed pairs), handover linear velocity jump (`max ||Delta v||` in `m/s`) and integrated impulse (`N·s`), and fixed-time external-impulse perturbation survival (reporting abstentions, solver resets, and failures explicitly).
  2. *Prefix-only tail forecasting (`80%` prefix)*: perception, routing, cavity carving, and caching consume only `[1, 0.8T]`; zero pose resets, observed tool trajectories, or tail-inferred events occur after `0.8T` (verified by a tail-corruption invariance test). Scored on synchronized held-out `eval_0..eval_3` tail frames with fixed lineage matching and explicit missing-child penalties.
- **Controlled comparison axes**:
  1. **External baselines**: rerun `HAT-4D (HIF=0)` (audited for checkpoint overlap), native `OVOW` + documented physics adapter, always-on rigid, pinned zero-shot `72B` VLM (matched cues/solver), and `Ours`.
  2. **Mechanism ablations** (identical assets): `w/o` dynamic constraints, `w/o` `Phi_bridge`, `w/o` `H_cav`, `w/o` `L3-Flex`, vs. `Ours`.
  3. **Training progression**: pinned `Zero-Shot 72B` vs. `Untuned 7B/8B` vs. `7B/8B SFT` (+ simulator reranking) vs. `+ Simulator RFT` vs. `+ F_flow` (reporting end-to-end latency).

## Evidence and revision trail

- **Empirical records**: benchmark runs live under [.agents/records/](../.agents/records/README.md).
- **Decision and falsification notes**: active proposals and falsified-assumption records live under [.agents/notes/](../.agents/notes/README.md).
