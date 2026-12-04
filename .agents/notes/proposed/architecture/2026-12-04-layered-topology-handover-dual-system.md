# Agent Note: Layered Topology, Handover Bridge, and Dual-System Target Architecture

Status: proposed

## Implementation status

The [architecture contract](../../../../docs/architecture.md) lists the shipped modules and runtime behavior. Remaining work includes Hunyuan3D mesh pre-bisection, bidirectional SAM2 with metric depth, live 7B/8B GPU router training, and benchmark rendering and scoring from v2 rollouts.

## Problem

The legacy `layer1.py`, `layer2.py`, and `layer3.py` loop uses fixed rigid proxies and a zero-shot `Qwen3.5-4B` classifier. Its evaluation couples Layer-2 candidate selection to the reported `CF-OK` boolean. The target architecture addresses those limitations with predeclared topology, explicit handover states, native elastic simulation, and separate training and evaluation paths.

## Proposal

Evolve `src/real2sim_layered/` along the downward-only `tach.toml` contract to realize [docs/theory.md](../../../../docs/theory.md) while separating inference, evaluation, and training data boundaries:

| Package | Target modules & contracts | `tach.toml` dependencies |
| :--- | :--- | :--- |
| `schemas/` | Add `ExecutionMode` (`L0_OOD`, `L0_LOW_GAIN`, `L0_INFEASIBLE`, `L1`, `L2`, `L3_RIGID`, `L3_FLEX`), `LineageKind` (`coexisting`, `pre_bisected`, `containment`, `articulated`, `flex_cage`), `ConstraintSchedule`, `HandoverWindow`, `PhysicsRouterOutput`, abstract `PhysicsRouter` / `HandoverPredictor` protocols, and `.better-env/profiles/` resolution plus `with_gt` marker verification in `config.py`. | Stdlib + `pydantic` |
| `tools/` | Add perception adapters (`perception.py`: bidirectional `SAM2` + metric depth, supporting strict `[1, t_cut]` prefix truncation), `Hunyuan3D-2` pre-bisection mesh lifter (`image_to_3d.py`), and `router.py` implementing zero-shot VLM cold-start and trained `Pi_vlm` inference behind `PhysicsRouter`. Strip case names and inferred regime strings from all model inputs. | `schemas` |
| `sim/` | Upgrade `mujoco_builder.py` for `MuJoCo >= 3.3.3` (certified against `uv.lock` `4.0.1`): separate `mocap` carriers + persistent dynamic payloads, predeclared `eq_active` `<weld/>` toggles, `hinge`/`slide` joints with actuator bounds, per-`MjData` scoped `mjcb_contactfilter` pairwise muting (preserving default masks and floor contacts), and element-validated 2D/3D `<flexcomp>` cages with barycentric skinning plus separate recompiled compliant-rigid (`solref`/`solimp`) fallback. Extract shared `CoACD` wrapper (`decompose.py`, without importing `image_to_3d.py`) and add envelope-bounded `cavity.py`. Upgrade `diagnostics.py` to check `MjData.warning` flags (`BADQPOS/QVEL/QACC`, `CONTACTFULL`), scale-normalized penetration across muted pairs, linear velocity jump (`m/s`), and integrated contact impulse (`N·s`). | `schemas` |
| `agent/` | Replace legacy `layer1/2/3` orchestration with `topology.py` (lineage-to-constraint compiler), `handover.py` (`Phi_bridge`: full-silhouette 1-D ray calibration, `omega x r` velocity de-spiking, flex node velocity preservation, timeout-bounded clearance gate, full branch snapshots, input-view-only top-2 pruning), and `rollout.py` (causal hybrid rollout consuming `PhysicsRouter` and optional `HandoverPredictor` via `schemas/` protocols; never imports `train/`). | `schemas`, `sim`, `tools` |
| `eval/` | Decouple candidate selection from scoring in `metrics.py`. Implement two tracks: (1) full-video reconstruction (`eval_0..eval_3` `IoU`/`PSNR`/`LPIPS`, penetration, handover velocity jump/impulse, fixed-time perturbation survival with explicit abstention/reset/failure counts) and (2) strict `80%` prefix-only tail forecasting on synchronized held-out frames with fixed lineage matching and missing-child penalties. | `schemas`, `sim` |
| `train/` *(isolated from `eval/` and benchmark loaders)* | Add `simtrans.py` (procedural `MuJoCo >= 3.3.3 + Blender` generator split by asset/template/controller with inference-quality cues and external OOD negatives), `vlm_rft.py` (staged SFT + simulator reranking + validity-gated GRPO with frozen bridge), and `flow_expert.py` (`~100M` Flow-Matching predictor trained on noisy router tokens). Depends on `sim/` and `agent/` inference contracts for rollout rewards, never imports `eval/` or `tools/mvoik4d.py`. | `schemas`, `sim`, `tools`, `agent` |
| `cli.py` & `train_cli.py` | Keep `cli.py` strictly on inference/evaluation (`schemas`, `tools`, `eval`, `agent`); isolate training entrypoints (`gen-simtrans`, `train-sft`, `train-rft`, `train-flow`) in `train_cli.py` (`schemas`, `train`) so `cli.py` never pulls training stacks. | Acyclic split entrypoints |

Key engineering invariants:

1. **Dual-boundary leakage prevention**: `train/` has neither an import path to `eval/` nor data-loader access to `MVOIK-4D`; `eval/` prefix forecasting enforces `[1, 0.8T]` truncation before perception, caching, and routing, verified by a tail-corruption invariance regression test.
2. **Predeclared single-model contract vs. explicit fallback migration**: runtime `<weld>` toggles, articulated joints, and rigid–flex contact run inside one precompiled `MjModel`; fallback from `<flexcomp>` to compliant rigid or switching to a newly carved collider executes as an explicit recompiled model migration with state mapping and separate outcome accounting.
3. **Incremental `tach.toml` and `docs/architecture.md` sync**: add each new module to [tach.toml](../../../../tach.toml) and update [docs/architecture.md](../../../../docs/architecture.md) only in the commit that ships real code.

## Alternatives considered

- **Coupling `train -> eval` for RFT rewards**: rejected because importing the benchmark scorer into training blurs evaluation isolation; shared physical primitives belong in `sim/diagnostics.py` and `schemas/`.
- **Mutating `mocap` bodies or `<flexcomp>` cages in-place at runtime**: rejected because MuJoCo prohibits adding a free joint to a mocap body or converting a compiled flex cage into a rigid proxy without recompilation; separate mocap carriers + persistent dynamic payloads and explicit fallback migrations match MuJoCo's actual engine contract.
- **Cross-engine rigid + MPM/Taichi hybrid**: rejected due to cross-solver contact coupling overhead and schedule risk; native `MuJoCo >= 3.3.3 <flexcomp>` covers elastic solids and shells inside one solver while fluid/combustion routes cleanly to `L0_OOD`.

## Acceptance criteria

1. `sim/` conformance tests on the pinned `MuJoCo` version (`>= 3.3.3`, `4.0.1` in `uv.lock`) verify: `eq_active` `<weld>` toggle on separate mocap/dynamic payload, per-`MjData` `mjcb_contactfilter` muting preserving floor contacts and sibling branches, `<hinge>` actuation, carved-wall lifting-in-place AND wall-pushed transport, and `<flexcomp>` load/unload/rebound under timestep refinement with zero `MjData.warning` flags.
2. `eval/` unit tests verify: fixed lineage matching penalizes missing split children, `CF-OK` selection decoupling, and deleting/corrupting `[0.8T+1, T]` produces bit-identical `80%` prefix forecast artifacts.
3. Six named fixtures — 5 executable (`0004_brick_fall_1`, `0029_cups_uncover_object`/`0021_shuffle_2`, `0000_cut_apple_1`, `0014_press_ball_1`, coexisting bag detachment) plus 1 abstention (`0039_syringe_draw_eject_cola`) — pass end-to-end verification before 30-scene scaling.
4. `make check` (`ruff`, `pyright`, `tach`, `ast-grep`, `vulture`, `deptry`, `shellcheck`, `check-docs.sh`, `pytest`) passes on every milestone commit.

## Risks

- **Coarse `<flexcomp>` stability under sharp contacts**: small node counts do not guarantee stability if element quality or contact radius is poor. Mitigation: certify press-release rebound in W1 under timestep refinement, check `MjData.warning` flags explicitly, and record compliant-rigid fallback separately from elastic success.
- **GRPO reward hacking and rollout latency**: long rollouts slow GRPO and naive rewards incentivize over-carrying or abstention. Mitigation: gate GRPO behind SFT + simulator reranking, enforce hard structural validity filters, cache compiled models, evaluate short matched windows in parallel, and freeze `Phi_bridge` during router RFT.
- **Coincident cut-face clearance deadlock**: two cut halves falling together may never exceed clearance threshold. Mitigation: equip `Phi_bridge` with a bounded timeout and explicit recovery/fallback state.
