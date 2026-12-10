# Roadmap

Agreed near-term tasks for `real2sim-layered` (tier governance, edit authorization, and task-line rules live in [docs/AGENTS.md](docs/AGENTS.md)).

## Active

- [ ] Refactor repository in place onto two-plane orthogonal `FactorizedSceneIR` (`schemas/ir.py`, `schemas/pipeline.py`) and engine-agnostic mechanics primitives (`bilateral_coupling`, `cohesive_interface`, `boundary_attachment`, `revolute_joint`, `prismatic_joint`, `pairwise_contact_exclusion`, `hollow_shell_collider`) — verified by L1 schema, preflight fail-closed, and `bag_detach` rigid-flexible Lowering tests.
- [ ] Build capability-declared tool and solver plugin slots (`MaskTracker`, `DepthCamera`, `AssetLifter`, `PartDecomposer`, `FactorizedReasoner`, `PhysicsBackend` with zero default backend) plus `configs/profiles/*.yaml` and checkpoint `artifact_manifest.json` preflight gating — verified by L1 wiring and negative-rejection tests.
- [ ] Complete closed-loop Stage 1–5 behavioral engine (`N1–N3`, real EGL/depth `Phi_bridge` with state write-back, competing `H_cav` cavity carving, occlusion-aware `Delta_phys`, and bounded `K=2–3` diagnostic refiner) — verified by L2 6-fixture closed-loop metrics and visual renders on `rhos`.

## Up next

- [ ] Bind `rhos` PFS storage (`MVOIK-4D`, `SAM2`, `SAM 3D` / `Hunyuan3D-2` + `PartField`, `MoGe`, `Blender 4.2`, local VLM) via `.devcraft/profiles/rhos.toml` and cache 30-scene multi-granularity assets on PFS.
- [ ] Run full 30-case `MVOIK-4D/with_gt/` full-video reconstruction & physics benchmark (plus external generalization on `DexYCB`/`HOI4D`/`PhysTwin` and cross-simulator synthetic suite) covering external baselines (`HAT-4D (HIF=0)`, `OVOW + physics`, `Harness4D`, always-on rigid, always-L1), representation ablation (5-way vs. orthogonal Entity/Part), and selective-gating/mechanism ablations (`Phi_bridge`, `H_cav`, worthiness gate, `K=0,1,2–3`).
- [ ] Distill concluded studies under `.agents/records/` and `.agents/notes/concluded/` and prepare manuscript figures and tables.
