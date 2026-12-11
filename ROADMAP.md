# Roadmap

Agreed near-term tasks for **Selective Real2Sim** (`real2sim-layered`; tier governance and task-line rules live in [docs/AGENTS.md](docs/AGENTS.md)).

## Active

- [ ] **Phase 0.5 / IR v2 Contract Freeze** — Upgrade `schemas/ir.py`, `schemas/pipeline.py`, and `tach.toml` to IR v2 (`OwnershipSpec`, `PhaseSpec`, `ModeDecision(level, reason)`, `twin_applicable`, `derive_topology`, `ContinuumHandoverState`, `InterfaceSurgeryProtocol`, `required_capabilities(e)` with `continuum_loaded_handover`/`nonplanar_interface`, `verify/` package boundary) — verified by L1 schema & `make check`.
- [ ] **Phase 1 / Solver-Independent `verify/` & Core `agent/` Rewrite** — Build `verify/` (`sdf.py`, `psi.py`, `heldout.py` blocked masked-frame CV, `comotion.py`), `sim/surgery.py` (planar fission + `InterfaceSurgeryProtocol`), and rewrite `worthiness.py` (ordered 8-branch decision), `handover.py` (per-entity continuous SDF ray solve + mass-free energy bound), `refiner.py` (best-so-far full-interval discrete falsification), and `orchestrator.py` (fix 4 verified bugs + monotone coupled fixpoint recheck); calibrate thresholds on 20 cross-simulator synthetic scenes — verified by property tests (conservation `< 1e-9`, ray invariance, monotone termination, tri-state) and synthetic AUROC `>= 0.75`.

## Up next

- [ ] **Phase 2 / VLM Commonsense Compiler De-Leakage & Phase Alignment** — Strip MVOIK-4D keyword rules and L3-forcing hints from `tools/vlm.py`, add `tools/temporal_cues.py` (flow peaks, mask area derivatives, contact proximity, split frames) to anchor `PhaseSpec`, attach visual frames to diagnostic refinement, and fix derived-child full-trajectory inheritance — verified by banned-keyword scan test and `<= 15%` relative `S_recon` drop on the 9 hard cases (`rhos` 2×96 GB).
- [ ] **Phase 3 / High-Performance `Newton 1.0` Tier & Full Benchmark Matrix** — Wire `Newton 1.0` (MJWarp batched CV/counterfactual probes + VBD `ContinuumHandoverState`) and non-planar `InterfaceSurgeryProtocol`, add `DexYCB` (20) / `HOI4D` (20) / `PhysTwin` (10) adapters + 60 cross-simulator synthetic scenes, and run full 30-case `MVOIK-4D/with_gt` Table 1–3 comparisons & ablations on `PublicTrain-GPU` (reporting `S_recon`, `S_twin`, `C`, `AURC` with bootstrap 95% CI).
- [ ] **Phase 4 / Manuscript Finalization & Cold Review** — Populate real benchmark tables/figures in [paper/theory.typ](paper/theory.typ) and [paper/theory.zh.typ](paper/theory.zh.typ) and pass zero-Critical heterogeneous cold review.
