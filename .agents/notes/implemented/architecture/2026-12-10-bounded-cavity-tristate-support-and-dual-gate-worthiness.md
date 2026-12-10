# Agent Note: Bounded Hollow-Cavity Carving, Tri-State Support, Dual-Gate Worthiness, and Candidate Admission

Status: implemented

## Problem

End-to-end MVOIK-4D reconstruction exhibited four systemic failure modes:

1. **Unbounded concave collision proxies**: High-poly hollow containers (`~20k` faces) produced unbounded convex decompositions (`maxgeom` overflow and `>38 min` hangs on `0031`, `>17 min` on `0029`), and per-step Pydantic telemetry construction saturated CPU rollouts (`~275k` models/case).
2. **Binary support conflation and global worthiness masking**: Unobserved support (raised platform or occluded tabletop) was conflated with disproved free-fall, causing `L3_AUTONOMOUS` collapses (`0016`, `0017`); global `Delta_phys` aggregation masked single-entity divergence and `0.0` defaults hid unobserved entities.
3. **Cache coupling and non-atomic writes**: Coupling `target_size_m` into raw 3D generation keys forced redundant GPU lifting across scale tweaks, and offline ablations lacked a fail-closed read-only cache gate.
4. **Ghost-track over-merging and border-sliver inflation**: Containment-based deduplication merged spatially distinct touching objects (`0014` stick/ball, `0023` gripper/cards), while residual foreground discovery promoted single-frame flashes and co-moving edge slivers into persistent entities.

## Decision

1. **Bounded cavity carving and cached telemetry (`sim/cavity.py`, `sim/backends/mujoco.py`, `sim/diagnostics.py`)**: Carve open container shells into radial-sector × height-band convex wall prisms under `CavityApproxPolicy` (`<=48` walls, opening-axis guard, process-local immutable geometry LRU cache), assign volume-weighted wall masses (`mass_fractions`) with 5-box fallback, evaluate purely kinematic `probe_distance` in O(1), and record inner-loop telemetry with model-cached `@dataclass(slots=True)` `StepDiagnosticSample` instances (materializing Pydantic once in `summarize_diagnostics`, `~10x` rollout speedup).
2. **Tri-state support and dual-gate worthiness (`schemas/models.py`, `tools/depth_moge.py`, `tools/vlm.py`, `agent/worthiness.py`, `agent/orchestrator.py`)**: Represent support explicitly as `SupportState` (`observed`, `disproved`, `unknown`); extract read-only `support_evidence_by_instance` checking sustained free-fall before static support surfaces so post-landing frames never mask airborne drops; isolate per-entity `EntityLocalDiagnostics` (`pos_err_norm`/`rot_err_rad = None` when unobserved); gate `L3_AUTONOMOUS` on both `N3` and absolute observation consistency (`obs_consistent is not False`); verify the committed mixed-mode IR via monotonic fixed-point `recheck_committed_execution`.
3. **Layered atomic cache (`tools/geometry.py`, `cli.py`)**: Separate Layer 1 `raw_generation` (despilled crop + generation hyperparameters, excluding `target_size_m`) from Layer 2 `canonical_assets` (CPU scaling and convex hulls), publish manifests via unique same-directory temp files (`os.replace`), and enforce `--cache-only` fail-closed ablations with explicit `--cases-file` manifests.
4. **Candidate admission and distinct-label dedup protection (`tools/sam2_tracker.py`, `tools/trackers.py`)**: Route residual foreground through `candidate -> confirmed` admission (`InstanceProvenance`, `CandidateTrackEvidence`) that rejects single-frame flashes and co-moving border slivers while preserving revealed small objects (including stationary objects uncovered by slowly moving occluders) and `SPLIT_CHILD`; protect distinct specific-label seed pairs with low prompt-box IoU (`<0.35`) from containment merging (`>=0.80`) unless mask IoU reaches `>=0.65`.

## Alternatives considered

- **Always replacing hollow containers with 5-box proxies**: Preserves speed but loses curved wall geometry and accurate rim contact on cups/bowls.
- **Forcing 3D contact or locking relative trajectories from 2D mask adjacency**: Rejected because it violates the physics-first, calibrated on-ray contact invariant (`docs/architecture.md`).
- **Disabling residual foreground discovery globally**: Rejected because occluded objects uncovered mid-clip (e.g., `0029` green ball under a lifted cup) cannot be seeded at frame 0.
- **Increasing MuJoCo `maxgeom` without bounding wall count**: Masks O(N^2) collision overhead rather than bounding per-container complexity.

## Consequences

- `IR_SCHEMA_VERSION=1`, `RUNTIME_CONTRACT_VERSION=2`, and `axes_taxonomy_digest()` remain unchanged, preserving full warm v2 cache compatibility for `--cache-only` ablations.
- All 9 MVOIK-4D hard cases complete with `ZERO_MAXGEOM_WARNINGS` and `stage=committed_mixed_mode` ([study record](../../../records/2026-12-10-mvoik4d-9case-hard-ablation/README.md)); local verification passes `301 passed, 1 skipped`.
- `recheck_committed_execution` currently gates on translation, floating, and penetration; adding an explicit `rot_err_rad` bound remains follow-up work to catch pure rotational tipping (`0016` P1).
