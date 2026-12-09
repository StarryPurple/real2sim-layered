# Architecture Contract

The Python package lives in `src/real2sim_layered/`. Standing commands live in [AGENTS.md](../AGENTS.md), and the living mathematical formulation lives in [docs/theory.md](theory.md) and [paper/theory.typ](../paper/theory.typ).

## Module ownership and imports

[tach.toml](../tach.toml) enforces exact package imports (`exact = true`). Update `tach.toml` whenever package edges change.

| Module | Responsibility | Package imports |
| :--- | :--- | :--- |
| `schemas/` | `models.py` owns dataset, camera, perception, and visual metric schemas; `ir.py` owns two-plane orthogonal `FactorizedSceneIR` and engine-agnostic mechanics primitives; `pipeline.py` owns capability specs, `ArtifactManifest`, `PipelineProfile`, and runtime protocols; `config.py` resolves `.config/devcraft.toml [env]` bindings from `.devcraft/profiles/`. | None |
| `tools/` | `mvoik4d.py` loads MVOIK-4D clips, anonymizes case tokens, and truncates causal prefixes; `trackers.py` and `sam2_tracker.py` extract RGBA instance tracks and crops (`alpha_cc`, `grounded_sam2`); `depth_moge.py` and `geometry.py` estimate metric depth/camera pitch (`canonical_floor`, `moge2_metric`), lift textured 3D + CoACD assets (`procedural_proxy`, `hunyuan3d_2`, `hunyuan3d_2_full`, `sam3d_objects`), and build part graphs (`passthrough`, `partfield`); `vlm.py` and `reasoners.py` run heuristic or OpenAI-compatible VLM IR proposals and diagnostic revisions. | `schemas` |
| `sim/` | `registry.py` enforces zero-default explicit backend selection and capability checks; `backends/mujoco.py` lowers `FactorizedSceneIR` primitives into MJCF (textured visual meshes + CoACD collision hulls, `<flexcomp>` + pinned boundary attachments, hollow cavities, PCHIP kinematic trajectories, runtime constraint toggles, state injection, segmentation-backed RGBA EGL rendering, and 4-pass orthogonal debug views); `cavity.py`, `decompose.py`, `_mujoco.py`, and `diagnostics.py` provide hollow shells, CoACD/bisection, state snapshots, and physics diagnostics. | `schemas` |
| `agent/` | `preflight.py` loads YAML profiles and runs three-state (`PASS`/`WARN_SHIFT`/`BLOCK`) wiring and `artifact_manifest.json` gates; `ray_contact.py` resolves Newtonian-triggered, strictly on-ray non-penetrating (`d >= 0`) depth disambiguation via MuJoCo signed distance; `worthiness.py` executes `N1–N3` eligibility and `Delta_phys` verdicts; `handover.py` runs observability-weighted `Phi_bridge`, `omega x r` de-spiking, and transactional clearance; `refiner.py` runs bounded `K`-round diagnostic refinement; `orchestrator.py` coordinates Stages 1–5 end-to-end. | `schemas`, `sim` |
| `eval/` | `metrics.py` scores multi-view RGBA silhouettes and appearance; `dual_track.py` evaluates Track A (`100%` recon) and Track B (`80%` prefix forecast with bit-identical tail-corruption invariance); `artifacts.py` writes stage-by-stage bundles (`01_perception` through `05_renders_and_videos`), H.264 MP4 videos, `eval_0` and calibrated `input` comparison videos, 2x2 orthogonal factorized debug videos, temporal-median real-background composites, and diagnostic contact sheets. | `schemas` |
| `cli.py` | Profile-driven commands (`probe-inspect`, `validate-profile`, `reconstruct-case`, `eval-dual-track`), leak-free `--asset-cache-dir` reuse, and `--baseline-mode` ablations (`always_rigid`, `always_l1`, `no_cavity`, `no_refiner`). | `schemas`, `tools`, `sim`, `eval`, `agent` |

## Pipeline profiles and zero-default startup gate

- Every run binds an explicit YAML profile under `configs/profiles/` (`smoke_cpu_mujoco.yaml`, `hunyuan3d_qwen27b_mujoco.yaml`, `hunyuan3d_moge_partfield_mujoco.yaml`, `sam3d_partfield_mujoco.yaml`) declaring every tool slot and a non-empty `physics_backend`.
- `run_preflight_checks` blocks startup (`BLOCK`) if `physics_backend` is unregistered, if `asset_lifter.provides_scene_pose=False` lacks a `depth_camera`, or if a bound checkpoint's `artifact_manifest.json` violates `IR_SCHEMA_VERSION`, `axes_taxonomy_digest()`, prompt digest, or `hard_requires`. Cross-plugin shifts yield `WARN_SHIFT` only when `allow_plugin_shift=true`.
- Each `reconstruct-case` run writes all intermediate and final assets under `<out-dir>/<case_id>/`: `01_perception/`, `02_assets_3d/`, `03_factorized_ir/`, `04_simulation/` (including compiled `scene.xml`), and `05_renders_and_videos/` (per-view `.mp4`, `comparison_gt_vs_recon.mp4`, `comparison_input_gt_vs_recon.mp4`, `debug_orthogonal_axes.mp4`, optional `input_on_real_bg.mp4`, `contact_sheet.png`, `report.json`, and `report.md`).

## Runtime invariants

1. **Deterministic activation**. GPU PyTorch, headless MuJoCo (`MUJOCO_GL=egl`), bundled Blender 4.2, and `tools/Hunyuan3D-2` (with `transformers` v5 DINOv2 key-remapping shims) activate via `source scripts/env.sh`. Never hardcode machine-local paths inside `src/real2sim_layered/`.
2. **Single env owner**. `schemas/config.py` is the sole owner reading `.config/devcraft.toml [env]`, `.devcraft/profiles/`, and dotenv bindings; `ast-grep` bans scattered `os.environ` reads inside `src/`.
3. **Boundary validation and explicit errors**. Validate external YAML, VLM JSON, manifests, and IR contracts via Pydantic; `ast-grep` bans silent `except ...: pass` swallowing.
4. **Suppression hygiene**. Every `# noqa`, `# pyright: ignore`, or `# shellcheck disable=` requires a concrete inline reason (`ruff` `RUF100` enforces zero stale suppressions).
5. **Tracked scope**. Keep `.venv/`, `data/`, `cache/`, `tools/`, `tmp/`, `.agents/scratch/`, `.devcraft/`, `outputs/`, and compiled `paper/*.pdf` outside git tracking.
6. **Physics-first contact and ray consistency**. Never force 3D contact, off-ray translation, artificial interpenetration, collision muting, or relative-trajectory locking from single-frame 2D mask adjacency or "should touch" assumptions. Monocular depth disambiguation must remain on the calibrated camera ray (`p(lambda) = o + lambda * d`), trigger only from dynamical or force-balance evidence, and solve non-penetrating signed-distance contact (`d >= 0`) via the physics backend; unresolved geometric mismatch must surface in diagnostics rather than hidden fitting.

## Exclusions and external harness gates

- **Blender embedded runtime**: `src/real2sim_layered/sim/blender_worker.py` runs inside Blender 4.2's embedded Python (`bpy`/`mathutils`), so `pyright`, `tach`, `vulture`, and `deptry` exclude it while `ruff` formats and lints it.
- **External `devcraft` gates**: Docs, Bash, and env-contract gates live in `StarryPurple/devcraft` (pinned in [.pre-commit-config.yaml](../.pre-commit-config.yaml)) and execute from `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/`.
