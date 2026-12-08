# Architecture Contract

The Python package lives in `src/real2sim_layered/`. See the repository checks and research formulation in [AGENTS.md](../AGENTS.md) and [theory.md](theory.md).

## Module ownership and imports

[tach.toml](../tach.toml) enforces the package imports below. Register new modules when they ship.

| Module | Responsibility | Package imports |
| :--- | :--- | :--- |
| `schemas/` | `models.py` and `layered.py` own Pydantic contracts for data, topology, routing, handover, and reports. `config.py` resolves runtime settings. | None |
| `tools/` | `mvoik4d.py` and `vlm.py` load clips and extract IKGs. `perception.py` extracts RGBA mask and optical-flow cues. `router.py` provides heuristic and zero-shot VLM routing. `image_to_3d.py` lifts Hunyuan3D meshes. | `schemas` |
| `sim/` | `mujoco_builder.py` and `blender_builder.py` build legacy scenes. `decompose.py` bisects and decomposes meshes. `cavity.py` builds container walls. `topology_compiler.py` builds unified MuJoCo models with predeclared constraints and flex cages. `diagnostics.py` scores simulation. | `schemas` |
| `agent/` | `layer1.py`, `layer2.py`, and `layer3.py` own the coarse baseline, local escalation, and anomaly fallback. `topology.py` compiles routing decisions. `handover.py` proposes release states. `rollout.py` runs MuJoCo with OOD abstention and compliant-rigid fallback. The rollout records handover proposals alongside simulation results. | `schemas`, `sim`, `tools` |
| `eval/` | `metrics.py` scores the dual-axis baseline. `dual_track.py` scores supplied reconstruction and held-out forecast frames and formats reports. | `schemas`, `sim` |
| `train/` | MuJoCo SimTrans, discrete SFT export, validity-gated GRPO utilities, and flow-matching handover prediction. | `schemas` |
| `cli.py` | Dataset inspection, IKG extraction, legacy baselines, and v2 rollouts. | `schemas`, `tools`, `eval`, `agent` |
| `scripts/train_vlm_sft_grpo.py` | LoRA training for the discrete router. | `agent`, `schemas`, `sim`, `train` |
| `train_cli.py` | `gen-simtrans`, `build-sft`, and `train-flow`. | `train` |

## Layered v2 execution

- `run-layered-v2` writes JSON summaries of proxy-scene rollouts. `--router vlm` selects the zero-shot VLM router. The heuristic router is the default.
- `eval-dual-track` renders compiled MJCF at canonical `eval_0`–`eval_3` viewpoints with EGL. Track A scores frames sampled across the full clip. Track B routes on the first 80% and scores every held-out frame. For split cases the missing-child penalty counts the two expected children of a bisection.
- `eval-dual-track --no-render` skips visual scoring. If rendering fails, evaluation continues with physics metrics. The report marks unavailable scores with dashes and includes penetration, release velocity changes, and fixed-time impulse survival where available.
- Hunyuan3D pre-bisection and bidirectional SAM2 with metric depth are described in the [architecture proposal](../.agents/notes/proposed/architecture/2026-12-04-layered-topology-handover-dual-system.md).

## Cluster training

- `gen-simtrans --workers` controls MuJoCo generation processes.
- `train-flow --device auto` selects CUDA when available. `--hidden-dim`, `--num-layers`, `--steps`, `--batch-size`, `--lr`, and `--out-ckpt` configure training and checkpoint output.
- `scripts/train_vlm_sft_grpo.py --stage sft` takes `--sft` JSONL. `--stage grpo` takes `--manifest` and `--sft-adapter`. Both stages write LoRA adapters to `--out` and require Transformers and PEFT.
- The trainer consumes text dynamic cues. GRPO compares final MuJoCo body positions with a synthetic reference rollout using proxy volume IoU. `--dry-run` exercises SFT and GRPO updates on CPU with synthetic candidate groups.

## Runtime invariants

1. **Deterministic runtime activation**. GPU PyTorch, headless MuJoCo (`MUJOCO_GL=egl`), bundled Blender 4.2 (`tools/blender-4.2.9-linux-x64` plus `tools/syslibs`), and upstream Hunyuan3D-2 sources (`tools/Hunyuan3D-2`, shimmed for `transformers` v5) are activated through `source scripts/env.sh`. Never hardcode machine-local paths inside `src/real2sim_layered/`.
2. `schemas/config.py` resolves bindings from `.devcraft/profiles/` and loads environment and dotenv settings. [.config/devcraft.toml](../.config/devcraft.toml) (`[env]`) declares local resources. `ast-grep` bans scattered environment reads.
3. Validate external inputs (VLM outputs, dataset manifests, simulation parameters) once at module boundaries via Pydantic schemas. `ast-grep` bans silent `except ...: pass` swallowing.
4. Give each `# noqa`, `# pyright: ignore`, or `# shellcheck disable=` directive a concrete inline reason. Eliminate root causes before adding suppressions (`ruff` `RUF100` enforces zero stale suppressions).
5. Keep `.venv/`, datasets (`data/`), model caches (`cache/`), bundled binaries (`tools/`), temporary scratch (`tmp/`, `.agents/scratch/`), local env profiles (`.devcraft/`), and experiment runs (`outputs/`) outside git tracking.

## Exclusions and external harness gates

- **Blender embedded runtime**. `src/real2sim_layered/sim/blender_worker.py` executes inside Blender 4.2's embedded Python (`bpy`/`mathutils`), so `pyright`, `tach`, `vulture`, and `deptry` exclude it while `ruff` formats and lints it.
- The docs, Bash, and env-contract gates come from `StarryPurple/devcraft`. They are pinned at `225a191` in [.pre-commit-config.yaml](../.pre-commit-config.yaml). The [Makefile](../Makefile) uses `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/`. On offline clusters, stage that pinned checkout and export `DEVCRAFT_HOME`.
