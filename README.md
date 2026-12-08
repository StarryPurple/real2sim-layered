# real2sim-layered

Layered common-sense Real2Sim agent with local physics escalation and anomaly fallback for reconstructing dynamic 4D multi-object interactions from monocular video on **MVOIK-4D**. (中文版：[README.zh.md](README.zh.md))

> **Project status**: MVOIK-4D `with_gt` loader, 5-case cross-regime probe set, delivered-trajectory MuJoCo+RGBA dual-axis evaluator, local `Qwen/Qwen3.5-4B` OpenAI-compatible VLM pipeline, and the full **Layer-1 → Layer-2 → Layer-3** pipeline across three geometry backends (`sim_proxy`, `procedural_blender`, and `image_to_3d_sim` using Hunyuan3D-2mini-turbo+CoACD at `HEAD`; the recorded `2026-11-27` 30-case / 360-run benchmark evaluated TripoSR+CoACD) are operational.

## Quick start

1. Activate the local environment (PFS caches, `.venv`, bundled Blender 4.2, `syslibs`, `MUJOCO_GL=egl`):

```sh
source scripts/env.sh
```

2. Verify PyTorch CUDA, headless MuJoCo EGL offscreen rendering, and headless Blender 4.2 rigid-body simulation:

```sh
make check-env
```

3. Download MVOIK-4D (`with_gt` first or full dataset, resumable):

```sh
python scripts/download_mvoik4d.py --no-proxy --workers 24 --allow-patterns "with_gt/**"
```

4. Inspect the 5-case cross-regime probe set and run the dual-axis smoke evaluation:

```sh
python -m real2sim_layered.cli probe-inspect
python -m real2sim_layered.cli eval-smoke --out outputs/eval_smoke_probe.json
```

5. Serve local `Qwen/Qwen3.5-4B` (OpenAI-compatible), extract `G_int`, and run the Layer-1 baseline or 4-way layering ablation:

```sh
python scripts/serve_vlm.py --model Qwen/Qwen3.5-4B --device cuda:2 --port 8000 --no-proxy
python -m real2sim_layered.cli extract-ikg --max-frames 6 --out-dir outputs/ikg_probe_qwen35_4b_roi
python -m real2sim_layered.cli run-layer1 --backend all --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6
python -m real2sim_layered.cli run-ablation --backend sim_proxy --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6
python -m real2sim_layered.cli run-ablation --backend image_to_3d_sim --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6
```

6. Run code quality, `devcraft` documentation/env gates, and test checks:

```sh
make check
```

### Layered v2

Run a proxy-scene rollout and inspect the full-video and prefix-only diagnostics. See the [architecture contract](docs/architecture.md#layered-v2-execution).

```sh
python -m real2sim_layered.cli run-layered-v2 --case 0004_brick_fall_1 --out outputs/layered-v2.json
python -m real2sim_layered.cli eval-dual-track --case 0004_brick_fall_1
```

## Repository layout

```text
src/real2sim_layered/  Core Python package
scripts/               env.sh, check_env.py, download_mvoik4d.py, serve_vlm.py
tests/                 Automated pytest suite
docs/                  Documentation contract (AGENTS.md), bilingual architecture & theory (en + zh)
.config/devcraft.toml  Unified devcraft [docs] + [env] repository contract
ROADMAP.md             Agreed near-term task board
basic_instruction.md   Original Chinese research topic brief
.agents/notes/         Durable decision and empirical conclusion notes
.agents/records/       Bounded empirical study records
```

## Key references

- [AGENTS.md](AGENTS.md): Standing rules and verification commands.
- [docs/architecture.md](docs/architecture.md) ([中文](docs/architecture.zh.md)): Module boundaries, invariants, and exclusions.
- [docs/theory.md](docs/theory.md) ([中文](docs/theory.zh.md)): Working formulation (research hypotheses and assumptions; not current implementation spec).
- [.config/devcraft.toml](.config/devcraft.toml): Shared documentation gate and local-resource contract for datasets, models, binaries, and secrets.
- [ROADMAP.md](ROADMAP.md): Agreed near-term task board.
- [basic_instruction.md](basic_instruction.md): Original topic description and reference links (HAT-4D, BVB, AHa-3D, L4GM, DreamScene4D).
