# real2sim-layered

Discontinuity-aware factorized Real2Sim agent reconstructing executable, perturbable 4D multi-object interactions from monocular video on **MVOIK-4D**. (中文版：[README.zh.md](README.zh.md))

> **Current state**: Two-plane orthogonal `FactorizedSceneIR` (`Entity -> Part`, engine-agnostic mechanics primitives), zero-default capability-checked `MuJoCoBackend` (textured visual meshes, CoACD convex hulls, pinned `<flexcomp>` continuum parts, hollow cavities, segmentation-backed RGBA EGL rendering), Stage 1–5 behavioral engine (`N1–N3`, `Phi_bridge`, `Delta_phys`, bounded `K`-round diagnostic refiner), `Hunyuan3D-2mini` + OpenAI-compatible VLM plugins, and full stage-by-stage MP4 video/contact-sheet export are operational.

## Quick start

1. Activate the local environment (PFS caches, `.venv`, bundled Blender 4.2, `syslibs`, `MUJOCO_GL=egl`) and verify hardware:

```sh
source scripts/env.sh
make check-env
```

2. Download `MVOIK-4D/with_gt` (resumable):

```sh
python scripts/download_mvoik4d.py --no-proxy --workers 24 --allow-patterns "with_gt/**"
```

3. Inspect the 5-case cross-regime probe set and validate an explicit pipeline profile:

```sh
python -m real2sim_layered.cli probe-inspect
python -m real2sim_layered.cli validate-profile --profile configs/profiles/smoke_cpu_mujoco.yaml
```

4. Reconstruct a scene end-to-end (exporting all intermediate perception/3D/IR/MJCF assets, multi-view MP4 videos, GT comparison video, and diagnostic contact sheet):

```sh
python -m real2sim_layered.cli reconstruct-case \
  --profile configs/profiles/smoke_cpu_mujoco.yaml \
  --case 0004_brick_fall_1 \
  --out-dir outputs/smoke_run
```

5. Run GPU mesh lifting + zero-shot `Qwen/Qwen3.5-27B` closed-loop dual-track evaluation (`Track A` 100% recon + `Track B` 80% prefix forecast):

```sh
python scripts/serve_vlm.py --model Qwen/Qwen3.5-27B --device cuda:0 --port 8000 --no-proxy
python -m real2sim_layered.cli eval-dual-track \
  --profile configs/profiles/hunyuan3d_qwen27b_mujoco.yaml \
  --probe --device cuda:1 --vlm-url http://127.0.0.1:8000/v1 \
  --out-dir outputs/qwen27b_hunyuan3d_probe
```

6. Run repository lint, `devcraft` docs/env gates, and tests:

```sh
make check
```

## Repository layout

```text
src/real2sim_layered/  Core package (schemas, tools, sim, agent, eval, cli)
configs/profiles/      Explicit zero-default pipeline profile YAMLs
scripts/               env.sh, check_env.py, download_mvoik4d.py, serve_vlm.py
tests/                 Automated pytest suite
docs/                  Documentation contract (AGENTS.md), bilingual architecture & theory (en + zh)
paper/                 Bilingual Typst working theory drafts (theory.typ, theory.zh.typ) & figures
.config/devcraft.toml  Unified devcraft [docs] + [env] repository contract
ROADMAP.md             Agreed near-term task board
basic_instruction.md   Original Chinese research topic brief
.agents/notes/         Durable decision and empirical conclusion notes
.agents/records/       Bounded empirical study records
```

## Key references

- [AGENTS.md](AGENTS.md): Standing rules and verification commands.
- [docs/architecture.md](docs/architecture.md) ([中文](docs/architecture.zh.md)): Module boundaries, invariants, and profile contracts.
- [docs/theory.md](docs/theory.md) ([中文](docs/theory.zh.md)): Working theoretical formulation and falsifiable hypotheses (Typst paper drafts: [paper/theory.typ](paper/theory.typ), [paper/theory.zh.typ](paper/theory.zh.typ)).
- [.config/devcraft.toml](.config/devcraft.toml): Shared documentation gate and local-resource contract.
- [ROADMAP.md](ROADMAP.md): Agreed near-term task board.
