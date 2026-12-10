# Study: 2026-12-10-mvoik4d-9case-hard-ablation — Nine-Case MVOIK-4D Hard-Split Ablation of Bounded Cavity Carving, Dual-Gate Worthiness, and Wave 1B Perception

Status: concluded

> Non-authoritative temporal evidence record. Current shipped architecture and contracts live in `docs/architecture.md`. Large raw artifacts (rendered MP4 videos, meshes, MuJoCo XML, perception JSONs, and logs) remain outside git under `outputs/`.

## Provenance

- **Date**: 2026-12-10
- **Commits**: `0f4afc2` (Run 10 baseline), `90126e0` (P0 core on 7 cases), `69e2276` (P0 remaining 3 cases + full 9-case Wave 1B P1)
- **Execution environment**: 8× NVIDIA RPBZZZ6 (96 GiB) via `aihc` job `r2s-layered-run9-all` (`job-5d5mlmkpez82`, queue `PublicTrain-GPU`, wall time `42m10s`, 12/12 workers exit `0`) and prior 7-case `--cache-only` runs on `rhos`
- **Profile & case manifest**: `configs/profiles/sota_sam2_moge2_hy3d2_qwen27b_mujoco.yaml`, `configs/experiments/p0_nine_case.yaml` (`n = 9` hard cases from `MVOIK-4D/with_gt`)
- **External artifact stores**:
  - Run 10 baseline: `outputs/run_sota_r10/`
  - Run 11 P0 (`--cache-only` against frozen `outputs/shared_asset_cache/`): `outputs/run_sota_r11_p0/`
  - Run 11 P1 (fresh perception + lifting in isolated `outputs/r11_p1_cache/`): `outputs/run_sota_r11_p1/`
- **Reproduction commands**:
  - P0 (`--cache-only`): `python -m real2sim_layered.cli reconstruct-case --profile configs/profiles/sota_sam2_moge2_hy3d2_qwen27b_mujoco.yaml --case <case_id> --out-dir outputs/run_sota_r11_p0 --asset-cache-dir outputs/shared_asset_cache --cache-only --max-frames 12 --render-frames 0 --skip-track-b --device cuda:0 --vlm-url http://127.0.0.1:8100/v1`
  - P1 (fresh Wave 1B perception): identical command without `--cache-only`, targeting `--out-dir outputs/run_sota_r11_p1 --asset-cache-dir outputs/r11_p1_cache`

## Runs and observations

### Nine-case quantitative comparison (Run 10 vs. Run 11 P0 vs. Run 11 P1)

All 18 Run 11 P0 and P1 executions logged `ZERO_MAXGEOM_WARNINGS` and committed under `stage=committed_mixed_mode`.

| Case | Input IoU (R10 / P0 / P1) | Recon IoU (R10 / P0 / P1) | 3D CD (R10 / P0 / P1) | 3D F@10% (R10 / P0 / P1) | Max Pen (R10 / P0 / P1) | Wall s (P0 / P1) | Entities (P0 → P1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0005_brick_fall_2` | 0.845 / 0.845 / 0.834 | 0.419 / 0.419 / 0.418 | 0.0425 / 0.0425 / **0.0356** | 93.7% / 93.7% / **95.6%** | 0.0716 / **0.0000** / **0.0000** | 172.1 / 268.2 | 2 → 2 |
| `0010_peel_pear_1` | 0.812 / 0.812 / **0.828** | 0.476 / 0.476 / 0.448 | 0.0414 / 0.0414 / 0.0495 | 94.2% / 94.2% / 90.0% | 0.0402 / **0.0000** / **0.0000** | 177.2 / 711.1 | 4 → 5 |
| `0014_press_ball_1` | 0.227 / 0.227 / **0.341** | 0.060 / 0.060 / 0.049 | 0.1801 / 0.1801 / **0.0782** | 33.6% / 33.6% / **67.1%** | 0.0000 / 0.0000 / 0.0000 | 187.3 / 685.2 | 1 → **2** |
| `0016_press_toy_1` | 0.443 / **0.701** / 0.414 | 0.135 / **0.547** / 0.344 | 0.1499 / **0.0300** / 0.0772 | 62.2% / **97.2%** / 69.4% | 0.0276 / **0.0000** / **0.0000** | 177.8 / 661.6 | 4 → 3 |
| `0017_press_toy_2` | 0.193 / 0.734 / **0.747** | 0.082 / 0.443 / **0.491** | 0.1408 / **0.0319** / 0.0354 | 42.0% / **96.5%** / **95.6%** | 0.0182 / **0.0000** / **0.0000** | 157.7 / 642.4 | 2 → 2 |
| `0019_press_plastic_bag_1` | 0.549 / 0.549 / **0.581** | 0.380 / 0.380 / 0.377 | 0.0582 / 0.0582 / 0.0660 | 80.8% / 80.8% / 79.5% | 0.0180 / **0.0000** / **0.0000** | **461.2** / 598.5 | 4 → 4 |
| `0023_shuffle_5` | 0.378 / 0.378 / 0.321 | 0.193 / 0.193 / 0.175 | — | — | 0.1468 / **0.0000** / **0.0000** | **293.7** / 896.5 | 2 → **4** |
| `0029_cups_uncover_object` | 0.687 / 0.724 / **0.743** | 0.433 / 0.436 / **0.440** | 0.0972 / **0.0971** / 0.1094 | 51.7% / 52.1% / **52.7%** | 0.8677 / **0.0000** / **0.0000** | **388.2** / 953.6 | 6 → 6 |
| `0031_cups_change_position` | timeout / 0.437 / **0.514** | timeout / **0.288** / 0.211 | timeout / 0.1500 / **0.0973** | timeout / 28.2% / **64.7%** | timeout / 0.1193 / 0.4318 | **451.7** / 654.2 | 6 → 6 |

### Controlled component effects and visual audit findings

- **Bounded hollow-container carving & telemetry performance**: `0029` dropped from `1034.5 s` (`pen=0.8677`) to `388.2 s` (`pen=0.0000`, `2.66x` speedup) with `ZERO_MAXGEOM_WARNINGS`. O(1) kinematic `probe_distance` plus cached `StepDiagnosticSample` inner-loop telemetry reduced `0031` from a `>38 min` hang to `451.7 s` (`P0`) and `0023` P0 from `543.8 s` (pre-cache) to `293.7 s` (matching Run 10's `292.5 s`).
- **Tri-state support & dual-gate worthiness (`P0`)**: Preventing `SupportState.UNKNOWN` from triggering false free-fall penalties and gating `L3_AUTONOMOUS` with observation consistency + `recheck_committed_execution` raised `0016` from `Recon IoU 0.135 -> 0.547` (`3D F@10% 62.2% -> 97.2%`) and `0017` from `0.082 -> 0.443` (`3D F@10% 42.0% -> 96.5%`).
- **Distinct-label deduplication & candidate admission (`P1`)**: `0014` separated `metal stick` and `wire spring ball` (`3D CD 0.1801 -> 0.0782`, `3D F@10% 33.6% -> 67.1%`); `0023` separated `black mechanical gripper`, `stack of gold cards`, and `single gold card`; candidate admission rejected single-frame flashes in `0005` (1), `0023` (1), and `0031` (5) plus `co_moving_border_sliver` (`contact=0.86`) in `0029`.
- **Read-only local background support (`P1`)**: `0017` detected the raised support surface at `surface_z_m=0.081 m` (`local_background_surface`, `conf=0.84`), lifting `Recon IoU` further to `0.491` (`6.0x` over Run 10).
- **Remaining failure modes observed on rendered grids**:
  1. `0016` P1 promoted `entity_1` (`brown bread`) to `L3_AUTONOMOUS`; the toy tipped ~90° sideways under the knife while its center stayed within `pos_err_norm`, dropping `Recon IoU` from `0.547` (P0) to `0.344` (P1) because `recheck_committed_execution` did not downgrade on large `rot_err_rad`.
  2. `0023` P1 lifted the card stack crop with green-cloth bleed into a thick pad, lowering 2D mask IoU (`0.378 -> 0.321`) despite clean instance separation.
  3. Detached low-contact speckles still passed admission in `0010` (`entity_3`) and `0031` (`discovered_object` block causing `pen=0.4318`).

## Closure

Distilled into [.agents/notes/concluded/experiment/2026-12-10-mvoik4d-9case-p0-p1-ablation.md](../../notes/concluded/experiment/2026-12-10-mvoik4d-9case-p0-p1-ablation.md). This study is sealed in place via `check-docs.sh --seal`.
