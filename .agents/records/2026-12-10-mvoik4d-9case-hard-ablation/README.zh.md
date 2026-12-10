# 实验记录：2026-12-10-mvoik4d-9case-hard-ablation — MVOIK-4D 九例难样本有界空腔、双门 Worthiness 与 Wave 1B 感知消融

Status: concluded

> 非权威时态证据记录。当前已落地的架构与契约见 `docs/architecture.zh.md`。大体积原始产物（渲染 MP4 视频、网格、MuJoCo XML、感知 JSON 与日志）均保存在 git 之外的 `outputs/` 目录。

## 溯源信息

- **日期**：2026-12-10
- **提交版本**：`0f4afc2`（Run 10 基线）、`90126e0`（7 例 P0 核心消融）、`69e2276`（剩余 3 例 P0 补跑与全量 9 例 Wave 1B P1）
- **运行环境**：8× NVIDIA RPBZZZ6（96 GiB），`aihc` 作业 `r2s-layered-run9-all`（`job-5d5mlmkpez82`，队列 `PublicTrain-GPU`，总耗时 `42m10s`，12/12 worker 退出码 `0`），以及前期在 `rhos` 完成的 7 例 `--cache-only` 消融
- **配置与样本清单**：`configs/profiles/sota_sam2_moge2_hy3d2_qwen27b_mujoco.yaml`、`configs/experiments/p0_nine_case.yaml`（`MVOIK-4D/with_gt` 中 `n = 9` 难样本）
- **外部产物路径**：
  - Run 10 基线：`outputs/run_sota_r10/`
  - Run 11 P0（针对冻结 `outputs/shared_asset_cache/` 的 `--cache-only` 消融）：`outputs/run_sota_r11_p0/`
  - Run 11 P1（隔离缓存 `outputs/r11_p1_cache/` 下的全新感知与重建）：`outputs/run_sota_r11_p1/`
- **复现命令**：
  - P0（`--cache-only`）：`python -m real2sim_layered.cli reconstruct-case --profile configs/profiles/sota_sam2_moge2_hy3d2_qwen27b_mujoco.yaml --case <case_id> --out-dir outputs/run_sota_r11_p0 --asset-cache-dir outputs/shared_asset_cache --cache-only --max-frames 12 --render-frames 0 --skip-track-b --device cuda:0 --vlm-url http://127.0.0.1:8100/v1`
  - P1（Wave 1B 全新感知）：同上命令去掉 `--cache-only`，改为 `--out-dir outputs/run_sota_r11_p1 --asset-cache-dir outputs/r11_p1_cache`

## 运行与观测结果

### 九例定量对比（Run 10 vs. Run 11 P0 vs. Run 11 P1）

全部 18 次 Run 11 P0 与 P1 运行均保持 `ZERO_MAXGEOM_WARNINGS`，并以 `stage=committed_mixed_mode` 提交。

| 案例 | Input IoU (R10 / P0 / P1) | Recon IoU (R10 / P0 / P1) | 3D CD (R10 / P0 / P1) | 3D F@10% (R10 / P0 / P1) | Max Pen (R10 / P0 / P1) | 耗时 s (P0 / P1) | 实体数 (P0 → P1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0005_brick_fall_2` | 0.845 / 0.845 / 0.834 | 0.419 / 0.419 / 0.418 | 0.0425 / 0.0425 / **0.0356** | 93.7% / 93.7% / **95.6%** | 0.0716 / **0.0000** / **0.0000** | 172.1 / 268.2 | 2 → 2 |
| `0010_peel_pear_1` | 0.812 / 0.812 / **0.828** | 0.476 / 0.476 / 0.448 | 0.0414 / 0.0414 / 0.0495 | 94.2% / 94.2% / 90.0% | 0.0402 / **0.0000** / **0.0000** | 177.2 / 711.1 | 4 → 5 |
| `0014_press_ball_1` | 0.227 / 0.227 / **0.341** | 0.060 / 0.060 / 0.049 | 0.1801 / 0.1801 / **0.0782** | 33.6% / 33.6% / **67.1%** | 0.0000 / 0.0000 / 0.0000 | 187.3 / 685.2 | 1 → **2** |
| `0016_press_toy_1` | 0.443 / **0.701** / 0.414 | 0.135 / **0.547** / 0.344 | 0.1499 / **0.0300** / 0.0772 | 62.2% / **97.2%** / 69.4% | 0.0276 / **0.0000** / **0.0000** | 177.8 / 661.6 | 4 → 3 |
| `0017_press_toy_2` | 0.193 / 0.734 / **0.747** | 0.082 / 0.443 / **0.491** | 0.1408 / **0.0319** / 0.0354 | 42.0% / **96.5%** / **95.6%** | 0.0182 / **0.0000** / **0.0000** | 157.7 / 642.4 | 2 → 2 |
| `0019_press_plastic_bag_1` | 0.549 / 0.549 / **0.581** | 0.380 / 0.380 / 0.377 | 0.0582 / 0.0582 / 0.0660 | 80.8% / 80.8% / 79.5% | 0.0180 / **0.0000** / **0.0000** | **461.2** / 598.5 | 4 → 4 |
| `0023_shuffle_5` | 0.378 / 0.378 / 0.321 | 0.193 / 0.193 / 0.175 | — | — | 0.1468 / **0.0000** / **0.0000** | **293.7** / 896.5 | 2 → **4** |
| `0029_cups_uncover_object` | 0.687 / 0.724 / **0.743** | 0.433 / 0.436 / **0.440** | 0.0972 / **0.0971** / 0.1094 | 51.7% / 52.1% / **52.7%** | 0.8677 / **0.0000** / **0.0000** | **388.2** / 953.6 | 6 → 6 |
| `0031_cups_change_position` | 超时 / 0.437 / **0.514** | 超时 / **0.288** / 0.211 | 超时 / 0.1500 / **0.0973** | 超时 / 28.2% / **64.7%** | 超时 / 0.1193 / 0.4318 | **451.7** / 654.2 | 6 → 6 |

### 分组件受控效应与目视复检结论

- **有界中空容器雕刻与遥测提速**：`0029` 耗时由 `1034.5 s`（`pen=0.8677`）降至 `388.2 s`（`pen=0.0000`，提速 `2.66x`），全程零 `maxgeom` 告警；O(1) 运动学 `probe_distance` 与模型缓存 `StepDiagnosticSample` 内循环遥测将 `0031` 从 `>38 min` 卡死降至 `451.7 s`（`P0`），将 `0023` P0 耗时由 `543.8 s` 压回 `293.7 s`（与 Run 10 的 `292.5 s` 持平）。
- **支撑三态与双门 Worthiness（`P0`）**：禁止 `SupportState.UNKNOWN` 触发误判坠落惩罚，并以观测一致性硬门加 `recheck_committed_execution` 约束 `L3_AUTONOMOUS`，使 `0016` 的 `Recon IoU` 由 `0.135` 升至 `0.547`（`3D F@10% 62.2% -> 97.2%`），`0017` 由 `0.082` 升至 `0.443`（`3D F@10% 42.0% -> 96.5%`）。
- **异标签去重保护与候选准入（`P1`）**：`0014` 成功分离 `metal stick` 与 `wire spring ball`（`3D CD 0.1801 -> 0.0782`，`3D F@10% 33.6% -> 67.1%`）；`0023` 分离 `black mechanical gripper`、`stack of gold cards` 与 `single gold card`；候选准入在 `0005`（1）、`0023`（1）、`0031`（5）拦截单帧闪烁，在 `0029` 拦截共动边屑（`contact=0.86`）。
- **只读局部背景支撑证据（`P1`）**：`0017` 自动检出 `surface_z_m=0.081 m` 的抬升平台（`local_background_surface`，`conf=0.84`），将 `Recon IoU` 进一步提升至 `0.491`（较 Run 10 提升 `6.0x`）。
- **渲染网格目视暴露的残余失效模式**：
  1. `0016` P1 将 `entity_1`（`brown bread`）晋升为 `L3_AUTONOMOUS` 后在刀压下向侧方倾倒约 90°，由于质心偏移仍在 `pos_err_norm` 容差内且 `recheck_committed_execution` 尚未按 `rot_err_rad` 降级，`Recon IoU` 由 P0 的 `0.547` 回落至 `0.344`。
  2. `0023` P1 虽完成实体解耦，但牌堆裁剪受背景绿布渗色影响被生成较厚绿底方块，2D 掩码 IoU 略降（`0.378 -> 0.321`）。
  3. `0010`（`entity_3`）与 `0031`（杯间绿色 `discovered_object` 方块，导致 `pen=0.4318`）中仍有低边界接触比的孤立残余碎片通过准入。

## 结项与封存

结论已沉淀至 [.agents/notes/concluded/experiment/2026-12-10-mvoik4d-9case-p0-p1-ablation.zh.md](../../notes/concluded/experiment/2026-12-10-mvoik4d-9case-p0-p1-ablation.zh.md)。本研究通过 `check-docs.sh --seal` 就地封存。
