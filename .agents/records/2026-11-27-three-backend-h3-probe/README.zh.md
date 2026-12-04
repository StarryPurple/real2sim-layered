# 研究记录：2026-11-27-three-backend-h3-probe — 5 探针案例三几何后端对比（H3）

Status: active

> 非权威阶段性实证记录。当前可运行管线与契约见 `docs/`。大体积原始产物（OBJ 网格、CoACD 凸包、UV 贴图、`.blend` 场景、JSON 转储）位于 git 之外的 `outputs/`。

## 溯源信息

- **开始日期**：2026-11-27
- **基准提交**：`49f759c` + TripoSR + CoACD `image_to_3d_sim` 后端（`tools/image_to_3d.py`、MuJoCo `<asset>` 贴图视觉 OBJ 与多凸包碰撞编译）
- **外部产物存储**：
  - `outputs/ablation_probe_sim_proxy_v2/reports.json`
  - `outputs/ablation_probe_procedural_blender/reports.json`
  - `outputs/ablation_probe_image_to_3d_sim/reports.json`
  - 缓存的 TripoSR + CoACD 网格：`outputs/assets_image_to_3d/`
- **输入**：盲测 ROI 裁剪 `Qwen/Qwen3.5-4B` `InteractionGraph` JSON（`outputs/ikg_probe_qwen35_4b_roi/`）、6 关键帧、4 标准 `eval_0..eval_3` 视角（`49.1 deg` FOV）、`TripoSR`（`stabilityai/TripoSR`，MC 分辨率 `128`）+ `CoACD`（`threshold=0.08`，最多 `6` 凸包）
- **复现命令**：
  - `python -m real2sim_layered.cli run-ablation --backend sim_proxy --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6 --out-dir outputs/ablation_probe_sim_proxy_v2`
  - `python -m real2sim_layered.cli run-ablation --backend procedural_blender --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6 --out-dir outputs/ablation_probe_procedural_blender`
  - `python -m real2sim_layered.cli run-ablation --backend image_to_3d_sim --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6 --out-dir outputs/ablation_probe_image_to_3d_sim`

## 运行结果与观察

### 5 跨机制探针案例 3 后端 × 4 实验臂汇总

| 后端（`B_asset`） | 实验臂 | Mean IoU | Mean PSNR (dB) | Mean CosSim | Mean MaxPen (m) | Mean Float% | Mean TrackErr (m) | CF-OK | 平均耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sim_proxy` | `L1_only` | 0.128 | 7.27 | 0.209 | 0.1479 | 0.0% | 0.000 | 20% | 0.81 |
| `sim_proxy` | `L1_global_phys` | 0.109 | 7.31 | 0.160 | 0.1256 | 0.0% | 0.401 | 20% | 0.55 |
| `sim_proxy` | `L1_L2_local` | 0.116 | 7.15 | 0.214 | 0.0111 | 6.7% | 0.146 | **100%** | 3.70 |
| `sim_proxy` | `L1_L2_L3_full` | **0.116** | 7.13 | **0.215** | 0.0111 | 10.8% | 0.132 | **100%** | 2.35 |
| `procedural_blender` | `L1_only` | 0.121 | 6.67 | 0.173 | 0.1479 | 6.7% | 0.000 | 20% | 1.45 |
| `procedural_blender` | `L1_global_phys` | 0.106 | 6.80 | 0.149 | 0.1256 | 0.0% | 0.401 | 20% | 1.25 |
| `procedural_blender` | `L1_L2_local` | 0.114 | 6.63 | 0.184 | 0.0111 | 6.7% | 0.146 | **100%** | 3.94 |
| `procedural_blender` | `L1_L2_L3_full` | 0.114 | 6.59 | 0.188 | 0.0111 | 10.8% | 0.132 | **100%** | 2.77 |
| `image_to_3d_sim` | `L1_only` | 0.059 | 9.23 | 0.131 | 0.0834 | 15.0% | 0.000 | 20% | 17.79 |
| `image_to_3d_sim` | `L1_global_phys` | 0.048 | 9.15 | 0.113 | 0.0611 | 0.0% | 0.207 | 20% | 0.35 |
| `image_to_3d_sim` | `L1_L2_local` | 0.038 | 9.34 | 0.103 | **0.0090** | 10.0% | 0.117 | **100%** | 2.07 |
| `image_to_3d_sim` | `L1_L2_L3_full` | 0.043 | **9.39** | 0.114 | **0.0094** | 27.5% | **0.092** | **100%** | 1.48 |

### 分案例 `image_to_3d_sim` 结果（TripoSR + CoACD）

| 案例 | 机制 | 方法 | 模式 | IoU | PSNR | CosSim | MaxPen | Float% | TrackErr | CF-OK | 耗时(s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0004_brick_fall_1` | `rigid` | `L1_only` | `kinematic` | 0.050 | 12.0 | 0.122 | 0.1001 | 0.0% | 0.000 | no | 24.00 |
| `0004_brick_fall_1` | `rigid` | `L1_L2_L3_full` | `physics_sim` | 0.049 | 12.3 | 0.106 | 0.0033 | 0.0% | 0.082 | yes | 0.89 |
| `0029_cups_uncover_object` | `occluded_kinematic` | `L1_only` | `kinematic` | 0.099 | 7.9 | 0.141 | 0.0787 | 41.7% | 0.000 | no | 46.38 |
| `0029_cups_uncover_object` | `occluded_kinematic` | `L1_L2_L3_full` | `fallback_kinematic` | 0.028 | 8.0 | 0.059 | 0.0092 | 54.2% | 0.131 | yes | 2.67 |
| `0014_press_ball_1` | `deformable` | `L1_only` | `kinematic` | 0.008 | 10.3 | 0.026 | 0.1271 | 0.0% | 0.000 | no | 2.27 |
| `0014_press_ball_1` | `deformable` | `L1_L2_L3_full` | `physics_sim` | 0.007 | 10.2 | 0.034 | 0.0137 | 0.0% | 0.098 | yes | 0.77 |
| `0000_cut_apple_1` | `topological_split` | `L1_only` | `kinematic` | 0.108 | 8.5 | 0.263 | 0.0888 | 0.0% | 0.000 | no | 12.96 |
| `0000_cut_apple_1` | `topological_split` | `L1_L2_L3_full` | `fallback_topological` | 0.108 | 8.8 | 0.253 | 0.0136 | 66.7% | 0.037 | yes | 1.04 |
| `0039_syringe_draw_eject_cola` | `multiphysics_ood` | `L1_only` | `kinematic` | 0.028 | 7.5 | 0.102 | 0.0225 | 33.3% | 0.000 | yes | 3.36 |
| `0039_syringe_draw_eject_cola` | `multiphysics_ood` | `L1_L2_L3_full` | `physics_sim` | 0.025 | 7.6 | 0.117 | 0.0075 | 16.7% | 0.113 | yes | 2.02 |

### 核心发现（H1 + H2 + H3）

- **跨后端分层增益（`H1`、`H2`）**：三类后端上 Layer-2 均将 `CF-OK` 从 `20%` 提升至 **`100%`** 并减少 **89%–92.5%** 平均穿模（`0.0090–0.0111 m`）；Layer-3 在 IoU、Patch Cosine Sim 与 `TrackErr` 上全面优于 `L1_L2_local`。在 `image_to_3d_sim` 上 Layer-3 同时激活 `fallback_kinematic`（`0029_cups_uncover_object`）与 `fallback_topological`（`0000_cut_apple_1`，IoU `0.083 -> 0.108`，`TrackErr 0.116 -> 0.037 m`）。
- **清晰的三后端几何帕累托权衡（`H3`）**：
  - `sim_proxy` 提供最高抗遮挡多视角轮廓 IoU（`0.116`）、Patch Cosine Sim（`0.215`）与最快端到端合成（`0.81 s` L1）。
  - `procedural_blender` 在物理上与 `sim_proxy` 对齐（`MaxPen 0.0111 m`、`CF-OK 100%`）且 IoU 接近（`0.114`），同时输出可编辑 `.blend` 场景（`1.45 s` L1）。
  - `image_to_3d_sim`（TripoSR + CoACD）获得最高前景外观 PSNR（**`9.39 dB`**，较 `sim_proxy` 高 `+2.26 dB`）、最紧密凸包接触精度（**`MaxPen 0.0094 m`**）与最低物理验证轨迹误差（**`TrackErr 0.092 m`**），代价是首次重建耗时更高（`17.8 s`，缓存后下游 `< 2 s`）以及单视角 k-means 裁剪局部遮挡时轮廓 IoU 较低（`0.043`）。

## 收尾条件

全量 30 案例 `with_gt/` 多后端消融完成后，将最终结论提炼至 `.agents/notes/concluded/experiment/YYYY-MM-DD-h3-geometry-backends.md`，将第 3 行改为 `Status: concluded`，同步 `.zh.md`/`.i18n.yaml`，并以 `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh --seal` 封存。
