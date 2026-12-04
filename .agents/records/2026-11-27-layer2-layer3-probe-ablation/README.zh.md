# 研究记录：2026-11-27-layer2-layer3-probe-ablation — 5 探针案例四路分层消融

Status: active

> 非权威阶段性实证记录。当前可运行管线与契约见 `docs/`。大体积原始产物（MJCF XML、渲染图、JSON 转储）位于 git 之外的 `outputs/ablation_probe_sim_proxy_v2/`。

## 溯源信息

- **开始日期**：2026-11-27
- **基准提交**：`ac401c7` + 交付轨迹 MuJoCo 评测、L2 地面锚定接触落地与输入视角轮廓护栏、L3 分量光流非刚性检测与拓扑分裂及预提交门控、MuJoCo 关键帧尺度渲染
- **外部产物存储**：`outputs/ablation_probe_sim_proxy_v2/{reports.json,reports.md}`（v1 修复前基线留存于本地 `outputs/ablation_probe_sim_proxy/`）
- **输入**：盲测 ROI 裁剪 `Qwen/Qwen3.5-4B` `InteractionGraph` JSON（`outputs/ikg_probe_qwen35_4b_roi/`）、`sim_proxy` 后端、6 关键帧、4 个标准 `eval_0..eval_3` 视角（`49.1 deg` FOV）
- **复现命令**：`python -m real2sim_layered.cli run-ablation --backend sim_proxy --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6 --out-dir outputs/ablation_probe_sim_proxy_v2`

## 运行结果与观察

### 5 跨机制探针案例汇总（v2，交付轨迹物理）

| 实验臂 | Mean IoU | Mean CosSim | Mean MaxPen (m) | Mean Float% | Mean TrackErr (m) | CF-OK 率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L1_only` | 0.128 | 0.209 | 0.1479 | 0.0% | 0.000 | 1/5 (20%) |
| `L1_global_phys` | 0.109 | 0.160 | 0.1256 | 0.0% | 0.401 | 1/5 (20%) |
| `L1_L2_local` | 0.116 | 0.214 | **0.0111** | 6.7% | 0.146 | **5/5 (100%)** |
| `L1_L2_L3_full` | 0.116 | **0.215** | **0.0111** | 10.8% | **0.132** | **5/5 (100%)** |

*（交付轨迹评测、地面锚定与 L3 预提交门控引入前的 v1 基线：`L1_L2_local` Mean IoU 为 `0.090`，`L1_L2_L3_full` 退化至 `0.084`；`L1_only` 与 `L1_global_phys` 共享相同第 0 帧物理指标 `0.1252 m`。）*

### 分案例结果（v2）

| 案例 | 机制 | 方法 | 模式 | IoU | PSNR | CosSim | MaxPen | Float% | TrackErr | CF-OK | 耗时(s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0004_brick_fall_1` | `rigid` | `L1_only` | `kinematic` | 0.135 | 8.5 | 0.200 | 0.1457 | 0.0% | 0.000 | no | 1.14 |
| `0004_brick_fall_1` | `rigid` | `L1_global_phys` | `physics_sim` | 0.097 | 8.0 | 0.136 | 0.0603 | 0.0% | 0.094 | no | 0.58 |
| `0004_brick_fall_1` | `rigid` | `L1_L2_local` | `physics_sim` | 0.106 | 8.4 | 0.167 | 0.0020 | 0.0% | 0.051 | yes | 2.13 |
| `0004_brick_fall_1` | `rigid` | `L1_L2_L3_full` | `physics_sim` | 0.106 | 8.4 | 0.167 | 0.0020 | 0.0% | 0.051 | yes | 1.79 |
| `0029_cups_uncover_object` | `occluded_kinematic` | `L1_only` | `kinematic` | 0.085 | 7.1 | 0.128 | 0.1340 | 0.0% | 0.000 | no | 0.91 |
| `0029_cups_uncover_object` | `occluded_kinematic` | `L1_global_phys` | `physics_sim` | 0.090 | 6.2 | 0.069 | 0.1340 | 0.0% | 0.409 | no | 0.56 |
| `0029_cups_uncover_object` | `occluded_kinematic` | `L1_L2_local` | `physics_sim` | 0.058 | 7.0 | 0.086 | 0.0130 | 33.3% | 0.232 | yes | 7.40 |
| `0029_cups_uncover_object` | `occluded_kinematic` | `L1_L2_L3_full` | `fallback_kinematic` | 0.060 | 6.9 | 0.092 | 0.0130 | 54.2% | 0.163 | yes | 3.52 |
| `0014_press_ball_1` | `deformable` | `L1_only` | `kinematic` | 0.056 | 8.3 | 0.122 | 0.1556 | 0.0% | 0.000 | no | 0.57 |
| `0014_press_ball_1` | `deformable` | `L1_global_phys` | `physics_sim` | 0.010 | 9.6 | 0.020 | 0.1434 | 0.0% | 0.531 | no | 0.54 |
| `0014_press_ball_1` | `deformable` | `L1_L2_local` | `physics_sim` | 0.075 | 8.6 | 0.166 | 0.0131 | 0.0% | 0.124 | yes | 2.23 |
| `0014_press_ball_1` | `deformable` | `L1_L2_L3_full` | `physics_sim` | 0.075 | 8.6 | 0.166 | 0.0131 | 0.0% | 0.124 | yes | 1.38 |
| `0000_cut_apple_1` | `topological_split` | `L1_only` | `kinematic` | 0.265 | 7.2 | 0.418 | 0.2830 | 0.0% | 0.000 | no | 0.61 |
| `0000_cut_apple_1` | `topological_split` | `L1_global_phys` | `physics_sim` | 0.245 | 7.9 | 0.363 | 0.2751 | 0.0% | 0.864 | no | 0.54 |
| `0000_cut_apple_1` | `topological_split` | `L1_L2_local` | `physics_sim` | 0.233 | 6.9 | 0.418 | 0.0113 | 0.0% | 0.204 | yes | 3.04 |
| `0000_cut_apple_1` | `topological_split` | `L1_L2_L3_full` | `physics_sim` | 0.233 | 6.9 | 0.418 | 0.0113 | 0.0% | 0.204 | yes | 2.22 |
| `0039_syringe_draw_eject_cola` | `multiphysics_ood` | `L1_only` | `kinematic` | 0.099 | 5.2 | 0.174 | 0.0212 | 0.0% | 0.000 | yes | 0.84 |
| `0039_syringe_draw_eject_cola` | `multiphysics_ood` | `L1_global_phys` | `physics_sim` | 0.102 | 4.9 | 0.210 | 0.0151 | 0.0% | 0.106 | yes | 0.55 |
| `0039_syringe_draw_eject_cola` | `multiphysics_ood` | `L1_L2_local` | `physics_sim` | 0.108 | 4.9 | 0.230 | 0.0163 | 0.0% | 0.117 | yes | 3.68 |
| `0039_syringe_draw_eject_cola` | `multiphysics_ood` | `L1_L2_L3_full` | `physics_sim` | 0.108 | 4.9 | 0.230 | 0.0163 | 0.0% | 0.117 | yes | 2.85 |

### 核心发现与遗留限制

- **交付轨迹诊断清晰区分 4 个实验臂**：基于实际交付关键帧及有限差分速度的评测消除了 v1 中 `L1_only == L1_global_phys` 的伪像（`TrackErr 0.000` vs `0.401 m`、`MaxPen 0.1479` vs `0.1256 m`），并修复运动刚体的悬空率误报（4/5 案例 `Float% 0.0%`）。
- **地面锚定 Layer-2（`E_phys`）在不坍塌视觉的前提下解决穿模**：平均 `MaxPen` 较 `L1_only` 下降 **92.5%**（`0.1479 -> 0.0111 m`），`TrackErr` 较 `L1_global_phys` 下降 **63.7%**（`0.401 -> 0.146 m`），`CF-OK` 从 **20% 升至 100%**，Mean IoU 从 v1 的 `0.090` 升至 **`0.116`**（超越 `L1_global_phys` `0.109` 且 Patch Cosine Sim 超越 `L1_only` `0.214` vs `0.209`）。在 `0014_press_ball_1` 上 `L1_L2_local` 将 IoU 提升至 `0.075`，而 `L1_global_phys` 坍塌至 `0.010`。
- **预提交门控 Layer-3（`R_anom`）确保非退化回退**：恢复 `0029_cups_uncover_object`（`IoU 0.058 -> 0.060`、`CosSim 0.086 -> 0.092`、`TrackErr 0.232 -> 0.163 m`），同时安全拒止会恶化轮廓或穿模的候选，达到最高 Patch Cosine Sim（`0.215`）与最低物理验证 `TrackErr`（`0.132 m`），保持 `100%` `CF-OK`。
- **下一阶段缺口（`image_to_3d_sim` 与全量 30 案例）**：粗几何基元仍是新视角 IoU（`0.06`–`0.23`）的主要瓶颈，且细微局部形变（`0014_press_ball_1`，`shape_cv=0.02`）需要更精细网格几何或更强 VLM 机制识别。

## 收尾条件

30 案例 `with_gt/` 消融与 `image_to_3d_sim` 对比完成后，将结论提炼至 `.agents/notes/concluded/experiment/YYYY-MM-DD-<slug>.md`，将第 3 行改为 `Status: concluded`，同步 `.zh.md`/`.i18n.yaml`，并以 `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh --seal` 封存。
