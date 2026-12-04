# 研究记录：2026-11-27-full30-three-backend-ablation — MVOIK-4D 全量 30 案例三几何后端基准评测

Status: active

> 非权威阶段性实证记录。当前可运行管线与契约见 `docs/`。大体积原始产物（360 个渲染/仿真场景目录、TripoSR+CoACD 网格、PNG 图表、JSON 转储）位于 git 之外的 `outputs/`。

## 溯源信息

- **开始日期**：2026-11-27
- **基准提交**：`4636b41` + `extract-ikg --all-cases` 与惰性 `coacd` 导入修复（`tools/image_to_3d.py`）
- **数据集覆盖**：完整 `MVOIK-4D/with_gt/` 划分（`n = 30`：`topological_split=12`、`occluded_kinematic=8`、`deformable=6`、`rigid=2`、`multiphysics_ood=2`）
- **外部产物存储**：
  - 盲测 ROI 裁剪 `Qwen/Qwen3.5-4B` IKG（30/30）：`outputs/ikg_all30_qwen35_4b_roi/`
  - 30 案例四路消融 JSON/MD 报告：
    - `outputs/ablation_all30_sim_proxy/{reports.json,reports.md}`
    - `outputs/ablation_all30_procedural_blender/{reports.json,reports.md}`
    - `outputs/ablation_all30_image_to_3d_sim/{reports.json,reports.md}`
  - 论文级图表：`outputs/figures_all30/{fig1_all30_three_backends_ablation.png,fig2_h3_pareto_all30.png}`
- **复现命令**：
  - `python -m real2sim_layered.cli extract-ikg --all-cases --max-frames 6 --out-dir outputs/ikg_all30_qwen35_4b_roi`
  - `python -m real2sim_layered.cli run-ablation --backend sim_proxy --all-cases --ikg-dir outputs/ikg_all30_qwen35_4b_roi --max-frames 6 --out-dir outputs/ablation_all30_sim_proxy`
  - `python -m real2sim_layered.cli run-ablation --backend procedural_blender --all-cases --ikg-dir outputs/ikg_all30_qwen35_4b_roi --max-frames 6 --out-dir outputs/ablation_all30_procedural_blender`
  - `python -m real2sim_layered.cli run-ablation --backend image_to_3d_sim --all-cases --ikg-dir outputs/ikg_all30_qwen35_4b_roi --max-frames 6 --out-dir outputs/ablation_all30_image_to_3d_sim`

## 运行结果与观察

### 盲测 VLM（`Qwen/Qwen3.5-4B`）30 案例机制识别与过自信现象

使用匿名 `clip_XXXX` 提示词与前景 ROI 裁剪，`Qwen/Qwen3.5-4B` 产出 `30/30`（`100%`）模式合规的 `InteractionGraph` JSON（单条 `10.0`–`27.8 s`）：

| 机制 | 案例数（`n`） | 盲测准确率 | 平均置信度（正确 / 错误） |
| :--- | :---: | :---: | :---: |
| `topological_split` | 12 | 11/12 (91.7%) | — |
| `multiphysics_ood` | 2 | 2/2 (100.0%) | — |
| `rigid` | 2 | 1/2 (50.0%) | — |
| `deformable` | 6 | 1/6 (16.7%) | — |
| `occluded_kinematic` | 8 | 0/8 (0.0%) | — |
| **总计** | **30** | **15/30 (50.0%)** | **0.95 / 0.95** |

正确与误判样本上的置信度完全相同（`0.95`），证实小 VLM 先验未经校准，必须依赖独立于 VLM 的运行时升级触发器与预提交门控。

### 全量 30 案例汇总结果（3 几何后端 × 4 分层实验臂，共 360 次运行）

| 后端（`B_asset`） | 实验臂 | Mean IoU | Mean PSNR (dB) | Mean CosSim | Mean MaxPen (m) | Mean Float% | Mean TrackErr (m) | CF-OK | L3 触发 | 平均耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sim_proxy` | `L1_only` | 0.129 ± 0.077 | 7.47 | 0.221 | 0.2085 | 5.7% | 0.000 | 6.7% | 0/30 | 0.50 |
| `sim_proxy` | `L1_global_phys` | 0.083 ± 0.078 | 7.58 | 0.143 | 0.1789 | 0.0% | 0.841 | 6.7% | 0/30 | 0.33 |
| `sim_proxy` | `L1_L2_local` | **0.132 ± 0.075** | 7.38 | **0.235** | 0.0469 | 14.4% | 0.200 | **100.0%** | 0/30 | 2.24 |
| `sim_proxy` | `L1_L2_L3_full` | 0.128 ± 0.069 | 7.34 | 0.231 | **0.0307** | 17.1% | **0.190** | 96.7% | 7/30 | 1.50 |
| `procedural_blender` | `L1_only` | 0.127 ± 0.079 | 6.66 | 0.197 | 0.2085 | 5.7% | 0.000 | 6.7% | 0/30 | 1.36 |
| `procedural_blender` | `L1_global_phys` | 0.082 ± 0.080 | 6.88 | 0.137 | 0.1789 | 0.0% | 0.841 | 6.7% | 0/30 | 1.27 |
| `procedural_blender` | `L1_L2_local` | **0.134 ± 0.079** | 6.60 | **0.219** | 0.0469 | 14.4% | 0.200 | **100.0%** | 0/30 | 3.17 |
| `procedural_blender` | `L1_L2_L3_full` | 0.129 ± 0.072 | 6.56 | 0.214 | **0.0307** | 17.1% | **0.190** | 96.7% | 7/30 | 2.41 |
| `image_to_3d_sim` | `L1_only` | 0.069 ± 0.041 | 9.23 | 0.149 | 0.1216 | 9.5% | 0.000 | 16.7% | 0/30 | 15.82 |
| `image_to_3d_sim` | `L1_global_phys` | 0.054 ± 0.043 | 9.23 | 0.122 | 0.0936 | 0.0% | 0.248 | 16.7% | 0/30 | 0.40 |
| `image_to_3d_sim` | `L1_L2_local` | **0.073 ± 0.047** | 9.25 | **0.157** | 0.0184 | 19.5% | 0.154 | **100.0%** | 0/30 | 2.02 |
| `image_to_3d_sim` | `L1_L2_L3_full` | 0.064 ± 0.045 | **9.33** | 0.138 | **0.0147** | 27.5% | **0.116** | **100.0%** | 16/30 | 1.39 |

### 配对 Wilcoxon 符号秩显著性检验（`n = 30`）

| 后端 | `MaxPen (L2 < L1)` | `MaxPen (L2 < Global)` | `TrackErr (L2 < Global)` | `IoU (L2 > Global)` | `MaxPen` 降幅（L3 vs L1） | `TrackErr` 降幅（L3 vs Global） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sim_proxy` | `p = 1.30e-08` | `p = 1.64e-07` | `p = 9.31e-09` | `p = 7.98e-04` | **-85.3%** | **-77.4%** |
| `procedural_blender` | `p = 1.30e-08` | `p = 1.64e-07` | `p = 9.31e-09` | `p = 4.18e-04` | **-85.3%** | **-77.4%** |
| `image_to_3d_sim` | `p = 1.86e-09` | `p = 1.02e-07` | `p = 1.40e-05` | `p = 2.38e-03` | **-87.9%** | **-53.3%** |

### 分机制细项（`sim_proxy` vs `image_to_3d_sim`）

| 机制（`n`） | 后端 | `L1_only` (IoU / Pen / CF) | `L1_global_phys` (IoU / Pen / CF) | `L1_L2_local` (IoU / Pen / CF) | `L1_L2_L3_full` (IoU / Pen / CF) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `rigid` (2) | `sim_proxy` | 0.172 / 0.162 / 0% | 0.131 / 0.119 / 0% | 0.137 / 0.008 / 100% | 0.137 / 0.008 / 100% |
| `occluded_kinematic` (8) | `sim_proxy` | 0.132 / 0.202 / 0% | 0.097 / 0.168 / 0% | 0.123 / 0.094 / 100% | 0.117 / 0.055 / 88% |
| `deformable` (6) | `sim_proxy` | 0.177 / 0.188 / 0% | 0.130 / 0.146 / 0% | 0.179 / 0.078 / 100% | 0.166 / 0.049 / 100% |
| `topological_split` (12) | `sim_proxy` | 0.108 / 0.263 / 0% | 0.045 / 0.240 / 0% | 0.126 / 0.012 / 100% | 0.126 / 0.012 / 100% |
| `multiphysics_ood` (2) | `sim_proxy` | 0.050 / 0.015 / 100% | 0.059 / 0.012 / 100% | 0.056 / 0.011 / 100% | 0.056 / 0.011 / 100% |
| `rigid` (2) | `image_to_3d_sim` | 0.086 / 0.110 / 0% | 0.092 / 0.090 / 0% | 0.085 / 0.011 / 100% | 0.064 / 0.008 / 100% |
| `occluded_kinematic` (8) | `image_to_3d_sim` | 0.087 / 0.102 / 25% | 0.077 / 0.076 / 25% | 0.089 / 0.015 / 100% | 0.073 / 0.013 / 100% |
| `deformable` (6) | `image_to_3d_sim` | 0.078 / 0.134 / 17% | 0.053 / 0.086 / 17% | 0.085 / 0.025 / 100% | 0.088 / 0.024 / 100% |
| `topological_split` (12) | `image_to_3d_sim` | 0.060 / 0.148 / 0% | 0.037 / 0.123 / 0% | 0.064 / 0.021 / 100% | 0.055 / 0.013 / 100% |
| `multiphysics_ood` (2) | `image_to_3d_sim` | 0.014 / 0.016 / 100% | 0.028 / 0.013 / 100% | 0.012 / 0.007 / 100% | 0.012 / 0.007 / 100% |

### H2 反馈模态消融（`sim_proxy`，`n = 30`，含反事实预提交门控）

在 Layer-3 预提交门控（`agent/layer3.py`）加入 `counterfactual_survival` 保持检查后，`dual_axis`（`L1_L2_L3_full`）达到 `100.0%`（`30/30`）`CF-OK`（`outputs/ablation_all30_feedback_h2/reports.json`、`scripts/run_feedback_ablation.py`）：

| 反馈模态 | Mean IoU | Mean PSNR (dB) | Mean CosSim | Mean MaxPen (m) | Mean TrackErr (m) | CF-OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `visual_only` | 0.1535 | 7.57 | 0.2600 | 0.2328 | 0.0540 | 3.3% (1/30) |
| `physics_only` | 0.1309 | 7.32 | 0.2321 | **0.0221** | 0.2363 | 96.7% (29/30) |
| `dual_axis` (Ours) | 0.1280 | 7.34 | 0.2312 | **0.0298** (`-87.2%`, `p=1.86e-09`) | **0.1883** (`-20.3%`) | **100.0% (30/30)** |

### 核心发现（全量 `n = 30` 下的 H1 + H2 + H3）

- **`H1`（局部物理 vs 全局物理）**：在三类后端上，`L1_global_phys` 均显著损伤视觉 IoU（`-22.5%` 至 `-35.7%`），且 `83%`–`93%` 场景未通过反事实校验；`L1_L2_local` 将 `CF-OK` 提升至 **`100%`（`30/30`）**，同时在 Mean IoU 与 Patch Cosine Sim 上全面优于 `L1_only`（相对全局物理 `p <= 2.38e-03`，穿模 `p <= 1.86e-09`）。
- **`H2`（失败感知 Layer-3 回退）**：Layer-3 在 30 案例中激活全部三类回退模式（`sim_proxy`/`procedural_blender` 触发 `7/30`，`image_to_3d_sim` 触发 `16/30`），将残余穿模再降 **20%–35%**（`0.0469 -> 0.0307 m` 与 `0.0184 -> 0.0147 m`）并降低轨迹漂移（`0.200 -> 0.190 m` 与 `0.154 -> 0.116 m`）。边缘案例 `0021_shuffle_2`（`sim_proxy`）暴露输入视角与多视角门控差异，推动在 Layer-3 预提交门控中加入 `counterfactual_survival` 校验。
- **`H3`（三后端帕累托前沿）**：`sim_proxy`（`IoU 0.132`、`CosSim 0.235`、`0.50 s` L1）与 `procedural_blender`（`IoU 0.134`、可编辑 `.blend`、`1.36 s` L1）在抗遮挡轮廓覆盖与速度上领先；`image_to_3d_sim`（TripoSR + CoACD）在前景外观保真度（**`PSNR 9.33 dB`**）、凸包接触紧密度（**`MaxPen 0.0147 m`**）与物理验证轨迹误差（**`TrackErr 0.116 m`**）上领先且保持 `100%` `CF-OK`。

## 收尾条件

论文起草启动时（完成可选反馈模态消融与大 VLM 缩放检查后），将最终结论提炼至 `.agents/notes/concluded/experiment/YYYY-MM-DD-full30-mvoik4d-benchmark.md`，将第 3 行改为 `Status: concluded`，同步 `.zh.md`/`.i18n.yaml`，并以 `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh --seal` 封存。
