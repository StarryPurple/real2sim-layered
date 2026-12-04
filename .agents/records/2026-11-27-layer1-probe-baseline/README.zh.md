# 研究记录：2026-11-27-layer1-probe-baseline — 5 探针案例 Layer-1 粗粒度 Real2Sim 基线

Status: active

> 非权威阶段性实证记录。当前可运行管线与契约见 `docs/`。大体积原始产物（`.blend` 文件、MJCF XML、渲染 PNG）位于 git 之外的 `outputs/layer1_probe/`。

## 溯源信息

- **开始日期**：2026-11-27
- **基准提交**：`63e1000` + Layer-1 合成器（`sim_proxy` 与 `procedural_blender`）
- **外部产物存储**：`outputs/layer1_probe/reports.json`、`outputs/layer1_probe/{sim_proxy,procedural_blender}/<case_id>/{scene_spec.json,scene.xml,build_scene.py,scene.blend}`
- **输入**：`outputs/ikg_probe_qwen35_4b_roi/` 中盲测 ROI 裁剪的 `Qwen/Qwen3.5-4B` `InteractionGraph` JSON
- **复现命令**：`python -m real2sim_layered.cli run-layer1 --backend both --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6 --out-dir outputs/layer1_probe`

## 运行结果与观察

| 案例 | 机制 | 方法 | IoU | PSNR (dB) | CosSim | 稳定 | MaxPen (m) | Float% | CF-OK |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0004_brick_fall_1` | `rigid` | `L1_sim_proxy` | 0.152 | 8.2 | 0.257 | yes | 0.0548 | 1.0% | no |
| `0004_brick_fall_1` | `rigid` | `L1_procedural_blender` | 0.144 | 7.6 | 0.203 | yes | 0.0548 | 1.0% | no |
| `0029_cups_uncover_object` | `occluded_kinematic` | `L1_sim_proxy` | 0.095 | 6.7 | 0.190 | yes | 0.1077 | 0.0% | no |
| `0029_cups_uncover_object` | `occluded_kinematic` | `L1_procedural_blender` | 0.096 | 6.4 | 0.159 | yes | 0.1077 | 0.0% | no |
| `0014_press_ball_1` | `deformable` | `L1_sim_proxy` | 0.045 | 8.3 | 0.116 | yes | 0.0233 | 0.0% | yes |
| `0014_press_ball_1` | `deformable` | `L1_procedural_blender` | 0.044 | 6.9 | 0.103 | yes | 0.0233 | 0.0% | yes |
| `0000_cut_apple_1` | `topological_split` | `L1_sim_proxy` | 0.276 | 6.9 | 0.412 | yes | 0.0311 | 0.0% | yes |
| `0000_cut_apple_1` | `topological_split` | `L1_procedural_blender` | 0.271 | 7.3 | 0.374 | yes | 0.0311 | 0.0% | yes |
| `0039_syringe_draw_eject_cola` | `multiphysics_ood` | `L1_sim_proxy` | 0.111 | 4.8 | 0.236 | yes | 0.0064 | 0.5% | yes |
| `0039_syringe_draw_eject_cola` | `multiphysics_ood` | `L1_procedural_blender` | 0.098 | 5.3 | 0.202 | yes | 0.0064 | 0.5% | yes |

### 核心基线观察

- **刚体与多物体场景存在严重 L1 物理违背**：`0004_brick_fall_1`（`MaxPen=0.0548 m`）与 `0029_cups_uncover_object`（4 个重叠体 `MaxPen=0.1077 m`）均未通过反事实扰动存活检查（`CF-OK=no`），为 Layer-2 局部物理升级（`E_phys`）给出明确量化目标。
- **双后端一致性**：`sim_proxy`（MuJoCo EGL）与 `procedural_blender`（无头 Blender 4.2 Cycles + `.blend`）在全部 5 个案例上轮廓高度一致（`IoU` 差值 `<= 0.013`），同时暴露粗几何基元在细长/曲面物体（`0014_press_ball_1`、`0039_syringe_draw_eject_cola`）上的外观与几何上限。

## 收尾条件

Layer-1 基线对比（含 `image_to_3d_sim`）完成后，将结论提炼至 `.agents/notes/concluded/experiment/YYYY-MM-DD-<slug>.md`，将第 3 行改为 `Status: concluded`，同步 `.zh.md`/`.i18n.yaml`，并以 `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh --seal` 就地封存。
