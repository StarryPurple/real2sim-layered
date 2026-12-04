# 研究记录：2026-11-27-probe-vlm-ikg — 5 探针案例盲测 Qwen/Qwen3.5-4B IKG 提取

Status: active

> 非权威阶段性实证记录。当前可运行管线与契约见 `docs/`。大体积原始产物（JSON 转储与渲染图）位于 git 之外的 `outputs/`。

## 溯源信息

- **开始日期**：2026-11-27
- **基准提交**：`89dfb84` + MVOIK-4D 加载器 / VLM 客户端 / 双轴评测器
- **外部产物存储**：`outputs/eval_smoke_probe.json`、`outputs/ikg_probe_qwen35_4b_blind/`、`outputs/ikg_probe_qwen35_4b_roi/`
- **复现方式**：本地 PFS 工作区，可随时经 `python -m real2sim_layered.cli` 重新生成

## 运行结果与观察

| 日期 | 运行 ID | 配置 / 提交 | 观测结果 | 备注 / 局限 |
| :--- | :--- | :--- | :--- | :--- |
| 2026-11-27 | `eval_smoke_probe` | `smoke_oracle_check`，5 探针案例，4 视角（`160x120`），120 MuJoCo 步 | 5/5 有效；IoU `1.000`、PSNR `50.0 dB`、CosSim `1.000`、MaxPen `0.0024 m`、Float `0.8%`、CF-OK `yes` | 上界冒烟验证，确认加载器、RGBA 指标与 MuJoCo 诊断正常 |
| 2026-11-27 | `ikg_blind_fullframe` | `Qwen/Qwen3.5-4B`（`cuda:2`、bf16、`temperature=0`、`max_frames=6`、盲测 `clip_XXXX`、全帧 512px） | 5/5 首次即产出合法 Pydantic JSON（`9.8`–`15.8s`、`1799`–`2116` tok）；盲测机制命中 `1/5`（`0000_cut_apple_1`）；误判时置信度仍高达 `0.85`–`0.95` | 前景仅占全帧 2%–12%，压碎小物体细节（`0014_press_ball_1`、`0039_syringe_draw_eject_cola`） |
| 2026-11-27 | `ikg_blind_roi_crop` | 同上 + 联合 alpha 前景 ROI 裁剪（`pad_ratio=0.15`） | 5/5 合法 Pydantic JSON（`9.1`–`15.9s`、`1299`–`2524` tok，小前景样本省约 25% token）；盲测机制命中 `2/5`（`0000_cut_apple_1`、`0039_syringe_draw_eject_cola`）；`0029_cups_uncover_object` 检出 4/4 物体 | `0014_press_ball_1` 与 `0004_brick_fall_1` 上仍存在过自信（`conf=0.95`）机制误判，证实需要 Layer 2/3 运行时物理残差验证 |

## 收尾条件

本研究收尾或转向时，将结论提炼至 `.agents/notes/concluded/experiment/YYYY-MM-DD-<slug>.md`，将第 3 行改为 `Status: concluded`，同步 `.zh.md`/`.i18n.yaml`，并以 `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh --seal` 就地封存。
