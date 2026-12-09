# 架构契约

核心 Python 包位于 `src/real2sim_layered/`。常驻命令见 [AGENTS.md](../AGENTS.md)，演进中的数学理论架构见 [docs/theory.zh.md](theory.zh.md) 与 [paper/theory.zh.typ](../paper/theory.zh.typ)。

## 模块归属与依赖边界

[tach.toml](../tach.toml) 以 `exact = true` 强约束包内依赖；新增或变更模块导入关系时需同步更新。

| 模块 | 职责 | 包内依赖 |
| :--- | :--- | :--- |
| `schemas/` | `models.py` 定义数据集、相机、感知轨迹与视觉指标契约；`ir.py` 定义双平面正交 `FactorizedSceneIR` 与引擎无关力学原语；`pipeline.py` 定义能力声明、`ArtifactManifest`、`PipelineProfile` 与插件协议；`config.py` 解析 `.config/devcraft.toml [env]` 与 `.devcraft/profiles/` 本地绑定。 | 无 |
| `tools/` | `mvoik4d.py` 加载 MVOIK-4D 样本、匿名化案例标识并执行严格因果前缀截断；`trackers.py` 与 `sam2_tracker.py` 提取 RGBA 实例轨迹与目标裁剪图（`alpha_cc`、`grounded_sam2`）；`depth_moge.py` 与 `geometry.py` 估计度量深度与相机俯仰（`canonical_floor`、`moge2_metric`）、重建带纹理 3D 网格与 CoACD 碰撞体（`procedural_proxy`、`hunyuan3d_2`、`hunyuan3d_2_full`、`sam3d_objects`）并构建部件图（`passthrough`、`partfield`）；`vlm.py` 与 `reasoners.py` 执行启发式或 OpenAI 兼容 VLM 推理与诊断修订。 | `schemas` |
| `sim/` | `registry.py` 强制零默认后端显式注册与能力核验；`backends/mujoco.py` 将 `FactorizedSceneIR` 原语降阶编译为 MJCF（纹理视觉网格 + CoACD 碰撞凸包、`<flexcomp>` 柔性体与边界固结锚点、空腔壳体、PCHIP 平滑运动学轨迹、运行时约束开关、状态回写、分割掩码 RGBA EGL 渲染与四通道正交调试渲染）；`cavity.py`、`decompose.py`、`_mujoco.py` 与 `diagnostics.py` 提供空腔构建、网格剖分/凸分解、状态快照与物理诊断。 | `schemas` |
| `agent/` | `preflight.py` 加载 YAML 配置并执行三态（`PASS`/`WARN_SHIFT`/`BLOCK`）接线与 `artifact_manifest.json` 门禁；`ray_contact.py` 仅在牛顿动力学证据触发下通过 MuJoCo 有符号距离执行严格沿针孔射线的非穿插（`d >= 0`）深度消歧；`worthiness.py` 执行 `N1–N3` 资格与 `Delta_phys` 裁决；`handover.py` 执行可观测度加权 `Phi_bridge`、`omega x r` 去尖峰与事务式净空注入；`refiner.py` 执行有界 `K` 轮诊断修订；`orchestrator.py` 编排 Stage 1–5 闭环。 | `schemas`、`sim` |
| `eval/` | `metrics.py` 评估多视角 RGBA 轮廓与外观指标；`dual_track.py` 计算 Track A（`100%` 重建）与 Track B（`80%` 前缀续演及尾帧破坏不变性校验）；`artifacts.py` 导出全链路分阶段资产（`01_perception` 至 `05_renders_and_videos`）、H.264 MP4 视频、`eval_0` 与标定 `input` 并排对比视频、2x2 正交分解调试分屏视频、时序中值实拍背景合成视频及诊断联系表。 | `schemas` |
| `cli.py` | 配置驱动入口（`probe-inspect`、`validate-profile`、`reconstruct-case`、`eval-dual-track`）、无泄漏 `--asset-cache-dir` 资产缓存复用及 `--baseline-mode` 基线消融（`always_rigid`、`always_l1`、`no_cavity`、`no_refiner`）。 | `schemas`、`tools`、`sim`、`eval`、`agent` |

## 管线配置与零默认启动门禁

- 每次运行显式指定 `configs/profiles/` 下的 YAML 配置（`smoke_cpu_mujoco.yaml`、`hunyuan3d_qwen27b_mujoco.yaml`、`hunyuan3d_moge_partfield_mujoco.yaml`、`sam3d_partfield_mujoco.yaml`），必须显式声明各工具槽位与非空 `physics_backend`。
- 当 `physics_backend` 未注册、`asset_lifter.provides_scene_pose=False` 却缺少 `depth_camera`，或检查点 `artifact_manifest.json` 与 `IR_SCHEMA_VERSION`、`axes_taxonomy_digest()`、Prompt 摘要或 `hard_requires` 冲突时，`run_preflight_checks` 阻断启动（`BLOCK`）；仅当 `allow_plugin_shift=true` 时跨插件漂移降级为 `WARN_SHIFT`。
- `reconstruct-case` 将全链路中间与结果资产写入 `<out-dir>/<case_id>/`：`01_perception/`、`02_assets_3d/`、`03_factorized_ir/`、`04_simulation/`（含编译后的 `scene.xml`）与 `05_renders_and_videos/`（各视角 `.mp4`、`comparison_gt_vs_recon.mp4`、`comparison_input_gt_vs_recon.mp4`、`debug_orthogonal_axes.mp4`、可选 `input_on_real_bg.mp4`、`contact_sheet.png`、`report.json` 与 `report.md`）。

## 运行时不变式

1. **确定性环境激活**：GPU PyTorch、无头 MuJoCo（`MUJOCO_GL=egl`）、随附 Blender 4.2 与 `tools/Hunyuan3D-2`（含 `transformers` v5 DINOv2 键名重映射垫片）统一经 `source scripts/env.sh` 激活，严禁在 `src/real2sim_layered/` 内硬编码机器路径。
2. **单一环境配置归口**：`schemas/config.py` 是 `.config/devcraft.toml [env]`、`.devcraft/profiles/` 与 dotenv 解析的唯一入口，`ast-grep` 禁止 `src/` 内零散读取 `os.environ`。
3. **边界校验与显式错误**：外部 YAML、VLM JSON、清单与 IR 均通过 Pydantic 边界校验，`ast-grep` 禁止静默吞异常（`except ...: pass`）。
4. **抑制指令纪律**：所有 `# noqa`、`# pyright: ignore` 与 `# shellcheck disable=` 必须附带具体行内理由，且由 `ruff` `RUF100` 保证无陈旧抑制。
5. **仓库边界**：`.venv/`、`data/`、`cache/`、`tools/`、`tmp/`、`.agents/scratch/`、`.devcraft/`、`outputs/` 与本地编译的 `paper/*.pdf` 均保持在 git 跟踪之外。
6. **物理优先接触与射线一致性**：严禁仅凭单帧 2D 掩码相邻或“应当贴合”的主观假设，对物体执行离射线 3D 平移、强塞几何穿插、屏蔽碰撞或人工锁定相对轨迹。单目深度消歧必须严格保持在标定针孔射线（`p(lambda) = o + lambda * d`）上，仅由时序动力学或力平衡违背证据触发，并通过物理后端求解非穿插有符号距离接触（`d >= 0`）；无法同时满足光学投影与物理约束的几何残差必须如实暴露给诊断层，不得靠强拟合掩盖。

## 排除项与外部治理门禁

- **Blender 内嵌运行时**：`src/real2sim_layered/sim/blender_worker.py` 在 Blender 4.2 内嵌 Python（`bpy`/`mathutils`）中运行，因此 `pyright`、`tach`、`vulture` 与 `deptry` 排除该文件，仅保留 `ruff` 格式化与静态检查。
- **外部 `devcraft` 门禁**：文档、Bash 与本地资源契约门禁由 `StarryPurple/devcraft` 提供（在 [.pre-commit-config.yaml](../.pre-commit-config.yaml) 中锁定版本），经 `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/` 执行。
