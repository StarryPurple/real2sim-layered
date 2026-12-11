# 架构契约

核心 Python 包位于 `src/real2sim_layered/`。常驻命令见 [AGENTS.md](../AGENTS.md)，演进中的数学理论架构见 [docs/theory.zh.md](theory.zh.md)。

## 模块归属与依赖边界

[tach.toml](../tach.toml) 以 `exact = true` 强约束包内依赖；新增或变更模块导入关系时需同步更新。

| 模块 | 职责 | 包内依赖 |
| :--- | :--- | :--- |
| `schemas/` | `models.py` 定义数据集、相机、`ObservationScope`/`EvaluationBundle`、感知轨迹、逻辑归属图（`TrackRelationKind`、`TrackRelationSpec`）、单一真相源 `SUPPORT_PHYSICS`/`detect_sustained_free_fall_accel` 支撑运动学、三态 `SupportState`、`StageCacheManifest` 与 2D/3D 指标契约；`ir.py` 定义双平面正交 `FactorizedSceneIR`、引擎无关 `MechanicalDomainSpec`/`AttachmentRegionSpec`/`SceneEventSpec` 力学原语、增量 IR v2 契约（`L0_UNVERIFIABLE`、`L0_INCONSISTENT`、`ModeDecision`、`OwnershipSpec`、`PhaseSpec`、`ContinuumHandoverState`、`PsiDiagnostics`）与 `EntityLocalDiagnostics`；`pipeline.py` 定义能力声明、`ArtifactManifest`、`PipelineProfile`（含 `pose_tracker`）、`CavityApproxPolicy`、`CommittedRecheckResult`、`PhysicsSessionProtocol`（`advance_to`、`probe_distance`、`export_artifacts`、`RenderPassBundle`）与 `InterfaceSurgeryProtocol`；`config.py` 解析 `.config/devcraft.toml [env]` 与 `.devcraft/profiles/` 本地绑定。 | 无 |
| `tools/` | `mvoik4d.py` 加载 MVOIK-4D 样本（含可选 `with_gt_gaussian_ls/*.ply`）、匿名化案例标识、计算前缀内容 SHA-256 并硬隔离 `ObservationScope` 与 `EvaluationBundle`；`trackers.py` 与 `sam2_tracker.py` 执行 `Sam2VideoModel` 双向跟踪、异标签低框交并保护的幽灵去重、共享边界裁剪修剪、无硬配额截断的分辨率无关残差准入与 Set-of-Mark VLM 逻辑归属裁决（`InstanceProvenance`、`relations_by_instance`、`unconfirmed_candidates`）以及遮挡/重叠感知二分裂检测（`alpha_cc`、`grounded_sam2`）；`depth_moge.py` 与 `geometry.py` 执行空间不连续深度滤波、纯背景桌面平面标定、零改写轨迹的只读三态 `support_evidence_by_instance` 抽取（复用 `SUPPORT_PHYSICS` 契约）、落盘深度/法向图、分层 `raw_generation`/`canonical_assets` 缓存与带 Lab 边缘除渗色的规范 Z-up 3D 重建（`canonical_floor`、`moge2_metric`、`procedural_proxy`、`hunyuan3d_2`、`hunyuan3d_2_full`、`sam3d_objects`）及部件图构建（`passthrough`、`partfield`）；`pose_6dof.py` 独占 Stage 2.5 6-DoF SO(3) 配准与跟踪（`identity`、`native_so3`）；`vlm.py` 与 `reasoners.py` 传递三态 `SupportState` 并输出引擎无关 IR 提案与诊断修订。 | `schemas` |
| `sim/` | `registry.py` 强制零默认后端显式注册与能力核验；`trajectory.py` 提供 PCHIP + C1 SO(3) Lie-Hermite 插值与去尖峰角速度；`backends/mujoco.py` 私有降阶 `MechanicalDomainSpec`（含 `-2*radius` 柔性膨胀补偿）、体积加权雕刻空腔壁、延迟 weld 激活、`<flexcomp>` 柔体 Kabsch SO(3) 旋转残差估计与时间同步 `advance_to` / 纯只读 `TimeInterval` 诊断 / O(1) 运动学 `probe_distance` / `export_artifacts`；`backends/_mujoco_skinning.py` 与 `backends/_mujoco_render.py` 负责 SO(3) 协变柔性蒙皮、平行主光、渲染器复用与物理 `shadow_transmittance` 阴影通道；`cavity.py`、`decompose.py`、`_mujoco.py` 与 `diagnostics.py` 提供有界 LRU 缓存空腔雕刻、凸分解、状态快照与模型级缓存的 `StepDiagnosticSample` 实体局部刚体/柔性体分项遥测；`surgery.py`（`InterfaceSurgeryProtocol`）与 `continuum.py`（`ContinuumHandoverState`）在降阶隔离边界（Lowering Isolation）之后暴露拓扑分裂/削皮与带载荷连续体交接的一等升级接口，避免求解器方言向上游泄漏。 | `schemas` |
| `verify/` | 求解器无关的几何、动力学与时序验证层：凸分片半空间 SDF、`Psi`（`e_pen`、`e_jump`、`e_float`）以及分块时序交叉验证（`heldout`）。 | `schemas`、`sim` |
| `agent/` | `preflight.py` 加载 YAML 配置并执行三态（`PASS`/`WARN_SHIFT`/`BLOCK`）接线与 `artifact_manifest.json` 门禁；`ray_contact.py` 通过 `PhysicsBackendProtocol`/`probe_distance` 在牛顿动力学证据触发下执行严格沿针孔射线的非穿插（`d >= 0`，地面净空纳入可行 `lambda` 区间）深度消歧；`worthiness.py` 结合 `verify/` 校验执行 `N1–N3` 资格、`N3` 与绝对观测一致性双硬门及逐实体 `Delta_phys` 裁决；`handover.py` 执行可观测度加权 `Phi_bridge`、去尖峰线/角速度与事务式净空注入；`refiner.py` 按刚体/柔性体分离阈值执行有界 `K` 轮诊断修订；`orchestrator.py` 以绝对物理时间编排 Stage 1–5、有界 `L2_BRIDGE` 过渡态及 `recheck_committed_execution`。 | `schemas`、`sim`、`verify` |
| `eval/` | `metrics.py` 评估多视角 RGBA 轮廓、PSNR 与掩码归一化 SSIM；`camera_align.py` 执行推理后帧-0 锁定留出相机对齐；`metrics_3d.py` 基于帧-0 锁定 `Sim(3)` 与真值 `.ply` 点云计算 3D Chamfer/F-score；`protocol.py` 汇总全片重建与 `verify/` 驱动的 `Psi`/`heldout` 物理验证结果并生成 `EvaluationReport`；`artifacts.py` 导出全链路分阶段资产（`01_perception` 至 `05_renders_and_videos`）、通用 `BackendArtifact`、带阴影合成的 H.264 MP4 视频、对比视频、2x2 正交调试视频、实拍背景合成视频与诊断联系表。 | `schemas`、`verify` |
| `cli.py` | 配置驱动入口（`probe-inspect`、`validate-profile`、`reconstruct-case`、`eval-benchmark`）、无泄漏分层 `--asset-cache-dir` 复用与 `--cache-only` 只读门禁、显式 `--cases-file` 清单（如 `configs/experiments/p0_nine_case.yaml`）、Stage 2.5 `pose_tracker` 与 `PhysicsBackendProtocol` 接线，以及 `--baseline-mode` 基线消融（`always_rigid`、`always_l1`、`no_cavity`、`no_refiner`）。 | `schemas`、`tools`、`sim`、`verify`、`eval`、`agent` |

包外运维与评测脚本位于 `scripts/`：`scripts/slc_queue.py`（共享 PFS 上的无锁原子重命名工作窃取队列）、`scripts/slc_node.sh`（多卡工作窃取节点启动脚本，含 PFS 路径对齐、环境冒烟检查与 vLLM 副本管理）、`scripts/posthoc_metrics.py`（离线事后 `Psi`、`heldout` 与基准指标聚合）与 `scripts/counterfactual_demo.py`（基于已提交场景的反事实物理推演演示），以及环境与数据集辅助脚本（`env.sh`、`check_env.py`、`download_mvoik4d.py`、`serve_vlm.py`）。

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
7. **有界中空容器碰撞代理**：`sim/cavity.py`（`carve_container_mesh_walls_bounded`）按径向扇区 × 高度分段将开放容器壳体雕刻为凸壁棱柱，受 `CavityApproxPolicy`（默认 `<= 48` 凸块）与开放端面轴线守卫探针约束，并缓存在排除位姿与会话状态的进程内不可变几何 LRU 缓存中；`sim/backends/mujoco.py` 按体积权重分配壁面质量（`mass_fractions`），预算或开口校验失败时回退至五面盒壁。
8. **支撑三态与实体局部双门 Worthiness**：`SupportState`（`observed`/`disproved`/`unknown`）在 `tools/vlm.py`、`sim/diagnostics.py` 与 `agent/worthiness.py` 中严禁将 `unknown` 混同为 `disproved`。`EntityLocalDiagnostics` 隔离单实体 `pos_err_norm` 与 `rot_err_rad`，缺失观测保持为 `None`（不得补 `0`）。晋升 `L3_AUTONOMOUS` 须同时通过 `N3` 物理触发硬门与绝对观测一致性硬门（`obs_consistent is not False`），并经 `agent/orchestrator.py` 的 `recheck_committed_execution` 对最终提交的混合模式 IR 复检，将失稳或漂移的 `L3` 实体降级为 `L0_LOW_GAIN`。
9. **分层运行缓存与 `--cache-only` 门禁**：`tools/geometry.py` 与 `cli.py` 分离 `raw_generation`（按除渗色裁剪图与生成超参内容寻址的规范 Z-up 单位网格，排除 `target_size_m`）与 `canonical_assets`（CPU 尺度缩放与凸包导出），经同目录唯一临时文件原子替换（`os.replace`）整包发布 `stage_manifests.json` 与 `bundle_ready.json`。传入 `--cache-only` 强制只读缓存复用，槽位或磁盘资产缺失时立即抛出 `RuntimeError`，保障离线消融（含 `configs/experiments/p0_nine_case.yaml` 等显式 `--cases-file` 清单）不触发隐式 GPU 重建。

## 排除项与外部治理门禁

- **Blender 内嵌运行时**：`src/real2sim_layered/sim/blender_worker.py` 在 Blender 4.2 内嵌 Python（`bpy`/`mathutils`）中运行，因此 `pyright`、`tach`、`vulture` 与 `deptry` 排除该文件，仅保留 `ruff` 格式化与静态检查。
- **外部 `devcraft` 门禁**：文档、Bash 与本地资源契约门禁由 `StarryPurple/devcraft` 提供（在 [.pre-commit-config.yaml](../.pre-commit-config.yaml) 中锁定版本），经 `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/` 执行。
