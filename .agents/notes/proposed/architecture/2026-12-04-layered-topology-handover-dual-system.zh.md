# Agent Note: 分层拓扑、交接桥接与双系统目标架构

Status: proposed

## 实现状态

[架构契约](../../../../docs/architecture.zh.md)列出现有模块和运行行为。待实现工作包括 Hunyuan3D 网格预剖分、双向 SAM2 与度量深度、实际 7B/8B GPU 路由器训练，以及基于 v2 仿真结果的基准评测渲染与评分。

## Problem

原有的 `layer1.py`、`layer2.py` 和 `layer3.py` 循环使用固定刚体代理和零样本 `Qwen3.5-4B` 分类器。该体系的评测依据汇报中的 `CF-OK` 布尔值选择 Layer-2 候选。目标架构通过预声明拓扑、显式交接状态、原生弹性仿真以及独立的训练与评测路径解决这些局限。

## Proposal

沿既有 [tach.toml](../../../../tach.toml) 自顶向下单向分层契约演进 `src/real2sim_layered/`，落地 [docs/theory.zh.md](../../../../docs/theory.zh.md) 中的理论框架，同时隔离推理、评测与训练数据边界：

| 子包 | 目标模块与契约 | `tach.toml` 依赖 |
| :--- | :--- | :--- |
| `schemas/` | 新增 `ExecutionMode`（`L0_OOD`、`L0_LOW_GAIN`、`L0_INFEASIBLE`、`L1`、`L2`、`L3_RIGID`、`L3_FLEX`）、`LineageKind`（`coexisting`、`pre_bisected`、`containment`、`articulated`、`flex_cage`）、`ConstraintSchedule`、`HandoverWindow`、`PhysicsRouterOutput`、抽象协议 `PhysicsRouter` / `HandoverPredictor`，以及 `config.py` 对 `.better-env/profiles/` 与 `with_gt` 标记的运行时解析校验。 | 标准库 + `pydantic` |
| `tools/` | 新增感知适配器（`perception.py`：双向 `SAM2` + 度量深度，支持严格 `[1, t_cut]` 前缀截断）、`Hunyuan3D-2` 预剖分网格重建器（`image_to_3d.py`），以及在 `PhysicsRouter` 协议后同时支持零样本 VLM 冷启动与训练态 `Pi_vlm` 推理的 `router.py`。所有模型输入彻底剥离样本文件名与机制标签。 | `schemas` |
| `sim/` | 升级 `mujoco_builder.py` 适配 `MuJoCo >= 3.3.3`（按 `uv.lock` `4.0.1` 认证）：独立 `mocap` 载体 + 持久动态负载、预声明 `eq_active` `<weld/>` 开关、带执行器限幅的 `hinge`/`slide` 关节、按 `MjData` 隔离的 `mjcb_contactfilter` 成对禁撞（保留默认掩码与地面接触），以及经单元质量校验的 2D/3D `<flexcomp>` 笼子重心坐标蒙皮（barycentric skinning）加独立重编译的柔顺刚体（`solref`/`solimp`）回退。抽离共享 `CoACD` 封装（`decompose.py`，不导入 `image_to_3d.py`）并新增包络受限的 `cavity.py`。升级 `diagnostics.py` 检查 `MjData.warning`（`BADQPOS/QVEL/QACC`、`CONTACTFULL`）、覆盖禁撞对的尺度归一化穿模、线速度跳变（`m/s`）与积分接触冲量（`N·s`）。 | `schemas` |
| `agent/` | 以 `topology.py`（血统到约束编译器）、`handover.py`（`Phi_bridge`：整轮廓 1-D 射线校准、含 `omega x r` 速度去尖峰、弹性节点速度保留、超时净空门控、完整分支快照、仅输入视角 top-2 筛选）与 `rollout.py`（经 `schemas/` 协议消费 `PhysicsRouter` 与可选 `HandoverPredictor` 的因果混杂前滚，绝不导入 `train/`）替代原有 `layer1/2/3` 编排。 | `schemas`、`sim`、`tools` |
| `eval/` | 在 `metrics.py` 中解耦候选选择与打分，实现双轨评测：(1) 全视频重建（`eval_0..eval_3` `IoU`/`PSNR`/`LPIPS`、穿模、交接速度跳变/冲量、固定时刻扰动存活率并显式汇报弃权/重置/失败数）；(2) 严格 `80%` 前缀截断遮尾续演，在同步留出尾帧上按固定血统匹配评分并施加缺块惩罚。 | `schemas`、`sim` |
| `train/` *（与 `eval/` 及基准加载器隔离）* | 新增 `simtrans.py`（按资产/模板/控制器切分、使用推理级线索并含外部 OOD 负例的程序化 `MuJoCo >= 3.3.3 + Blender` 生成器）、`vlm_rft.py`（SFT + 仿真器重排 + 桥接冻结的有效性门控 GRPO）与 `flow_expert.py`（在含噪路由 token 上训练的 `~100M` 流匹配预测器）。依赖 `sim/` 与 `agent/` 推理契约获取前滚奖励，严禁导入 `eval/` 或 `tools/mvoik4d.py`。 | `schemas`、`sim`、`tools`、`agent` |
| `cli.py` 与 `train_cli.py` | `cli.py` 严格负责推理与评测（`schemas`、`tools`、`eval`、`agent`）；训练入口（`gen-simtrans`、`train-sft`、`train-rft`、`train-flow`）隔离在 `train_cli.py`（`schemas`、`train`），避免推理入口拉入训练栈。 | 无环双入口 |

关键工程不变量：

1. **双边界防泄漏**：`train/` 在导入边界上无权访问 `eval/`，在数据边界上无权读取 `MVOIK-4D`；`eval/` 前缀续演在感知、缓存与路由前强制 `[1, 0.8T]` 截断，并由尾段破坏不变性回归测试锁定。
2. **预声明单模型契约与显式回退迁移**：运行时 `<weld>` 切换、铰接关节与刚—柔接触运行于同一预编译 `MjModel`；`<flexcomp>` 回退至柔顺刚体或切换新雕刻碰撞体作为显式重编译迁移执行，携带状态映射并独立记账。
3. **增量同步 `tach.toml` 与架构文档**：仅在真实代码提交时将新模块加入 [tach.toml](../../../../tach.toml) 并同步更新 [docs/architecture.md](../../../../docs/architecture.md) 与 [docs/architecture.zh.md](../../../../docs/architecture.zh.md)。

## Alternatives considered

- **通过 `train -> eval` 共享 RFT 奖励**：否决。将评测打分器导入训练会模糊评测隔离；共享物理原语应下沉至 `sim/diagnostics.py` 与 `schemas/`。
- **运行时原地修改 `mocap` 体或 `<flexcomp>` 笼子**：否决。MuJoCo 禁止为 `mocap` 体动态附加自由关节，也不支持不经重编译将弹性笼转为刚体代理；独立 `mocap` 载体 + 持久动态负载与显式回退迁移符合引擎真实契约。
- **跨引擎刚体 + MPM/Taichi 混跑**：否决。双接触求解器同步复杂度与排期风险过高；原生 `MuJoCo >= 3.3.3 <flexcomp>` 可在单求解器内覆盖弹性固体与薄壳，流体与燃烧清晰路由至 `L0_OOD`。

## Acceptance criteria

1. `sim/` 在锁定 `MuJoCo` 版本（`>= 3.3.3`，`uv.lock` 为 `4.0.1`）上通过一致性单测：独立 `mocap`/动态负载的 `eq_active` `<weld>` 切换、保留地面与分支独立的 per-`MjData` `mjcb_contactfilter` 禁撞、`<hinge>` 驱动、雕刻壁竖直掀杯与推杯同步测试，以及步长细化下零 `MjData.warning` 的 `<flexcomp>` 加载/卸载/回弹测试。
2. `eval/` 单测验证固定血统匹配对缺失分裂子体施加惩罚、`CF-OK` 选择解耦，以及删改 `[0.8T+1, T]` 时 `80%` 前缀续演产物逐比特一致。
3. 6 个具名夹具——5 个可执行（`0004_brick_fall_1`、`0029_cups_uncover_object`/`0021_shuffle_2`、`0000_cut_apple_1`、`0014_press_ball_1`、机械解脱背包）加 1 个弃权（`0039_syringe_draw_eject_cola`）——在扩至 30 场景前全部端到端通过。
4. 每个里程碑提交均通过 `make check`（`ruff`、`pyright`、`tach`、`ast-grep`、`vulture`、`deptry`、`bash-check`、`shellcheck`、`docs-check`、`env-validate`、`pytest`）。

## Risks

- **尖锐接触下低模 `<flexcomp>` 数值刚度**：节点数少并不自动保证稳定。缓解措施：W1 即按步长细化认证压放回弹测试，显式监控 `MjData.warning`，并将柔顺刚体回退单独计数。
- **GRPO 奖励作弊与前滚延迟**：长时域前滚拖慢 GRPO，且朴素奖励会诱发硬拖 `L1` 或滥用弃权。缓解措施：先验收 SFT + 仿真器重排再开 GRPO，施加硬结构有效性过滤，缓存编译模型，并行评估短窗口，并在路由器 RFT 期间冻结 `Phi_bridge`。
- **贴面切半净空门控死锁**：两半苹果同速下落时可能始终达不到净空阈值。缓解措施：为 `Phi_bridge` 配置有限超时与显式恢复/回退状态。
