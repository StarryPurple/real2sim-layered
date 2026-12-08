# 架构契约

Python 包位于 `src/real2sim_layered/`。仓库检查命令与研究表述分别见 [AGENTS.md](../AGENTS.md) 和 [theory.zh.md](theory.zh.md)。

## 模块职责与导入边界

[tach.toml](../tach.toml) 校验下表的包内导入关系。新增模块随实现一并注册。

| 模块 | 职责 | 可导入的包内模块 |
| :--- | :--- | :--- |
| `schemas/` | `models.py` 与 `layered.py` 定义数据、拓扑、路由、交接和报告的 Pydantic 契约。`config.py` 解析运行时配置。 | 无 |
| `tools/` | `mvoik4d.py` 与 `vlm.py` 加载视频并提取 IKG。`perception.py` 提取 RGBA 掩码和光流线索。`router.py` 提供启发式路由与零样本 VLM 路由。`image_to_3d.py` 调用 Hunyuan3D 重建网格。 | `schemas` |
| `sim/` | `mujoco_builder.py` 与 `blender_builder.py` 构建基线场景。`decompose.py` 剖分和分解网格。`cavity.py` 构建容器壁。`topology_compiler.py` 将预声明约束和柔性笼编译为统一 MuJoCo 模型。`diagnostics.py` 评估仿真。 | `schemas` |
| `agent/` | `layer1.py`、`layer2.py` 与 `layer3.py` 分别负责粗场景基线、局部物理升级与异常回退。`topology.py` 编译路由决策。`handover.py` 生成释放状态候选。`rollout.py` 执行 MuJoCo 仿真、OOD 弃权及柔顺刚体回退，并记录交接候选。 | `schemas`、`sim`、`tools` |
| `eval/` | `metrics.py` 评估双轴基线。`dual_track.py` 对传入的重建与留出预测帧评分，并格式化报告。 | `schemas`、`sim` |
| `train/` | 基于 MuJoCo 的 SimTrans、离散 SFT 导出、带有效性门禁的 GRPO 工具及流匹配交接预测。 | `schemas` |
| `cli.py` | 数据集检查、IKG 提取、原有基线与 v2 仿真。 | `schemas`、`tools`、`eval`、`agent` |
| `scripts/train_vlm_sft_grpo.py` | 离散路由器的 LoRA 训练。 | `agent`、`schemas`、`sim`、`train` |
| `train_cli.py` | `gen-simtrans`、`build-sft` 与 `train-flow`。 | `train` |

## 分层 v2 执行

- `run-layered-v2` 将代理场景的仿真摘要写入 JSON。`--router vlm` 选择零样本 VLM 路由，默认使用启发式路由。
- `eval-dual-track` 通过 EGL 在标准视角 `eval_0`–`eval_3` 渲染已编译的 MJCF。Track A 对全片采样帧评分。Track B 只用前 80% 路由，对所有留出帧评分。分裂案例按二分后应有的两个子体计算缺失惩罚。
- `eval-dual-track --no-render` 跳过视觉评分。渲染失败时继续计算物理指标。报告用横线标记缺失的指标，并展示可用的穿透量、释放速度突变和定时冲量扰动存活率。
- Hunyuan3D 预剖分和带度量深度的双向 SAM2 见[架构提案](../.agents/notes/proposed/architecture/2026-12-04-layered-topology-handover-dual-system.zh.md)。

## 集群训练

- `gen-simtrans --workers` 设置 MuJoCo 数据生成的进程数。
- `train-flow --device auto` 在 CUDA 可用时使用 CUDA。`--hidden-dim`、`--num-layers`、`--steps`、`--batch-size`、`--lr` 和 `--out-ckpt` 配置训练和检查点输出。
- `scripts/train_vlm_sft_grpo.py --stage sft` 读取 `--sft` 指定的 JSONL。`--stage grpo` 读取 `--manifest` 和 `--sft-adapter`。两个阶段均依赖 Transformers 和 PEFT，并将 LoRA 适配器写入 `--out`。
- 训练器接收文本形式的动态线索。GRPO 根据 MuJoCo 仿真终点的物体位置计算代理体积 IoU，与合成参考仿真比较。`--dry-run` 在 CPU 上用合成候选组验证 SFT 和 GRPO 的参数更新。

## 运行时不变量

1. **确定性运行时激活**。GPU PyTorch、无头 MuJoCo（`MUJOCO_GL=egl`）、内置 Blender 4.2（`tools/blender-4.2.9-linux-x64` 与 `tools/syslibs`）以及上游 Hunyuan3D-2 源码（`tools/Hunyuan3D-2`，含 `transformers` v5 兼容垫片）均通过 `source scripts/env.sh` 激活，严禁在 `src/real2sim_layered/` 中硬编码本机路径。
2. **配置**。`schemas/config.py` 解析 `.devcraft/profiles/` 的绑定，并加载环境变量与 dotenv 配置。共享本地资源在 [.config/devcraft.toml](../.config/devcraft.toml)（`[env]`）中声明。`ast-grep` 禁止分散读取环境变量。
3. **显式边界契约**。外部输入（VLM 输出、数据集清单、仿真参数）在模块边界经 Pydantic 一次性校验。`ast-grep` 禁止静默吞异常（`except ...: pass`）。
4. **抑制注释卫生**。每条 `# noqa`、`# pyright: ignore` 或 `# shellcheck disable=` 必须附具体行内理由，优先消除根因（`ruff` `RUF100` 强制清除过时抑制）。
5. **可复现产物隔离**。本地虚拟环境（`.venv/`）、数据集（`data/`）、模型缓存（`cache/`）、工具二进制（`tools/`）、临时草稿（`tmp/`、`.agents/scratch/`）、本机环境配置（`.devcraft/`）与实验输出（`outputs/`）均保持在 git 跟踪之外。

## 排除项与外部 `devcraft` 门禁

- **Blender 嵌入式运行时**。`src/real2sim_layered/sim/blender_worker.py` 运行于 Blender 4.2 内嵌 Python（`bpy`/`mathutils`），因此被 `pyright`、`tach`、`vulture` 与 `deptry` 排除，由 `ruff` 负责格式化与 lint。
- **外部 `devcraft` 门禁**。静态文档（`docs-check`）、Bash（`bash-check`）与环境契约（`env-validate`）门禁直接消费自 `StarryPurple/devcraft`（在 [.pre-commit-config.yaml](../.pre-commit-config.yaml) 锁定提交 `225a191`，并通过 [Makefile](../Makefile) 中的 `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/` 调用。离线集群需预先同步该提交并设置 `DEVCRAFT_HOME`）。
