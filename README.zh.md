# real2sim-layered

面向不连续性的因子化 Real2Sim 智能体，用于从单目视频在 **MVOIK-4D** 上重建可执行、可扰动的动态 4D 多物体交互场景。（English: [README.md](README.md)）

> **当前状态**：双平面正交 `FactorizedSceneIR`（`Entity -> Part` 与引擎无关力学原语）、零默认能力协商的 `MuJoCoBackend`（纹理视觉网格、CoACD 凸包碰撞、带锚点 `<flexcomp>` 柔性连续体、空腔壳体与基于分割掩码的 RGBA EGL 渲染）、Stage 1–5 行为决策引擎（`N1–N3`、`Phi_bridge`、`Delta_phys` 与有界 `K` 轮诊断纠错）、`Hunyuan3D-2mini` + OpenAI 兼容 VLM 插件及全链路分阶段 MP4 视频与联系表导出均已就绪。

## 快速开始

1. 激活本地运行环境（PFS 缓存、`.venv`、随附 Blender 4.2、`syslibs`、`MUJOCO_GL=egl`）并检查硬件：

```sh
source scripts/env.sh
make check-env
```

2. 下载 `MVOIK-4D/with_gt`（支持断点续传）：

```sh
python scripts/download_mvoik4d.py --no-proxy --workers 24 --allow-patterns "with_gt/**"
```

3. 查看 5 样本跨机制探针集并校验显式管线配置：

```sh
python -m real2sim_layered.cli probe-inspect
python -m real2sim_layered.cli validate-profile --profile configs/profiles/smoke_cpu_mujoco.yaml
```

4. 端到端重建单个场景（完整导出感知/3D 资产/正交 IR/MJCF、多视角 MP4 视频、GT 对比视频与诊断联系表）：

```sh
python -m real2sim_layered.cli reconstruct-case \
  --profile configs/profiles/smoke_cpu_mujoco.yaml \
  --case 0004_brick_fall_1 \
  --out-dir outputs/smoke_run
```

5. 启动 `Qwen/Qwen3.5-27B` 并执行 GPU 网格重建与防泄漏双轨评测（Track A 100% 重建 + Track B 80% 前缀续演）：

```sh
python scripts/serve_vlm.py --model Qwen/Qwen3.5-27B --device cuda:0 --port 8000 --no-proxy
python -m real2sim_layered.cli eval-dual-track \
  --profile configs/profiles/hunyuan3d_qwen27b_mujoco.yaml \
  --probe --device cuda:1 --vlm-url http://127.0.0.1:8000/v1 \
  --out-dir outputs/qwen27b_hunyuan3d_probe
```

6. 运行代码检查、`devcraft` 文档与资源契约门禁及单元测试：

```sh
make check
```

## 仓库目录结构

```text
src/real2sim_layered/  核心 Python 包（schemas、tools、sim、agent、eval、cli）
configs/profiles/      零默认显式管线配置 YAML
scripts/               env.sh、check_env.py、download_mvoik4d.py、serve_vlm.py
tests/                 自动化 pytest 测试套件
docs/                  文档规范（AGENTS.md）与中英双语架构及工作理论
paper/                 中英双语 Typst 论文理论草稿（theory.typ、theory.zh.typ）与配图
.config/devcraft.toml  统一 devcraft [docs] + [env] 仓库契约
ROADMAP.md             已确认的近期任务看板
basic_instruction.md   原始中文课题说明
.agents/notes/         长期决策与实证结论笔记
.agents/records/       有界实验记录
```

## 核心参考

- [AGENTS.md](AGENTS.md)：常驻协作规则与验证命令。
- [docs/architecture.zh.md](docs/architecture.zh.md)（[EN](docs/architecture.md)）：模块边界、不变式与配置契约。
- [docs/theory.zh.md](docs/theory.zh.md)（[EN](docs/theory.md)）：演进中的理论架构与可证伪假设（Typst 稿：[paper/theory.zh.typ](paper/theory.zh.typ)、[paper/theory.typ](paper/theory.typ)）。
- [.config/devcraft.toml](.config/devcraft.toml)：共享文档门禁与本地资源契约。
- [ROADMAP.md](ROADMAP.md)：近期任务看板。
