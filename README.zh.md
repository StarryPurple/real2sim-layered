# real2sim-layered

面向 **MVOIK-4D** 单目视频动态 4D 多物体交互重建的分层常识 Real2Sim 智能体，支持局部物理升级与异常回退。（English: [README.md](README.md)）

> **项目现状**：MVOIK-4D `with_gt` 加载器、5 案例跨机制探针集、交付轨迹 MuJoCo+RGBA 双轴评测器、本地 `Qwen/Qwen3.5-4B` OpenAI 兼容 VLM 管线，以及三类几何后端（`sim_proxy`、`procedural_blender` 与当前 `HEAD` 采用 Hunyuan3D-2mini-turbo+CoACD 的 `image_to_3d_sim`；`2026-11-27` 存档的 30 案例 / 360 次运行基准测试采用 TripoSR+CoACD）上的完整 **Layer-1 → Layer-2 → Layer-3** 管线均已运行。

## 快速开始

1. 激活本地运行环境（PFS 缓存、`.venv`、内置 Blender 4.2、`syslibs`、`MUJOCO_GL=egl`）：

```sh
source scripts/env.sh
```

2. 校验 PyTorch CUDA、无头 MuJoCo EGL 离屏渲染与无头 Blender 4.2 刚体仿真：

```sh
make check-env
```

3. 下载 MVOIK-4D 数据集（可先下 `with_gt` 或完整集，支持断点续传）：

```sh
python scripts/download_mvoik4d.py --no-proxy --workers 24 --allow-patterns "with_gt/**"
```

4. 检查 5 案例跨机制探针集并运行双轴冒烟评测：

```sh
python -m real2sim_layered.cli probe-inspect
python -m real2sim_layered.cli eval-smoke --out outputs/eval_smoke_probe.json
```

5. 启动本地 `Qwen/Qwen3.5-4B` 服务（OpenAI 兼容），提取 `G_int` 并运行 Layer-1 基线或四路分层消融：

```sh
python scripts/serve_vlm.py --model Qwen/Qwen3.5-4B --device cuda:2 --port 8000 --no-proxy
python -m real2sim_layered.cli extract-ikg --max-frames 6 --out-dir outputs/ikg_probe_qwen35_4b_roi
python -m real2sim_layered.cli run-layer1 --backend all --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6
python -m real2sim_layered.cli run-ablation --backend sim_proxy --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6
python -m real2sim_layered.cli run-ablation --backend image_to_3d_sim --ikg-dir outputs/ikg_probe_qwen35_4b_roi --max-frames 6
```

6. 运行代码质量、`devcraft` 文档与环境门禁及单元测试：

```sh
make check
```

### 分层 v2

执行代理场景仿真，查看完整视频与前缀输入下的诊断结果。详见[架构契约](docs/architecture.zh.md#分层-v2-执行)。

```sh
python -m real2sim_layered.cli run-layered-v2 --case 0004_brick_fall_1 --out outputs/layered-v2.json
python -m real2sim_layered.cli eval-dual-track --case 0004_brick_fall_1
```

## 仓库目录结构

```text
src/real2sim_layered/  Core Python package
scripts/               env.sh, check_env.py, download_mvoik4d.py, serve_vlm.py
tests/                 Automated pytest suite
docs/                  Documentation contract (AGENTS.md), bilingual architecture & theory (en + zh)
.config/devcraft.toml  Unified devcraft [docs] + [env] repository contract
ROADMAP.md             Agreed near-term task board
basic_instruction.md   Original Chinese research topic brief
.agents/notes/         Durable decision and empirical conclusion notes
.agents/records/       Bounded empirical study records
```

## 核心索引

- [AGENTS.md](AGENTS.md)：常驻规则与校验命令。
- [docs/architecture.zh.md](docs/architecture.zh.md)（[EN](docs/architecture.md)）：模块边界、工程不变量与排除规则。
- [docs/theory.zh.md](docs/theory.zh.md)（[EN](docs/theory.md)）：演进中的研究理论（假设与命题，非现役代码规范）。
- [.config/devcraft.toml](.config/devcraft.toml)：文档门禁与数据集、模型、二进制工具及密钥的共享仓库契约。
- [ROADMAP.md](ROADMAP.md)：已确认的近期任务看板。
- [basic_instruction.md](basic_instruction.md)：原始中文课题说明与参考链接（HAT-4D、BVB、AHa-3D、L4GM、DreamScene4D）。
