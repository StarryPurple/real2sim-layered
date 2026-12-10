# Agent Note: 有界中空腔雕刻、三态支撑、双门 Worthiness 与候选实例准入架构

Status: implemented

## Problem

MVOIK-4D 端到端重建存在四类系统性缺陷：

1. **无界凹面碰撞代理与遥测瓶颈**：高面数中空容器（约 `20k` 面）产生无界凸分解（`maxgeom` 溢出，导致 `0031` 超 `38 min` 卡死、`0029` 耗时超 `17 min`），且每步构造 Pydantic 遥测（每例约 `275k` 实例）占满 CPU 步进开销。
2. **二态支撑混同与全局 Worthiness 掩盖**：未观测支撑（抬升平台或被遮挡桌面）被混同为已证伪悬空，导致 `L3_AUTONOMOUS` 误判坠落（`0016`、`0017`）；全局 `Delta_phys` 聚合掩盖单实体发散，缺失观测补 `0.0` 隐藏未观测实体。
3. **缓存键耦合与非原子发布**：原始 3D 生成键耦合 `target_size_m` 导致调尺重复触发 GPU 重建，且离线消融缺少只读 fail-closed 缓存门禁。
4. **幽灵去重误并与边屑膨胀**：按包含比去重误并了空间分离的接触物体（`0014` 棍/球、`0023` 夹爪/卡牌），而残余前景发现会将单帧闪烁与共动边屑直接晋升为持久实体。

## Decision

1. **有界空腔雕刻与缓存遥测（`sim/cavity.py`、`sim/backends/mujoco.py`、`sim/diagnostics.py`）**：按径向扇区 × 高度分段在 `CavityApproxPolicy`（默认 `<=48` 凸块、开口轴线守卫、进程内不可变几何 LRU 缓存）下雕刻中空壁面，按体积权重（`mass_fractions`）分配质量并在超限时回退五面盒壁；纯运动学 `probe_distance` 走 O(1) 直算；步进内循环改用模型级缓存与 `@dataclass(slots=True)` `StepDiagnosticSample`（仅在 `summarize_diagnostics` 构造一次 Pydantic，步进提速约 `10x`）。
2. **三态支撑与双门 Worthiness（`schemas/models.py`、`tools/depth_moge.py`、`tools/vlm.py`、`agent/worthiness.py`、`agent/orchestrator.py`）**：显式引入 `SupportState`（`observed`、`disproved`、`unknown`）；只读抽取 `support_evidence_by_instance` 时优先判定持续自由落体，避免落地后多数帧掩盖空中下落；以 `EntityLocalDiagnostics` 隔离逐实体指标（缺失观测为 `None`）；晋升 `L3_AUTONOMOUS` 须同时满足 `N3` 与绝对观测一致性硬门（`obs_consistent is not False`），并经单调不动点 `recheck_committed_execution` 复检提交态混合模式 IR。
3. **分层原子缓存（`tools/geometry.py`、`cli.py`）**：分离 Layer 1 `raw_generation`（仅按除渗色裁剪图与生成超参寻址，排除 `target_size_m`）与 Layer 2 `canonical_assets`（CPU 缩放与凸包导出），以同目录唯一临时文件原子替换（`os.replace`）发布清单，并提供 `--cache-only` 只读门禁与 `--cases-file` 清单。
4. **候选准入与异标签去重保护（`tools/sam2_tracker.py`、`tools/trackers.py`）**：残余前景经 `candidate -> confirmed` 准入（`InstanceProvenance`、`CandidateTrackEvidence`）拦截单帧闪烁与共动边屑，同时保留被遮挡显露小物体（含慢移遮挡物显露的静止物体）与 `SPLIT_CHILD`；对不同具体标签且初始框 IoU `<0.35` 的种子对禁止高包含比（`>=0.80`）吞并，仅在掩码 IoU `>=0.65` 时合并。

## Alternatives considered

- **中空容器一律替换为五面盒代理**：速度快但损失弧形杯壁与精确杯口接触几何。
- **依据 2D 掩码邻接强制 3D 贴合或锁定相对轨迹**：否决，违反 `docs/architecture.zh.md` 的物理优先与针孔射线接触不变式。
- **全局关闭残余前景发现**：否决，片中解除遮挡才出现的小物体（如 `0029` 杯下绿球）无法在第 0 帧接种。
- **仅调大 MuJoCo `maxgeom` 而不限制壁面数量**：只掩盖 O(N^2) 碰撞开销，未限定单容器几何复杂度。

## Consequences

- `IR_SCHEMA_VERSION=1`、`RUNTIME_CONTRACT_VERSION=2` 与 `axes_taxonomy_digest()` 均保持不变，完全兼容既有 v2 缓存的 `--cache-only` 消融。
- MVOIK-4D 9 例难样本全部以 `ZERO_MAXGEOM_WARNINGS` 与 `stage=committed_mixed_mode` 跑通（见[实验记录](../../../records/2026-12-10-mvoik4d-9case-hard-ablation/README.zh.md)），本地门禁 `301 passed, 1 skipped`。
- `recheck_committed_execution` 目前仅门控平移误差、浮空与穿插，增补显式 `rot_err_rad` 上限以拦截纯旋转侧翻（`0016` P1）留作后续迭代项。
