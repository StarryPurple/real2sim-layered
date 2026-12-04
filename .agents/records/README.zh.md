# 实证研究记录（Empirical Study Records）

本目录以 `<study-id>/README.md`（及中文配套 `README.zh.md`）加精简汇总表的形式保存有界实证研究（MVOIK-4D 基准运行、消融实验与物理升级诊断）。

- 大体积原始产物（视频、网格、渲染帧、权重检查点、原始日志）保持在 git 之外，存放于 `outputs/` 或 `data/`。
- 每项研究初始状态在 `<study-id>/README.md` 第 3 行标记为 `Status: active`。
- 研究收尾或转向时，将核心结论提炼至 `.agents/notes/concluded/<class>/YYYY-MM-DD-<slug>.md`，将 `<study-id>/README.md` 第 3 行改为 `Status: concluded`，同步更新 `.zh.md` 与 `.i18n.yaml`，随后执行 `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh --seal` 就地封存。
- 已完结研究作为不可变历史证据，由 [manifest.sha256](../notes/archived/manifest.sha256) 校验完整性。
