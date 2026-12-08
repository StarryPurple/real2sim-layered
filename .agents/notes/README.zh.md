# Agent Notes（决策与实证笔记）

Agent Note 记录影响 `real2sim-layered` 的持久化决策、提案与实证结论——沉淀代码与参考文档不承载的决策动因、被否决方案、影响后果与验证依据。机械式校验经 `make docs`（`${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh`）执行。

## 目录结构与命名规范

所有活跃笔记路径对 `{lifecycle}`、`{class}` 与 `slug` 均采用小写 kebab-case（`[a-z0-9-]+`）：`{lifecycle}/{class}/YYYY-MM-DD-slug.md`（在 `i18n-en-zh` 模式下配套 `.zh.md` 与 `.i18n.yaml`）。

- `proposed/`：尚未落地的架构与功能提案。
- `implemented/`：已交付决策，以现在时表述并与现役事实保持同步。
- `concluded/`：引用 [.agents/records/](../records/README.zh.md) 中已封存研究的实证结论与假设证伪记录。
- `rejected/`：经评估后否决的方案；仅在理由能防止后续重踩极具诱惑力的坑时保留，否则直接删除。
- `archived/`：由 [archived/manifest.sha256](archived/manifest.sha256) 封存的不可变历史快照。

允许的类别配置于 [.config/devcraft.toml](../../.config/devcraft.toml)（`feature,bug-fix,architecture,simplification,process,testing,hypothesis,experiment,pipeline`）。不要新建集中式 `INDEX.md`。

## 文件头与必选章节

每篇活跃英文笔记前四行必须严格遵循以下格式（第 2 行与第 4 行为空行）：

```markdown
# Agent Note: <title>

Status: proposed

```

第 3 行 `Status:` 精确取值：
- `proposed/`：`Status: proposed`
- `implemented/`：`Status: implemented`
- `concluded/`：`Status: concluded`
- `rejected/`：`Status: rejected — <non-whitespace reason>`

英文源文件必选 `##` 章节：
- `proposed/`：`## Problem`、`## Proposal`、`## Alternatives considered`、`## Acceptance criteria`、`## Risks`。
- `implemented/`：`## Problem`、`## Decision`、`## Alternatives considered`、`## Consequences`（禁止残留提案期标题）。
- `concluded/`：`## Hypothesis / Question`、`## Evidence`、`## Conclusion`、`## Direction impact`、`## Alternatives considered`。
- `rejected/`：`## Problem`、`## Proposal`、`## Alternatives considered`。

## 替代扫描与删除原则

- 每新增一篇笔记都应扫描活跃笔记：完全替代时吸收独特论据并删除或归档旧笔记；部分替代时两者并存并互链。
- 废弃的不完整推理或草稿错误应彻底删除，绝不放进 `rejected/` 或 `archived/`。
- 机械性或局部微小改动无需撰写 Agent Note。
