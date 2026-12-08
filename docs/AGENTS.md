# AGENTS.md — Documentation Standard

This file defines document tiers, `i18n-en-zh` bilingual pairing rules, and maintenance contracts for `real2sim-layered` under `StarryPurple/devcraft`. Use `prose-standard` for writing/trimming, `doc-garden` for periodic maintenance, and `doc-verify` for fresh-context fact-checking.

## Verification authority

- **Deliverable authority**: `src/real2sim_layered/`, `scripts/`, `tests/`, `pyproject.toml`, `tach.toml`, `.config/devcraft.toml`, `Makefile`, and executed `make check` / `make check-env` runs.
- **Non-code authorities**: [basic_instruction.md](../basic_instruction.md) (original topic brief), upstream MVOIK-4D dataset and reference papers, and bounded empirical logs in [.agents/records/](../.agents/records/README.md).

## Tier taxonomy: one home per fact

| Tier | Job | Does NOT belong there |
| :--- | :--- | :--- |
| Root `AGENTS.md` | Always-loaded standing orders, layout, and commands (1–3 lines per rule, linking owners) | Worked examples, situational procedures, restated reference docs |
| `docs/AGENTS.md` | Tier boundaries, fact-to-home map, `i18n-en-zh` contract, and maintenance rules | Subsystem internals, runbooks, historical decisions |
| `README.md` (`README.zh.md`) | Entry point: current capabilities, environment setup, quick start, layout map | Unbuilt feature specs, exhaustive references, changelog dumps |
| `docs/` *(current-state, EN+ZH)* | Shipped architecture ([architecture.md](architecture.md) / [architecture.zh.md](architecture.zh.md)), guides, and reference contracts | Unimplemented proposals (→ `.agents/notes/proposed/`), failed experiments |
| `docs/theory.md` (`docs/theory.zh.md`) | Living research formulation: problem definition, notation, assumptions, hypotheses, falsification criteria; rewrite in place as theory evolves | Shipped code specs (→ `docs/`), raw run logs (→ `.agents/records/`), falsified-assumption history (→ `.agents/notes/concluded/`) |
| `.config/devcraft.toml` | Shared `devcraft` declaration of `[docs]` gate settings and `[env]` local datasets, models, binaries, and secrets | Machine-local paths (→ gitignored `.devcraft/profiles/`), raw secrets, worker-local preferences |
| `ROADMAP.md` | Agreed near-term tasks and `@owner` assignment; human-editable, agent-authorized; prune completed rows once shipped | Unagreed proposals (→ `.agents/notes/proposed/`), architectural rationale (→ `.agents/notes/implemented/`) |
| `.agents/notes/` | Durable decision and empirical conclusion records (`proposed/`, `implemented/`, `concluded/`, `rejected/`, `archived/`) | Ephemeral review dumps (→ `.agents/scratch/`), current reference specs (→ `docs/`) |
| `.agents/records/` | Bounded empirical studies (`<study-id>/README.md` + compact summaries; large artifacts stay outside git); sealed in place once `Status: concluded` | Current runnable pipeline docs (→ `docs/`), raw datasets or checkpoints |
| `.agents/scratch/` *(gitignored)* | Ephemeral session scratch and review dumps | Anything committed to git (`BD001` fails on tracked files) |

## Non-current-state tier rules

- **`docs/theory.md`**: update in place (with `docs/theory.zh.md` and `docs/theory.i18n.yaml`) when assumptions tighten or mechanisms evolve. Log falsified assumptions in `.agents/notes/concluded/<class>/YYYY-MM-DD-<slug>.md` citing the sealed study in `.agents/records/`.
- **`ROADMAP.md`**: task lines use `- [ ] <concise task> — <done condition> [— @owner] [[spec](path)]`. Only collaborator-confirmed tasks enter `## Active` or `## Up next`; move completed rows out after shipping.

## Language and i18n

- Mode: `i18n-en-zh` (`language_primary=en`).
- Exception: [basic_instruction.md](../basic_instruction.md) is excluded in [.config/devcraft.toml](../.config/devcraft.toml) and preserved verbatim in Chinese as the read-only topic prompt.

### Mirrored EN/ZH pairing (`i18n-en-zh`)

Every authored English Markdown file `foo.md` (excluding `AGENTS.md`, `CLAUDE.md`, nested `*/AGENTS.md`, `*/CLAUDE.md`, root `ROADMAP.md`, `.agents/skills/*`, and `exclude=` paths, and including active `.agents/notes/` and `.agents/records/` `.md` files) pairs with `foo.zh.md` and a sibling sidecar `foo.i18n.yaml`:

```yaml
source: foo.md
target: foo.zh.md
source_sha256: <64-hex-sha256-of-foo.md>
```

- Update `foo.md` and `foo.zh.md` in the same change so meaning stays synchronized without forcing awkward literal line-count parity.
- Refresh `source_sha256` only after semantically updating the counterpart (`BD060` fails when `foo.md` changes without updating `foo.i18n.yaml`).
- Code fences, CLI commands, and identifiers stay identical across both files.
- Root `ROADMAP.md` is exempt from `BD060` so rapid checkbox updates do not churn translation sidecars.

## Writing rules

- State current truth at `HEAD`; never copy AI-slop prose or narrate past revisions on current-state pages.
- Retrieval surface first: answer first, inventory then expand, path before concept, load-bearing facts on scan anchors.
- Preserve complete propositions (actor, timing, modality, negative guarantees, failure modes) when condensing.
- UTF-8, LF endings, no trailing whitespace, single trailing newline.

## Wordcount budgets

[.config/devcraft.toml](../.config/devcraft.toml) (`[docs.budgets]`) pins token ceilings for `AGENTS.md`, `docs/AGENTS.md`, `README.md`, `docs/architecture.md`, `docs/theory.md`, and `ROADMAP.md`. When `make docs` (`check-docs.sh`) fails on `BD010`:

1. **Relocate** content owned by a narrower tier and leave a one-line link.
2. **Condense** prose while preserving every factual proposition.
3. **Raise** the ceiling in [.config/devcraft.toml](../.config/devcraft.toml) only when required facts genuinely need the space, and justify the diff in the commit.
