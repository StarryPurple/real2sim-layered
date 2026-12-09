# AGENTS.md

`real2sim-layered` builds a layered common-sense Real2Sim agent with unified physics escalation and anomaly fallback for reconstructing dynamic 4D multi-object interactions from monocular video on MVOIK-4D. Follow [docs/AGENTS.md](docs/AGENTS.md) for documentation tiers, `i18n-en-zh` pairing, prose standards, and budgets, [docs/architecture.md](docs/architecture.md) for code boundaries and invariants, and [.config/devcraft.toml](.config/devcraft.toml) for shared documentation and local-resource contracts (`StarryPurple/devcraft`).

## Repository layout

```text
src/real2sim_layered/  Core Python package
scripts/               Environment setup (env.sh), checks (check_env.py), dataset download, VLM server
tests/                 Automated pytest suite
docs/                  Documentation contract (AGENTS.md), bilingual architecture & working theory (en + zh)
.config/devcraft.toml  Unified devcraft [docs] + [env] contract (local profiles live in gitignored .devcraft/)
ROADMAP.md             Agreed near-term task board (human-editable; agent edits require authorization)
basic_instruction.md   Original Chinese course/research topic brief (read-only reference)
.agents/notes/         Durable decision and conclusion records; archived/ is SHA-256 sealed
.agents/records/       Bounded empirical study records (large artifacts remain outside git)
```

## Commands

```sh
make check          # Run lint, devcraft docs gate, env-contract validation, and tests
make format         # Format Python (ruff) and authored Bash scripts (shfmt)
make lint           # Run read-only code checks (ruff, pyright, tach, ast-grep, vulture, deptry, devcraft bash-check, shfmt -d, shellcheck, gitleaks)
make docs           # Run devcraft docs gate (${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh)
make env-validate   # Validate .config/devcraft.toml [env] statically via devcraft env gate
make test           # Run pytest test suite
make check-env      # Verify GPU PyTorch, headless MuJoCo EGL, and headless Blender 4.2
```

## Standing rules

- **Current-state bilingual docs (`i18n-en-zh`)**: update affected `README.md`, current-state `docs/`, and their `.zh.md` + `.i18n.yaml` counterparts in the same change as code edits. Apply `prose-standard` (no CoT leakage, change narration, or defensive filler).
- **One home per fact**: place every fact in its canonical tier ([docs/AGENTS.md](docs/AGENTS.md)) and link everywhere else.
- **Working theory vs. shipped code**: [docs/theory.md](docs/theory.md) (and [docs/theory.zh.md](docs/theory.zh.md)) hold the living research formulation and hypotheses; source code and shipped `docs/` own `HEAD` behavior.
- **Local resources and secrets (`devcraft-env`)**: declare shared local dependencies in [.config/devcraft.toml](.config/devcraft.toml) (`[env]`); bind machine-local paths/secrets via `env-bind` into gitignored `.devcraft/profiles/` and check runtime readiness via `env-doctor` (never wire machine-local `env-doctor` into pre-commit or CI).
- **Notes, records, and scratch**: keep `.agents/scratch/` untracked (`BD001`). Record durable decisions in [.agents/notes/](.agents/notes/README.md) and bounded experiment runs in [.agents/records/](.agents/records/README.md); sealed files in `.agents/notes/archived/` and concluded studies are frozen.
- **Roadmap discipline**: never add, reword, or reassign rows in [ROADMAP.md](ROADMAP.md) without explicit collaborator authorization; tick `[x]` only on a uniquely matched assigned row after verifying its done condition.
- **Code health and devcraft skills**: read [docs/architecture.md](docs/architecture.md) before introducing new modules or changing dependencies. Use `codebase-review` on substantive diffs, `codebase-gc` periodically for entropy cleanup, `doc-garden` / `doc-verify` for documentation upkeep, and `devcraft-audit` / `devcraft-reconcile` for harness governance.
- **No physics-bypassing contact fitting**: never force 3D contact, off-ray shifts, artificial penetration, collision muting, or trajectory locking from 2D adjacency or "should touch" assumptions; enforce calibrated ray consistency and physics-first contact resolution ([docs/architecture.md](docs/architecture.md)).
- **Verify before finishing**: run `make check` (and `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh --probes` when editing docs); report only commands actually executed.
