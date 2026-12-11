SHELL := /usr/bin/env bash
.SHELLFLAGS := -euo pipefail -c

PYTHON := .venv/bin/python
RUFF := .venv/bin/ruff
PYRIGHT := .venv/bin/pyright
TACH := .venv/bin/tach
PYTEST := .venv/bin/pytest
VULTURE := .venv/bin/vulture
DEPTRY := .venv/bin/deptry
AST_GREP := .venv/bin/ast-grep
SHELL_SCRIPTS := scripts/env.sh scripts/slc_node.sh
CHECK_JOBS ?= 8
CHECK_MAKE_FLAGS ?= -j$(CHECK_JOBS) -Otarget --no-print-directory
DEVCRAFT_HOME ?= $(HOME)/.local/share/devcraft
DOCS_GATE := $(DEVCRAFT_HOME)/gates/check-docs.sh
BASH_GATE := $(DEVCRAFT_HOME)/gates/check-bash.sh
ENV_GATE := $(DEVCRAFT_HOME)/gates/check-env.sh

LINT_TARGETS := lint-ruff lint-pyright lint-static lint-shell lint-secrets
CHECK_TARGETS := $(LINT_TARGETS) docs env-validate test

.PHONY: help format lint $(LINT_TARGETS) docs env-validate test check check-env hooks

help:
	@echo "Targets:"
	@echo "  make format        Format Python (ruff) and authored shell scripts (shfmt)"
	@echo "  make lint          Run read-only code checks in parallel (CHECK_JOBS=$(CHECK_JOBS))"
	@echo "  make docs          Run devcraft docs gate (check-docs.sh)"
	@echo "  make env-validate  Validate .config/devcraft.toml [env] statically via devcraft env gate"
	@echo "  make test          Run pytest test suite"
	@echo "  make check         Run full verification in parallel (lint + docs + env-validate + test; CHECK_JOBS=$(CHECK_JOBS))"
	@echo "  make check-env     Verify PyTorch CUDA, MuJoCo EGL, and Blender 4.2"
	@echo "  make hooks         Install prek git hooks"

format:
	$(RUFF) format src scripts tests
	shfmt -w -i 2 -ci $(SHELL_SCRIPTS)

lint-ruff:
	$(RUFF) format --check src scripts tests
	$(RUFF) check src scripts tests

lint-pyright:
	$(PYRIGHT)

lint-static:
	$(TACH) check
	$(AST_GREP) scan --error
	$(VULTURE)
	$(DEPTRY) src scripts

lint-shell:
	@test -x "$(BASH_GATE)" || { echo "Missing devcraft gate at $(BASH_GATE). Install StarryPurple/devcraft (rev 225a191) or set DEVCRAFT_HOME." >&2; exit 2; }
	$(BASH_GATE) --root .
	shfmt -d -i 2 -ci $(SHELL_SCRIPTS)
	shellcheck $(SHELL_SCRIPTS)

lint-secrets:
	gitleaks git --no-banner --redact

lint:
	$(MAKE) $(CHECK_MAKE_FLAGS) $(LINT_TARGETS)

docs:
	@test -x "$(DOCS_GATE)" || { echo "Missing devcraft gate at $(DOCS_GATE). Install StarryPurple/devcraft (rev 225a191) or set DEVCRAFT_HOME." >&2; exit 2; }
	$(DOCS_GATE) --root .

env-validate:
	@test -x "$(ENV_GATE)" || { echo "Missing devcraft gate at $(ENV_GATE). Install StarryPurple/devcraft (rev 225a191) or set DEVCRAFT_HOME." >&2; exit 2; }
	$(ENV_GATE) validate-contract --repo-root .

test:
	$(PYTEST)

check:
	$(MAKE) $(CHECK_MAKE_FLAGS) $(CHECK_TARGETS)

check-env:
	source scripts/env.sh && $(PYTHON) scripts/check_env.py

hooks:
	prek install
