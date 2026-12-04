SHELL := /usr/bin/env bash
.SHELLFLAGS := -euo pipefail -c

PYTHON := .venv/bin/python
RUFF := .venv/bin/ruff
PYTEST := .venv/bin/pytest
VULTURE := .venv/bin/vulture
DEPTRY := .venv/bin/deptry
AST_GREP := .venv/bin/ast-grep
SHELL_SCRIPTS := scripts/env.sh
DEVCRAFT_HOME ?= $(HOME)/.local/share/devcraft
DOCS_GATE := $(DEVCRAFT_HOME)/gates/check-docs.sh
BASH_GATE := $(DEVCRAFT_HOME)/gates/check-bash.sh
ENV_GATE := $(DEVCRAFT_HOME)/gates/check-env.sh

.PHONY: help format lint docs env-validate test check check-env hooks

help:
	@echo "Targets:"
	@echo "  make format        Format Python (ruff) and authored shell scripts (shfmt)"
	@echo "  make lint          Run read-only code checks (ruff, pyright, tach, ast-grep, vulture, deptry, bash-check, shfmt -d, shellcheck, gitleaks)"
	@echo "  make docs          Run devcraft better-docs gate (check-docs.sh)"
	@echo "  make env-validate  Validate env-contract.toml statically via devcraft better-env gate"
	@echo "  make test          Run pytest test suite"
	@echo "  make check         Run full verification (lint + docs + env-validate + test)"
	@echo "  make check-env     Verify PyTorch CUDA, MuJoCo EGL, and Blender 4.2"
	@echo "  make hooks         Install prek git hooks"

format:
	$(RUFF) format src scripts tests
	shfmt -w -i 2 -ci $(SHELL_SCRIPTS)

lint:
	$(RUFF) format --check src scripts tests
	$(RUFF) check src scripts tests
	pyright
	tach check
	$(AST_GREP) scan --error
	$(VULTURE)
	$(DEPTRY) src scripts
	@test -x "$(BASH_GATE)" || { echo "Missing devcraft gate at $(BASH_GATE). Install StarryPurple/devcraft (rev 81bb0e7) or set DEVCRAFT_HOME." >&2; exit 2; }
	$(BASH_GATE) --root .
	shfmt -d -i 2 -ci $(SHELL_SCRIPTS)
	shellcheck $(SHELL_SCRIPTS)
	gitleaks git --no-banner --redact

docs:
	@test -x "$(DOCS_GATE)" || { echo "Missing devcraft gate at $(DOCS_GATE). Install StarryPurple/devcraft (rev 81bb0e7) or set DEVCRAFT_HOME." >&2; exit 2; }
	$(DOCS_GATE) --root .

env-validate:
	@test -x "$(ENV_GATE)" || { echo "Missing devcraft gate at $(ENV_GATE). Install StarryPurple/devcraft (rev 81bb0e7) or set DEVCRAFT_HOME." >&2; exit 2; }
	$(ENV_GATE) validate-contract --repo-root .

test:
	$(PYTEST)

check: lint docs env-validate test

check-env:
	source scripts/env.sh && $(PYTHON) scripts/check_env.py

hooks:
	prek install
