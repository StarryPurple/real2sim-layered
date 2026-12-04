"""Tests for better-env profile bindings and RuntimeConfig.from_env resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from real2sim_layered.schemas import RuntimeConfig, load_better_env_bindings, load_hf_token

_ENV_KEYS_TO_CLEAR = (
    "BETTER_ENV_PROFILE",
    "BETTER_ENV_PROFILE_FILE",
    "MVOIK4D_ROOT",
    "REAL2SIM_OUTPUTS",
    "VLM_BASE_URL",
    "VLM_API_KEY",
    "OPENAI_API_KEY",
    "HF_TOKEN",
    "REAL2SIM_ROOT",
)


@pytest.fixture(autouse=True)
def _clean_better_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS_TO_CLEAR:
        monkeypatch.delenv(key, raising=False)


def _write_file(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_local_path_binding_resolves_mvoik4d_root_and_enforces_markers(tmp_path: Path) -> None:
    _write_file(
        tmp_path / "env-contract.toml",
        """\
schema_version = 1

[resources.mvoik4d_root]
type = "directory"
consumer_key = "MVOIK4D_ROOT"
markers = ["with_gt"]
""",
    )
    _write_file(
        tmp_path / ".better-env" / "profiles" / "default.toml",
        """\
schema_version = 1
base_dir = "repo"

[bindings.mvoik4d_root]
strategy = "local-path"
path = "datasets/MVOIK-4D"
""",
    )

    dataset_dir = tmp_path / "datasets" / "MVOIK-4D"

    with pytest.raises(ValueError, match="BE015"):
        load_better_env_bindings(tmp_path)
    with pytest.raises(ValueError, match="BE015"):
        RuntimeConfig.from_env(project_root=tmp_path)

    dataset_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="BE018"):
        load_better_env_bindings(tmp_path)
    with pytest.raises(ValueError, match="BE018"):
        RuntimeConfig.from_env(project_root=tmp_path)

    (dataset_dir / "with_gt").mkdir()
    bindings = load_better_env_bindings(tmp_path)
    assert bindings == {"MVOIK4D_ROOT": str(dataset_dir.resolve())}

    cfg = RuntimeConfig.from_env(project_root=tmp_path)
    assert cfg.dataset_root == dataset_dir.resolve()


def test_dotenv_strategy_reads_secrets_as_static_data_without_leak(tmp_path: Path) -> None:
    hf_secret = "hf_super_secret_token_98765"
    vlm_secret = "vlm_super_secret_key_54321"

    _write_file(
        tmp_path / "env-contract.toml",
        """\
schema_version = 1

[resources.hf_token]
type = "string"
sensitive = true
consumer_key = "HF_TOKEN"

[resources.vlm_api_key]
type = "string"
sensitive = true
consumer_key = "VLM_API_KEY"
""",
    )
    _write_file(
        tmp_path / ".env.secrets",
        f'export HF_TOKEN={hf_secret}\nVLM_API_KEY="{vlm_secret}"\n',
    )
    _write_file(
        tmp_path / ".better-env" / "profiles" / "default.toml",
        """\
schema_version = 1
base_dir = "repo"

[bindings.hf_token]
strategy = "dotenv"
file = ".env.secrets"
key = "HF_TOKEN"

[bindings.vlm_api_key]
strategy = "dotenv"
file = ".env.secrets"
key = "VLM_API_KEY"
""",
    )

    bindings = load_better_env_bindings(tmp_path)
    assert bindings["HF_TOKEN"] == hf_secret
    assert bindings["VLM_API_KEY"] == vlm_secret

    cfg = RuntimeConfig.from_env(project_root=tmp_path)
    assert cfg.vlm.api_key == vlm_secret
    assert load_hf_token(repo_root=tmp_path) == hf_secret

    # Secrets must be read strictly as static data without mutating process os.environ.
    assert "HF_TOKEN" not in os.environ
    assert "VLM_API_KEY" not in os.environ

    # Failure diagnostics must never echo secret values from dotenv.
    _write_file(
        tmp_path / "env-contract.toml",
        """\
schema_version = 1

[resources.hf_token]
type = "file"
sensitive = true
consumer_key = "HF_TOKEN"

[resources.vlm_api_key]
type = "string"
sensitive = true
consumer_key = "VLM_API_KEY"
""",
    )
    with pytest.raises(ValueError, match="BE015") as exc_info:
        load_better_env_bindings(tmp_path)
    assert hf_secret not in str(exc_info.value)
    assert vlm_secret not in str(exc_info.value)


def test_ambient_strategy_reads_env_var_via_monkeypatch(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _write_file(
        tmp_path / "env-contract.toml",
        """\
schema_version = 1

[resources.vlm_base_url]
type = "string"
consumer_key = "VLM_BASE_URL"

[resources.vlm_api_key]
type = "string"
sensitive = true
consumer_key = "VLM_API_KEY"
""",
    )
    _write_file(
        tmp_path / ".better-env" / "profiles" / "default.toml",
        """\
schema_version = 1

[bindings.vlm_base_url]
strategy = "ambient"
var = "TEST_AMBIENT_VLM_URL"

[bindings.vlm_api_key]
strategy = "ambient"
var = "TEST_AMBIENT_VLM_KEY"
""",
    )

    monkeypatch.delenv("TEST_AMBIENT_VLM_URL", raising=False)
    monkeypatch.delenv("TEST_AMBIENT_VLM_KEY", raising=False)
    assert load_better_env_bindings(tmp_path) == {}

    monkeypatch.setenv("TEST_AMBIENT_VLM_URL", "http://127.0.0.1:9123/v1")
    monkeypatch.setenv("TEST_AMBIENT_VLM_KEY", "ambient-vlm-secret")

    bindings = load_better_env_bindings(tmp_path)
    assert bindings == {
        "VLM_BASE_URL": "http://127.0.0.1:9123/v1",
        "VLM_API_KEY": "ambient-vlm-secret",
    }

    cfg = RuntimeConfig.from_env(project_root=tmp_path)
    assert cfg.vlm.base_url == "http://127.0.0.1:9123/v1"
    assert cfg.vlm.api_key == "ambient-vlm-secret"


def test_profile_name_and_profile_file_conflict_raises_be002(tmp_path: Path) -> None:
    _write_file(
        tmp_path / "env-contract.toml",
        """\
schema_version = 1

[resources.vlm_base_url]
type = "string"
consumer_key = "VLM_BASE_URL"
""",
    )
    custom_profile = _write_file(
        tmp_path / "custom.toml",
        """\
schema_version = 1

[bindings.vlm_base_url]
strategy = "ambient"
var = "UNSET_VAR"
""",
    )

    with pytest.raises(ValueError, match="BE002"):
        load_better_env_bindings(
            tmp_path,
            profile_name="default",
            profile_file=custom_profile,
        )
    with pytest.raises(ValueError, match="BE002"):
        RuntimeConfig.from_env(
            project_root=tmp_path,
            profile_name="default",
            profile_file=custom_profile,
        )

    assert load_better_env_bindings(tmp_path, profile_file=custom_profile) == {}
