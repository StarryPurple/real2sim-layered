"""Tests for devcraft env profile bindings and RuntimeConfig.from_env resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from real2sim_layered.schemas import RuntimeConfig, load_devcraft_env_bindings, load_hf_token

_ENV_KEYS_TO_CLEAR = (
    "DEVCRAFT_ENV_PROFILE",
    "DEVCRAFT_ENV_PROFILE_FILE",
    "MVOIK4D_ROOT",
    "REAL2SIM_OUTPUTS",
    "VLM_BASE_URL",
    "VLM_API_KEY",
    "OPENAI_API_KEY",
    "HF_TOKEN",
    "REAL2SIM_ROOT",
)


@pytest.fixture(autouse=True)
def _clean_devcraft_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS_TO_CLEAR:
        monkeypatch.delenv(key, raising=False)


def _write_file(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_local_path_binding_resolves_mvoik4d_root_and_enforces_markers(tmp_path: Path) -> None:
    _write_file(
        tmp_path / ".config" / "devcraft.toml",
        """\
schema_version = 1

[env.resources.mvoik4d_root]
type = "directory"
required = true
sensitive = false
consumer_key = "MVOIK4D_ROOT"
markers = ["with_gt"]
""",
    )
    _write_file(
        tmp_path / ".devcraft" / "profiles" / "default.toml",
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
        load_devcraft_env_bindings(tmp_path)
    with pytest.raises(ValueError, match="BE015"):
        RuntimeConfig.from_env(project_root=tmp_path)

    dataset_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="BE018"):
        load_devcraft_env_bindings(tmp_path)
    with pytest.raises(ValueError, match="BE018"):
        RuntimeConfig.from_env(project_root=tmp_path)

    (dataset_dir / "with_gt").mkdir()
    bindings = load_devcraft_env_bindings(tmp_path)
    assert bindings == {"MVOIK4D_ROOT": str(dataset_dir.resolve())}

    cfg = RuntimeConfig.from_env(project_root=tmp_path)
    assert cfg.dataset_root == dataset_dir.resolve()


def test_dotenv_strategy_reads_secrets_as_static_data_without_leak(tmp_path: Path) -> None:
    hf_secret = "hf_super_secret_token_98765"
    vlm_secret = "vlm_super_secret_key_54321"

    _write_file(
        tmp_path / ".config" / "devcraft.toml",
        """\
schema_version = 1

[env.resources.hf_token]
type = "string"
required = false
sensitive = true
consumer_key = "HF_TOKEN"

[env.resources.vlm_api_key]
type = "string"
required = false
sensitive = true
consumer_key = "VLM_API_KEY"
""",
    )
    _write_file(
        tmp_path / ".env.secrets",
        f'export HF_TOKEN={hf_secret}\nVLM_API_KEY="{vlm_secret}"\n',
    )
    _write_file(
        tmp_path / ".devcraft" / "profiles" / "default.toml",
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

    bindings = load_devcraft_env_bindings(tmp_path)
    assert bindings["HF_TOKEN"] == hf_secret
    assert bindings["VLM_API_KEY"] == vlm_secret

    cfg = RuntimeConfig.from_env(project_root=tmp_path)
    assert cfg.vlm.api_key == vlm_secret
    assert load_hf_token(repo_root=tmp_path) == hf_secret

    # Secrets must be read strictly as static data without mutating process os.environ.
    assert "HF_TOKEN" not in os.environ
    assert "VLM_API_KEY" not in os.environ

    # Syntax errors in dotenv must fail closed (BE013) without echoing line content.
    _write_file(tmp_path / ".env.secrets", f'HF_TOKEN="{hf_secret}\n')
    with pytest.raises(ValueError, match="BE013") as syntax_exc:
        load_devcraft_env_bindings(tmp_path)
    assert hf_secret not in str(syntax_exc.value)

    # Failure diagnostics must never echo secret values from dotenv.
    _write_file(
        tmp_path / ".env.secrets",
        f'export HF_TOKEN={hf_secret}\nVLM_API_KEY="{vlm_secret}"\n',
    )
    _write_file(
        tmp_path / ".config" / "devcraft.toml",
        """\
schema_version = 1

[env.resources.hf_token]
type = "file"
required = false
sensitive = true
consumer_key = "HF_TOKEN"

[env.resources.vlm_api_key]
type = "string"
required = false
sensitive = true
consumer_key = "VLM_API_KEY"
""",
    )
    with pytest.raises(ValueError, match="BE015") as exc_info:
        load_devcraft_env_bindings(tmp_path)
    assert hf_secret not in str(exc_info.value)
    assert vlm_secret not in str(exc_info.value)


def test_ambient_strategy_enforces_be011_and_explicit_base_path(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _write_file(
        tmp_path / ".config" / "devcraft.toml",
        """\
schema_version = 1

[env.resources.vlm_base_url]
type = "string"
required = false
sensitive = false
consumer_key = "VLM_BASE_URL"

[env.resources.mvoik4d_root]
type = "directory"
required = false
sensitive = false
consumer_key = "MVOIK4D_ROOT"
markers = ["with_gt"]
""",
    )
    _write_file(
        tmp_path / ".devcraft" / "profiles" / "default.toml",
        """\
schema_version = 1
base_dir = "repo"

[bindings.vlm_base_url]
strategy = "ambient"
var = "TEST_AMBIENT_VLM_URL"

[bindings.mvoik4d_root]
strategy = "ambient"
var = "TEST_AMBIENT_MVOIK_DIR"
""",
    )

    monkeypatch.delenv("TEST_AMBIENT_VLM_URL", raising=False)
    monkeypatch.delenv("TEST_AMBIENT_MVOIK_DIR", raising=False)
    with pytest.raises(ValueError, match="BE011"):
        load_devcraft_env_bindings(tmp_path)

    dataset_dir = tmp_path / "rel_data"
    (dataset_dir / "with_gt").mkdir(parents=True)
    monkeypatch.setenv("TEST_AMBIENT_VLM_URL", "http://127.0.0.1:9123/v1")
    monkeypatch.setenv("TEST_AMBIENT_MVOIK_DIR", "rel_data")

    bindings = load_devcraft_env_bindings(tmp_path)
    assert bindings == {
        "VLM_BASE_URL": "http://127.0.0.1:9123/v1",
        "MVOIK4D_ROOT": str(dataset_dir.resolve()),
    }

    cfg = RuntimeConfig.from_env(project_root=tmp_path)
    assert cfg.vlm.base_url == "http://127.0.0.1:9123/v1"
    assert cfg.dataset_root == dataset_dir.resolve()


def test_profile_selection_precedence_and_conflict_be002(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _write_file(
        tmp_path / ".config" / "devcraft.toml",
        """\
schema_version = 1

[env.resources.vlm_base_url]
type = "string"
required = false
sensitive = false
consumer_key = "VLM_BASE_URL"
""",
    )
    _write_file(
        tmp_path / ".devcraft" / "profiles" / "named.toml",
        """\
schema_version = 1

[bindings.vlm_base_url]
strategy = "ambient"
var = "NAMED_PROFILE_URL"
""",
    )
    env_profile = _write_file(
        tmp_path / "env_profile.toml",
        """\
schema_version = 1

[bindings.vlm_base_url]
strategy = "ambient"
var = "ENV_FILE_URL"
""",
    )

    monkeypatch.setenv("DEVCRAFT_ENV_PROFILE_FILE", str(env_profile))
    monkeypatch.setenv("NAMED_PROFILE_URL", "http://named.local/v1")
    monkeypatch.setenv("ENV_FILE_URL", "http://envfile.local/v1")

    with pytest.raises(ValueError, match="BE002"):
        load_devcraft_env_bindings(tmp_path, profile_name="named", profile_file=env_profile)

    # Explicit profile_name takes precedence over DEVCRAFT_ENV_PROFILE_FILE.
    assert load_devcraft_env_bindings(tmp_path, profile_name="named") == {
        "VLM_BASE_URL": "http://named.local/v1"
    }
    assert load_devcraft_env_bindings(tmp_path) == {"VLM_BASE_URL": "http://envfile.local/v1"}


def test_fail_closed_schema_required_binding_and_fs_codes(tmp_path: Path) -> None:
    # Unsupported resource fields (e.g., verify_hash) must fail closed with BE002.
    _write_file(
        tmp_path / ".config" / "devcraft.toml",
        """\
schema_version = 1

[env.resources.asset]
type = "file"
required = false
sensitive = false
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
verify_hash = true
""",
    )
    _write_file(
        tmp_path / ".devcraft" / "profiles" / "default.toml",
        "schema_version = 1\n[bindings]\n",
    )
    with pytest.raises(ValueError, match="BE002"):
        load_devcraft_env_bindings(tmp_path)

    # Unbound required resource must raise BE010; unbound optional is skipped.
    _write_file(
        tmp_path / ".config" / "devcraft.toml",
        """\
schema_version = 1

[env.resources.mvoik4d_root]
type = "directory"
required = true
sensitive = false
consumer_key = "MVOIK4D_ROOT"

[env.resources.optional_url]
type = "string"
required = false
sensitive = false
consumer_key = "VLM_BASE_URL"
""",
    )
    with pytest.raises(ValueError, match="BE010"):
        load_devcraft_env_bindings(tmp_path)

    # Broken symlink raises BE016; wrong filesystem type raises BE017.
    _write_file(
        tmp_path / ".devcraft" / "profiles" / "default.toml",
        """\
schema_version = 1
base_dir = "repo"

[bindings.mvoik4d_root]
strategy = "local-path"
path = "target_entry"
""",
    )
    broken_link = tmp_path / "target_entry"
    broken_link.symlink_to(tmp_path / "nonexistent_target")
    with pytest.raises(ValueError, match="BE016"):
        load_devcraft_env_bindings(tmp_path)

    broken_link.unlink()
    _write_file(broken_link, "not a directory")
    with pytest.raises(ValueError, match="BE017"):
        load_devcraft_env_bindings(tmp_path)
