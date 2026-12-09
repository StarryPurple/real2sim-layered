"""Single-source runtime, VLM, proxy, devcraft env profile, and external-binary loader."""

from __future__ import annotations

import os
import re
import shutil
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_PROFILE_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


_ALLOWED_CONTRACT_ROOT_KEYS = frozenset({"schema_version", "docs", "env"})
_ALLOWED_ENV_KEYS = frozenset({"consumer", "resources"})
_ALLOWED_PROFILE_KEYS = frozenset({"schema_version", "base_dir", "bindings", "staging"})
_SUPPORTED_RESOURCE_TYPES = frozenset({"string", "file", "directory"})
_SUPPORTED_RESOURCE_FIELDS = frozenset(
    {
        "type",
        "required",
        "sensitive",
        "role",
        "consumer_key",
        "description",
        "markers",
        "upstream",
        "revision",
    }
)
_SUPPORTED_BINDING_KEYS: dict[str, frozenset[str]] = {
    "ambient": frozenset({"strategy", "var"}),
    "dotenv": frozenset({"strategy", "file", "key"}),
    "local-path": frozenset({"strategy", "path"}),
}


def _parse_dotenv_value(val_stripped: str, lineno: int, *, strict: bool) -> str:
    if val_stripped and val_stripped[0] in {"'", '"'}:
        if len(val_stripped) >= 2 and val_stripped[-1] == val_stripped[0]:
            return val_stripped[1:-1]
        if strict:
            raise ValueError(f"BE013: dotenv syntax error at line {lineno}.")
    return val_stripped.split(" #", 1)[0].strip()


def _parse_dotenv_line(raw_line: str, lineno: int, *, strict: bool) -> tuple[str, str] | None:
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[len("export ") :].strip()
    if "=" not in line:
        if strict:
            raise ValueError(f"BE013: dotenv syntax error at line {lineno}.")
        return None
    key, val = line.split("=", 1)
    cleaned_key = key.strip()
    if not cleaned_key:
        if strict:
            raise ValueError(f"BE013: dotenv syntax error at line {lineno}.")
        return None
    cleaned_val = _parse_dotenv_value(val.strip(), lineno, strict=strict)
    return (cleaned_key, cleaned_val) if cleaned_val else None


def parse_dotenv(env_file: Path, *, strict: bool = False) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a local .env file as static data without mutating os.environ."""
    if not env_file.is_file():
        if strict:
            raise ValueError("BE012: bound dotenv file is missing or unreadable.")
        return {}
    try:
        raw_text = env_file.read_text(encoding="utf-8").lstrip("\ufeff")
    except OSError as exc:
        if strict:
            raise ValueError("BE012: bound dotenv file is missing or unreadable.") from exc
        return {}
    values: dict[str, str] = {}
    for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
        parsed = _parse_dotenv_line(raw_line, lineno, strict=strict)
        if parsed is not None:
            values[parsed[0]] = parsed[1]
    return values


def _is_schema_v1(doc: dict[str, Any]) -> bool:
    version = doc.get("schema_version")
    return isinstance(version, int) and not isinstance(version, bool) and version == 1


def _named_profile_path(repo_root: Path, name: str) -> Path | None:
    if not _PROFILE_NAME_RE.match(name):
        raise ValueError(f"BE002: invalid DEVCRAFT_ENV_PROFILE name '{name}'.")
    candidate = repo_root / ".devcraft" / "profiles" / f"{name}.toml"
    return candidate if candidate.is_file() else None


def _select_devcraft_env_profile_path(
    repo_root: Path,
    profile_name: str | None = None,
    profile_file: Path | None = None,
) -> Path | None:
    if profile_name and profile_file:
        raise ValueError("BE002: supply either profile_name or profile_file, not both.")
    if profile_file is not None:
        return profile_file
    if profile_name is not None:
        return _named_profile_path(repo_root, profile_name)
    env_file = os.environ.get("DEVCRAFT_ENV_PROFILE_FILE", "").strip()
    if env_file:
        return Path(env_file).expanduser()
    env_name = os.environ.get("DEVCRAFT_ENV_PROFILE", "").strip() or "default"
    return _named_profile_path(repo_root, env_name)


def _validate_resource_spec(resource_id: str, spec: Any) -> tuple[str, bool, list[str]]:
    if not isinstance(spec, dict) or not set(spec).issubset(_SUPPORTED_RESOURCE_FIELDS):
        raise ValueError(f"BE002: unsupported fields in resource '{resource_id}'.")
    res_type = spec.get("type")
    required = spec.get("required")
    sensitive = spec.get("sensitive")
    if (
        res_type not in _SUPPORTED_RESOURCE_TYPES
        or not isinstance(required, bool)
        or not isinstance(sensitive, bool)
    ):
        raise ValueError(
            f"BE002: invalid type, required, or sensitive in resource '{resource_id}'."
        )
    raw_markers = spec.get("markers", [])
    if raw_markers and res_type != "directory":
        raise ValueError(f"BE002: markers are valid only for directory resource '{resource_id}'.")
    if not isinstance(raw_markers, list) or not all(isinstance(m, str) and m for m in raw_markers):
        raise ValueError(f"BE002: invalid markers list in resource '{resource_id}'.")
    for marker in raw_markers:
        marker_path = Path(marker)
        if marker_path.is_absolute() or ".." in marker_path.parts:
            raise ValueError(f"BE002: invalid marker path '{marker}' in resource '{resource_id}'.")
    return str(res_type), required, raw_markers


def _validate_fs_target(
    target: Path,
    resource_id: str,
    res_type: str,
    markers: list[str],
) -> None:
    if target.is_symlink() and not target.exists():
        raise ValueError(f"BE016: bound {res_type} for '{resource_id}' is a broken symlink.")
    if not target.exists():
        raise ValueError(f"BE015: bound {res_type} for '{resource_id}' does not exist.")
    if res_type == "directory":
        if not target.is_dir():
            raise ValueError(f"BE017: bound directory for '{resource_id}' is not a directory.")
        dir_resolved = target.resolve()
        for marker in markers:
            marker_target = (target / marker).resolve()
            if not marker_target.is_relative_to(dir_resolved) or not marker_target.exists():
                raise ValueError(
                    f"BE018: missing required directory marker '{marker}' for resource '{resource_id}'."
                )
    elif res_type == "file" and not target.is_file():
        raise ValueError(f"BE017: bound file for '{resource_id}' is not a regular file.")


def _resolve_raw_binding_value(
    binding: Any,
    base_path: Path,
    resource_id: str,
    res_type: str,
) -> str:
    if not isinstance(binding, dict):
        raise ValueError(f"BE002: binding for '{resource_id}' must be a table.")
    strategy = str(binding.get("strategy", "")).strip()
    expected_keys = _SUPPORTED_BINDING_KEYS.get(strategy)
    if expected_keys is None or set(binding) != expected_keys:
        raise ValueError(f"BE002: unsupported strategy or keys for resource '{resource_id}'.")
    if strategy == "ambient":
        var_name = str(binding.get("var", "")).strip()
        if not var_name:
            raise ValueError(f"BE002: missing ambient var for resource '{resource_id}'.")
        val = os.environ.get(var_name, "").strip()
        if not val:
            raise ValueError(f"BE011: ambient variable for '{resource_id}' is unset or empty.")
        return val
    if strategy == "dotenv":
        raw_file = str(binding.get("file", "")).strip()
        key = str(binding.get("key", "")).strip()
        if not raw_file or not key:
            raise ValueError(f"BE002: missing dotenv file or key for resource '{resource_id}'.")
        dotenv_path = Path(raw_file).expanduser()
        if not dotenv_path.is_absolute():
            dotenv_path = base_path / dotenv_path
        val = parse_dotenv(dotenv_path, strict=True).get(key, "").strip()
        if not val:
            raise ValueError(f"BE014: dotenv key for '{resource_id}' is missing or empty.")
        return val
    if res_type not in {"file", "directory"}:
        raise ValueError(f"BE002: local-path is invalid for string resource '{resource_id}'.")
    raw_path = str(binding.get("path", "")).strip()
    if not raw_path:
        raise ValueError(f"BE002: missing local-path value for resource '{resource_id}'.")
    return raw_path


def _resolve_profile_binding(
    binding: Any,
    base_path: Path,
    resource_id: str,
    res_type: str,
    markers: list[str],
) -> str:
    resolved = _resolve_raw_binding_value(binding, base_path, resource_id, res_type)
    if res_type in {"directory", "file"}:
        target = Path(resolved).expanduser()
        if not target.is_absolute():
            target = base_path / target
        _validate_fs_target(target, resource_id, res_type, markers)
        return str(target.resolve())
    return resolved


def load_devcraft_env_bindings(
    repo_root: Path,
    *,
    profile_name: str | None = None,
    profile_file: Path | None = None,
) -> dict[str, str]:
    """Resolve consumer_key -> value from .config/devcraft.toml [env] + .devcraft profile."""
    contract_path = repo_root / ".config" / "devcraft.toml"
    profile_path = _select_devcraft_env_profile_path(repo_root, profile_name, profile_file)
    if not contract_path.is_file() or profile_path is None or not profile_path.is_file():
        return {}

    contract = tomllib.loads(contract_path.read_text(encoding="utf-8"))
    profile = tomllib.loads(profile_path.read_text(encoding="utf-8"))
    if not _is_schema_v1(contract) or not _is_schema_v1(profile):
        raise ValueError("BE001: unsupported schema_version in .config/devcraft.toml or profile.")
    if not set(contract).issubset(_ALLOWED_CONTRACT_ROOT_KEYS):
        raise ValueError("BE002: unsupported top-level keys in .config/devcraft.toml.")
    if not set(profile).issubset(_ALLOWED_PROFILE_KEYS):
        raise ValueError("BE002: unsupported top-level keys in local profile.")

    env_table = contract.get("env")
    if env_table is None:
        return {}
    if not isinstance(env_table, dict) or not set(env_table).issubset(_ALLOWED_ENV_KEYS):
        raise ValueError("BE002: invalid [env] table in .config/devcraft.toml.")

    base_mode = str(profile.get("base_dir", "repo"))
    if base_mode not in {"repo", "profile"}:
        raise ValueError(f"BE002: unsupported base_dir '{base_mode}' in local profile.")
    base_path = profile_path.parent.resolve() if base_mode == "profile" else repo_root.resolve()
    resources = env_table.get("resources")
    bindings = profile.get("bindings", {})
    if not isinstance(resources, dict) or not isinstance(bindings, dict):
        raise ValueError("BE002: invalid resources or bindings table.")

    resolved_map: dict[str, str] = {}
    for res_id, spec in resources.items():
        res_type, required, markers = _validate_resource_spec(res_id, spec)
        if res_id not in bindings:
            if required:
                raise ValueError(f"BE010: required resource '{res_id}' has no binding.")
            continue
        consumer_key = str(spec.get("consumer_key") or res_id)
        resolved_map[consumer_key] = _resolve_profile_binding(
            bindings[res_id],
            base_path=base_path,
            resource_id=res_id,
            res_type=res_type,
            markers=markers,
        )
    return resolved_map


def _resolve_setting(
    key: str,
    dotenv: dict[str, str],
    default: str,
    profile_values: dict[str, str] | None = None,
) -> str:
    if profile_values and key in profile_values and profile_values[key].strip():
        return profile_values[key].strip()
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return dotenv.get(key, default)


def load_hf_token(env_file: Path | None = None, repo_root: Path | None = None) -> str | None:
    """Load HF_TOKEN from devcraft env profile, environment, or local .env without echoing it."""
    root = (repo_root or Path(os.environ.get("REAL2SIM_ROOT", "."))).resolve()
    profile_vals = load_devcraft_env_bindings(root)
    dotenv = parse_dotenv(env_file) if env_file is not None else {}
    token = _resolve_setting("HF_TOKEN", dotenv, "", profile_values=profile_vals)
    return token or None


def clear_proxy_env() -> None:
    """Remove proxy environment variables so HuggingFace/local requests connect directly."""
    for key in _PROXY_ENV_KEYS:
        os.environ.pop(key, None)


def resolve_blender_bin(configured: str | None = None, repo_root: Path | None = None) -> str:
    """Resolve Blender 4.2 executable from arg, devcraft env profile, BLENDER_BIN, or PATH."""
    root = (repo_root or Path(os.environ.get("REAL2SIM_ROOT", "."))).resolve()
    profile_vals = load_devcraft_env_bindings(root)
    blender_bin = (
        configured
        or profile_vals.get("BLENDER_BIN")
        or os.environ.get("BLENDER_BIN")
        or shutil.which("blender")
    )
    if not blender_bin:
        raise RuntimeError(
            "BLENDER_BIN is not set and 'blender' is not on PATH; run 'source scripts/env.sh'."
        )
    return blender_bin


def resolve_hunyuan3d_dir(configured: Path | None = None, repo_root: Path | None = None) -> Path:
    """Resolve local Hunyuan3D-2 directory from arg, devcraft env profile, env, or workspace."""
    if configured is not None:
        return configured.resolve()
    root = (repo_root or Path(os.environ.get("REAL2SIM_ROOT", "."))).resolve()
    profile_vals = load_devcraft_env_bindings(root)
    env_dir = profile_vals.get("HUNYUAN3D_DIR") or os.environ.get("HUNYUAN3D_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip()).resolve()
    return (root / "tools" / "Hunyuan3D-2").resolve()


def resolve_geom3d_device() -> str:
    """Resolve preferred PyTorch device for Image-to-3D mesh lifting."""
    env_dev = os.environ.get("REAL2SIM_GEOM3D_DEVICE")
    if env_dev and env_dev.strip():
        return env_dev.strip()
    return "cuda:0"


class VlmConfig(BaseModel):
    """Configuration for an OpenAI-compatible Vision-Language Model endpoint."""

    base_url: str = Field(default="http://127.0.0.1:8000/v1")
    api_key: str = Field(default="local-vlm-key")
    model: str = Field(default="Qwen/Qwen3.5-4B")
    timeout_s: float = Field(default=360.0, gt=0.0)
    max_tokens: int = Field(default=6144, ge=64)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @classmethod
    def from_env(
        cls,
        env_file: Path | None = None,
        profile_values: dict[str, str] | None = None,
    ) -> VlmConfig:
        dotenv = parse_dotenv(env_file) if env_file is not None else {}
        return cls(
            base_url=_resolve_setting(
                "VLM_BASE_URL", dotenv, "http://127.0.0.1:8000/v1", profile_values
            ),
            api_key=_resolve_setting(
                "VLM_API_KEY",
                dotenv,
                _resolve_setting("OPENAI_API_KEY", dotenv, "local-vlm-key", profile_values),
                profile_values,
            ),
            model=_resolve_setting("VLM_MODEL", dotenv, "Qwen/Qwen3.5-4B", profile_values),
            timeout_s=float(_resolve_setting("VLM_TIMEOUT_S", dotenv, "360.0", profile_values)),
            max_tokens=int(_resolve_setting("VLM_MAX_TOKENS", dotenv, "6144", profile_values)),
            temperature=float(_resolve_setting("VLM_TEMPERATURE", dotenv, "0.0", profile_values)),
        )


class RuntimeConfig(BaseModel):
    """Top-level workspace paths and VLM runtime settings."""

    project_root: Path
    dataset_root: Path
    outputs_root: Path
    vlm: VlmConfig

    @classmethod
    def from_env(
        cls,
        project_root: Path | None = None,
        *,
        profile_name: str | None = None,
        profile_file: Path | None = None,
    ) -> RuntimeConfig:
        root = (project_root or Path(os.environ.get("REAL2SIM_ROOT", "."))).resolve()
        profile_vals = load_devcraft_env_bindings(
            root,
            profile_name=profile_name,
            profile_file=profile_file,
        )
        env_file = root / ".env"
        dotenv = parse_dotenv(env_file)
        dataset_root = Path(
            _resolve_setting("MVOIK4D_ROOT", dotenv, str(root / "data" / "MVOIK-4D"), profile_vals)
        )
        outputs_root = Path(
            _resolve_setting("REAL2SIM_OUTPUTS", dotenv, str(root / "outputs"), profile_vals)
        )
        return cls(
            project_root=root,
            dataset_root=dataset_root,
            outputs_root=outputs_root,
            vlm=VlmConfig.from_env(env_file=env_file, profile_values=profile_vals),
        )
