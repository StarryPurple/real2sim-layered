"""Single-source runtime, VLM, proxy, better-env profile, and external-binary loader."""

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


def parse_dotenv(env_file: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a local .env file as static data without mutating os.environ."""
    values: dict[str, str] = {}
    if not env_file.is_file():
        return values
    raw_text = env_file.read_text(encoding="utf-8").lstrip("\ufeff")
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        cleaned_key = key.strip()
        val_stripped = val.strip()
        if (
            len(val_stripped) >= 2
            and val_stripped[0] == val_stripped[-1]
            and val_stripped[0] in {"'", '"'}
        ):
            cleaned_val = val_stripped[1:-1]
        else:
            cleaned_val = val_stripped.split(" #", 1)[0].strip()
        if cleaned_key and cleaned_val:
            values[cleaned_key] = cleaned_val
    return values


def _select_better_env_profile_path(
    repo_root: Path,
    profile_name: str | None = None,
    profile_file: Path | None = None,
) -> Path | None:
    if profile_name and profile_file:
        raise ValueError("BE002: supply either profile_name or profile_file, not both.")
    if profile_file is not None:
        return profile_file
    env_file = os.environ.get("BETTER_ENV_PROFILE_FILE", "").strip()
    if env_file:
        return Path(env_file).expanduser()
    chosen_name = profile_name or os.environ.get("BETTER_ENV_PROFILE", "").strip() or "default"
    if not _PROFILE_NAME_RE.match(chosen_name):
        raise ValueError(f"BE002: invalid BETTER_ENV_PROFILE name '{chosen_name}'.")
    candidate = repo_root / ".better-env" / "profiles" / f"{chosen_name}.toml"
    return candidate if candidate.is_file() else None


def _resolve_profile_binding(
    binding: dict[str, Any],
    base_path: Path,
    resource_id: str,
    res_type: str,
    markers: list[str],
) -> str | None:
    strategy = str(binding.get("strategy", "")).strip()
    resolved: str | None = None
    if strategy == "ambient":
        var_name = str(binding.get("var", "")).strip()
        resolved = os.environ.get(var_name, "").strip() or None
    elif strategy == "dotenv":
        raw_file = str(binding.get("file", "")).strip()
        key = str(binding.get("key", "")).strip()
        dotenv_path = Path(raw_file).expanduser()
        if not dotenv_path.is_absolute():
            dotenv_path = (base_path / dotenv_path).resolve()
        resolved = parse_dotenv(dotenv_path).get(key)
    elif strategy == "local-path":
        raw_path = str(binding.get("path", "")).strip()
        target = Path(raw_path).expanduser()
        if not target.is_absolute():
            target = (base_path / target).resolve()
        resolved = str(target)
    else:
        raise ValueError(f"BE002: unsupported strategy '{strategy}' for resource '{resource_id}'.")

    if resolved is None:
        return None
    if res_type == "directory":
        dir_path = Path(resolved)
        if not dir_path.is_dir():
            raise ValueError(f"BE015: bound directory for '{resource_id}' does not exist.")
        for marker in markers:
            marker_target = (dir_path / marker).resolve()
            if (
                not str(marker_target).startswith(str(dir_path.resolve()))
                or not marker_target.exists()
            ):
                raise ValueError(
                    f"BE018: missing required directory marker '{marker}' for resource '{resource_id}'."
                )
    elif res_type == "file" and not Path(resolved).is_file():
        raise ValueError(f"BE015: bound file for '{resource_id}' does not exist.")
    return resolved


def load_better_env_bindings(
    repo_root: Path,
    *,
    profile_name: str | None = None,
    profile_file: Path | None = None,
) -> dict[str, str]:
    """Resolve consumer_key -> value from env-contract.toml + selected .better-env profile."""
    contract_path = repo_root / "env-contract.toml"
    profile_path = _select_better_env_profile_path(repo_root, profile_name, profile_file)
    if not contract_path.is_file() or profile_path is None or not profile_path.is_file():
        return {}

    contract = tomllib.loads(contract_path.read_text(encoding="utf-8"))
    profile = tomllib.loads(profile_path.read_text(encoding="utf-8"))
    if contract.get("schema_version") != 1 or profile.get("schema_version") != 1:
        raise ValueError("BE001: unsupported schema_version in env-contract.toml or local profile.")

    base_mode = str(profile.get("base_dir", "repo"))
    base_path = profile_path.parent.resolve() if base_mode == "profile" else repo_root.resolve()
    resources: dict[str, dict[str, Any]] = contract.get("resources", {})
    bindings: dict[str, dict[str, Any]] = profile.get("bindings", {})
    resolved_map: dict[str, str] = {}

    for res_id, spec in resources.items():
        if res_id not in bindings:
            continue
        consumer_key = str(spec.get("consumer_key") or res_id)
        val = _resolve_profile_binding(
            bindings[res_id],
            base_path=base_path,
            resource_id=res_id,
            res_type=str(spec.get("type", "string")),
            markers=list(spec.get("markers", [])),
        )
        if val is not None:
            resolved_map[consumer_key] = val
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
    """Load HF_TOKEN from better-env profile, environment, or local .env without echoing it."""
    root = (repo_root or Path(os.environ.get("REAL2SIM_ROOT", "."))).resolve()
    profile_vals = load_better_env_bindings(root)
    dotenv = parse_dotenv(env_file) if env_file is not None else {}
    token = _resolve_setting("HF_TOKEN", dotenv, "", profile_values=profile_vals)
    return token or None


def clear_proxy_env() -> None:
    """Remove proxy environment variables so HuggingFace/local requests connect directly."""
    for key in _PROXY_ENV_KEYS:
        os.environ.pop(key, None)


def resolve_blender_bin(configured: str | None = None, repo_root: Path | None = None) -> str:
    """Resolve Blender 4.2 executable from arg, better-env profile, BLENDER_BIN, or PATH."""
    root = (repo_root or Path(os.environ.get("REAL2SIM_ROOT", "."))).resolve()
    profile_vals = load_better_env_bindings(root)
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
    """Resolve local Hunyuan3D-2 directory from arg, better-env profile, env, or workspace."""
    if configured is not None:
        return configured.resolve()
    root = (repo_root or Path(os.environ.get("REAL2SIM_ROOT", "."))).resolve()
    profile_vals = load_better_env_bindings(root)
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
    timeout_s: float = Field(default=120.0, gt=0.0)
    max_tokens: int = Field(default=1536, ge=64)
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
            timeout_s=float(_resolve_setting("VLM_TIMEOUT_S", dotenv, "120.0", profile_values)),
            max_tokens=int(_resolve_setting("VLM_MAX_TOKENS", dotenv, "1536", profile_values)),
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
        profile_vals = load_better_env_bindings(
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
