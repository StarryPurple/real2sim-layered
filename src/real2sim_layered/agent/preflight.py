"""Fail-closed startup wiring and checkpoint compatibility checks."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from real2sim_layered.schemas.ir import IR_SCHEMA_VERSION, axes_taxonomy_digest
from real2sim_layered.schemas.pipeline import (
    ArtifactManifest,
    PipelineProfile,
    PreflightOutcome,
    PreflightReport,
    SlotCapabilitySpec,
)
from real2sim_layered.sim.registry import BackendRegistry, BackendSelectionError


def load_pipeline_profile(path: Path) -> PipelineProfile:
    """Load an explicitly selected backend and validated YAML profile."""
    profile = PipelineProfile.model_validate(yaml.safe_load(path.read_text()))
    if not profile.physics_backend.strip():
        raise ValueError("physics_backend must be explicitly configured")
    return profile


def _report(errors: list[str], warnings: list[str]) -> PreflightReport:
    outcome = PreflightOutcome.WARN_SHIFT if warnings else PreflightOutcome.PASS
    return PreflightReport(
        outcome=PreflightOutcome.BLOCK if errors else outcome,
        errors=errors,
        warnings=warnings,
    )


def _requirement_value(key: str, slot_caps: dict[str, SlotCapabilitySpec]) -> object:
    slot, separator, attribute = key.partition(".")
    if separator:
        capability = slot_caps.get(slot)
        return getattr(capability, attribute, None)
    if key in slot_caps:
        return slot_caps[key].plugin_id
    values = [
        getattr(capability, key)
        for capability in slot_caps.values()
        if key in SlotCapabilitySpec.model_fields
    ]
    if not values:
        return None
    if all(isinstance(value, bool) for value in values):
        return any(values)
    return values[0] if all(value == values[0] for value in values) else None


def verify_checkpoint_manifest(
    checkpoint_dir: Path,
    profile: PipelineProfile,
    slot_caps: dict[str, SlotCapabilitySpec],
    *,
    expected_prompt_sha256: str | None = None,
) -> PreflightReport:
    """Compare exact manifest values; report conflicts with expected and actual values."""
    try:
        manifest = ArtifactManifest.model_validate_json(
            (checkpoint_dir / "artifact_manifest.json").read_text()
        )
    except (OSError, ValidationError, UnicodeError) as error:
        return _report([f"artifact_manifest.json: {error}"], [])
    expected = {
        "ir_schema_version": IR_SCHEMA_VERSION,
        "axes_taxonomy_sha256": axes_taxonomy_digest(),
    }
    if expected_prompt_sha256 is not None:
        expected["prompt_template_sha256"] = expected_prompt_sha256
    errors = [
        f"{key}: expected {value!r}, got {getattr(manifest, key)!r}"
        for key, value in expected.items()
        if getattr(manifest, key) != value
    ]
    for key, required in manifest.hard_requires.items():
        actual = _requirement_value(key, slot_caps)
        if actual != required:
            errors.append(f"hard_requires.{key}: expected {required!r}, got {actual!r}")
    warnings = []
    for slot, trained_plugin in manifest.trained_with.items():
        active = profile.reasoner.plugin_id if slot == "reasoner" else getattr(profile, slot, None)
        if active != trained_plugin:
            message = f"trained_with.{slot}: expected {trained_plugin!r}, got {active!r}"
            (warnings if profile.allow_plugin_shift else errors).append(message)
    return _report(errors, warnings)


def run_preflight_checks(
    profile: PipelineProfile,
    slot_caps: dict[str, SlotCapabilitySpec],
    registry: BackendRegistry,
    *,
    expected_prompt_sha256: str | None = None,
) -> PreflightReport:
    """Check backend registration, declared slot identities, pose wiring and checkpoint lock."""
    errors: list[str] = []
    warnings: list[str] = []
    try:
        registry.get(profile.physics_backend)
    except BackendSelectionError as error:
        errors.append(str(error))
    for slot, capability in slot_caps.items():
        active = profile.reasoner.plugin_id if slot == "reasoner" else getattr(profile, slot, None)
        if capability.slot != slot or capability.plugin_id != active:
            errors.append(
                f"slot_caps.{slot}: expected active plugin {active!r}, got {capability!r}"
            )
    lifter = slot_caps.get("asset_lifter")
    if lifter is not None and not lifter.provides_scene_pose and not profile.depth_camera:
        errors.append("depth_camera is required when asset_lifter.provides_scene_pose=False")
    if profile.reasoner.checkpoint_dir is not None:
        checkpoint = verify_checkpoint_manifest(
            profile.reasoner.checkpoint_dir,
            profile,
            slot_caps,
            expected_prompt_sha256=expected_prompt_sha256,
        )
        errors.extend(checkpoint.errors)
        warnings.extend(checkpoint.warnings)
    report = _report(errors, warnings)
    report.skip_pose_aligner = lifter is not None and lifter.provides_scene_pose
    return report
