"""Deterministic eligibility and counterfactual-gain decisions."""

from __future__ import annotations

import math
from typing import TypedDict, Unpack

from real2sim_layered.schemas.ir import (
    ActivationMode,
    ConstitutiveKind,
    EntitySpec,
    ForcingKind,
    ModeDecision,
    PhysicsDiagnostics,
    WorthinessVerdict,
)
from real2sim_layered.schemas.models import SupportState

__all__ = [
    "decide_activation_mode",
    "entity_diagnostics",
    "evaluate_entity_worthiness",
]

_DEFORMABLE_KINDS = frozenset({ConstitutiveKind.ELASTIC_SOLID, ConstitutiveKind.FLEXIBLE_1D_2D})
_DRIVEN_FORCINGS = frozenset(
    {ForcingKind.AGENT_GRASP, ForcingKind.TOOL_MEDIATED, ForcingKind.SELF_ACTUATED}
)
_OPTION_KEYS = frozenset(
    {"start_frame", "end_frame", "obs_consistent", "support_state", "require_physical_trigger"}
)


def _legacy_entity_updates(diag: PhysicsDiagnostics, entity: EntitySpec) -> dict[str, object]:
    updates: dict[str, object] = {}
    if diag.per_entity_max_pen:
        norm_pen = diag.per_entity_max_pen.get(entity.entity_id, 0.0)
        deformable = all(part.constitutive in _DEFORMABLE_KINDS for part in entity.parts)
        updates["scale_normalized_max_pen"] = 0.0 if deformable else norm_pen
        updates["flex_scale_normalized_max_pen"] = norm_pen if deformable else 0.0
        updates["per_entity_max_pen"] = {entity.entity_id: norm_pen}
    if diag.per_entity_floating_ratio:
        local_float = diag.per_entity_floating_ratio.get(entity.entity_id, 0.0)
        updates["floating_ratio"] = local_float
        updates["per_entity_floating_ratio"] = {entity.entity_id: local_float}
    for field_name in (
        "per_entity_traj_err_norm",
        "per_entity_rot_err_rad",
        "per_entity_obs_samples",
    ):
        mapping = getattr(diag, field_name)
        if mapping:
            updates[field_name] = (
                {entity.entity_id: mapping[entity.entity_id]} if entity.entity_id in mapping else {}
            )
    return updates


def entity_diagnostics(diag: PhysicsDiagnostics, entity: EntitySpec) -> PhysicsDiagnostics:
    """Attribute per-entity physical and observation residuals locally without cross-entity bleed."""
    local = diag.per_entity_diagnostics.get(entity.entity_id)
    if local is not None:
        local_max_pen = max(local.max_pen_norm, local.flex_max_pen_norm)
        updates: dict[str, object] = {
            "stable": not diag.fatal_error,
            "scale_normalized_max_pen": local.max_pen_norm,
            "flex_scale_normalized_max_pen": local.flex_max_pen_norm,
            "floating_ratio": local.floating_ratio,
            "per_entity_max_pen": {entity.entity_id: local_max_pen},
            "per_entity_floating_ratio": {entity.entity_id: local.floating_ratio},
            "per_entity_traj_err_norm": (
                {entity.entity_id: local.pos_err_norm} if local.pos_err_norm is not None else {}
            ),
            "per_entity_rot_err_rad": (
                {entity.entity_id: local.rot_err_rad} if local.rot_err_rad is not None else {}
            ),
            "per_entity_obs_samples": {entity.entity_id: local.observed_samples},
            "per_entity_diagnostics": {entity.entity_id: local},
        }
        return diag.model_copy(update=updates)
    legacy_updates = _legacy_entity_updates(diag, entity)
    return diag.model_copy(update=legacy_updates) if legacy_updates else diag


class _WorthinessOptions(TypedDict, total=False):
    start_frame: int
    end_frame: int
    obs_consistent: bool | None
    support_state: SupportState
    require_physical_trigger: bool


def decide_activation_mode(
    *,
    n1_reachable: bool,
    driven: bool,
    physically_consistent: bool,
    has_physical_trigger: bool,
    obs_consistent: bool | None,
    delta: float,
    threshold_delta: float = 0.02,
    require_physical_trigger: bool = True,
) -> ModeDecision:
    """Evaluate the total 8-branch tri-state selective gating decision tree."""
    if not n1_reachable:
        level, reason = ActivationMode.L0_OOD, "Outside the selected backend's capability domain"
    elif driven:
        level, reason = ActivationMode.L1_DRIVEN, "Dynamical coordinates remain externally driven"
    elif not physically_consistent:
        level, reason = ActivationMode.L0_INFEASIBLE, "Physical consistency or clearance failed"
    elif require_physical_trigger and not has_physical_trigger:
        level, reason = (
            ActivationMode.L0_LOW_GAIN,
            "No physical trigger (N3) for autonomous activation",
        )
    elif obs_consistent is None:
        level, reason = (
            ActivationMode.L0_UNVERIFIABLE,
            "Observation consistency is unverifiable (missing or occluded evidence)",
        )
    elif obs_consistent is False:
        level, reason = (
            ActivationMode.L0_INCONSISTENT,
            "Autonomous rollout violates observation consistency",
        )
    elif delta > threshold_delta:
        level, reason = ActivationMode.L3_AUTONOMOUS, "Counterfactual gain exceeds threshold"
    else:
        level, reason = (
            ActivationMode.L0_LOW_GAIN,
            "Counterfactual gain does not exceed threshold",
        )
    return ModeDecision(level=level, reason=reason)


def evaluate_entity_worthiness(
    entity: EntitySpec,
    *,
    n1_reachable: bool,
    has_physical_trigger: bool,
    kinematic_loss: float,
    physics_loss: float,
    threshold_delta: float = 0.02,
    physically_consistent: bool = True,
    **options: Unpack[_WorthinessOptions],
) -> WorthinessVerdict:
    """Apply reachability, driven, feasibility, N3 trigger, tri-state obs, and gain gates."""
    if unknown := set(options) - _OPTION_KEYS:
        raise TypeError(f"Unexpected worthiness arguments: {sorted(unknown)!r}")
    if not all(
        math.isfinite(value) and value >= 0
        for value in (kinematic_loss, physics_loss, threshold_delta)
    ):
        raise ValueError("losses and threshold_delta must be finite and nonnegative")
    start_frame = options.get("start_frame", 0)
    end_frame = options.get("end_frame", 1)
    obs_consistent = options.get("obs_consistent")
    support_state = options.get("support_state", SupportState.UNKNOWN)
    require_physical_trigger = options.get("require_physical_trigger", True)
    if end_frame < start_frame:
        raise ValueError("end_frame must be greater than or equal to start_frame")
    driven = entity.is_kinematic_carrier or entity.forcing in _DRIVEN_FORCINGS
    delta = kinematic_loss - physics_loss
    decision = decide_activation_mode(
        n1_reachable=n1_reachable,
        driven=driven,
        physically_consistent=physically_consistent,
        has_physical_trigger=has_physical_trigger,
        obs_consistent=obs_consistent,
        delta=delta,
        threshold_delta=threshold_delta,
        require_physical_trigger=require_physical_trigger,
    )
    return WorthinessVerdict(
        entity_id=entity.entity_id,
        start_frame=start_frame,
        end_frame=end_frame,
        observability=entity.observability,
        n1_reachable=n1_reachable,
        n2_active_dof=not driven,
        n3_physical_trigger=has_physical_trigger,
        kinematic_loss=kinematic_loss,
        physics_loss=physics_loss,
        delta_phys=delta,
        threshold_delta=threshold_delta,
        obs_consistent=obs_consistent,
        support_state=support_state,
        committed_mode=decision.level,
        reason=decision.reason,
    )
