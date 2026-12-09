"""Deterministic eligibility and counterfactual-gain decisions."""

from __future__ import annotations

import math
from typing import TypedDict, Unpack

from real2sim_layered.schemas.ir import (
    ActivationMode,
    ConstitutiveKind,
    EntitySpec,
    ForcingKind,
    PhysicsDiagnostics,
    WorthinessVerdict,
)


def entity_diagnostics(diag: PhysicsDiagnostics, entity: EntitySpec) -> PhysicsDiagnostics:
    """Attribute scale-normalized per-entity penetration and trajectory drift locally."""
    if not diag.per_entity_max_pen and not diag.per_entity_traj_err_norm:
        return diag
    updates: dict[str, object] = {}
    if diag.per_entity_max_pen:
        norm_pen = diag.per_entity_max_pen.get(entity.entity_id, 0.0)
        deformable = all(
            part.constitutive in {ConstitutiveKind.ELASTIC_SOLID, ConstitutiveKind.FLEXIBLE_1D_2D}
            for part in entity.parts
        )
        updates["scale_normalized_max_pen"] = 0.0 if deformable else norm_pen
        updates["flex_scale_normalized_max_pen"] = norm_pen if deformable else 0.0
    if entity.entity_id in diag.per_entity_traj_err_norm:
        updates["per_entity_traj_err_norm"] = {
            entity.entity_id: diag.per_entity_traj_err_norm[entity.entity_id]
        }
    elif diag.per_entity_traj_err_norm:
        updates["per_entity_traj_err_norm"] = {}
    return diag.model_copy(update=updates)


class _FrameInterval(TypedDict, total=False):
    start_frame: int
    end_frame: int


def evaluate_entity_worthiness(
    entity: EntitySpec,
    *,
    n1_reachable: bool,
    has_physical_trigger: bool,
    kinematic_loss: float,
    physics_loss: float,
    threshold_delta: float = 0.02,
    physically_consistent: bool = True,
    **interval: Unpack[_FrameInterval],
) -> WorthinessVerdict:
    """Apply reachability, externally driven, feasibility and strict gain gates in order."""
    if unknown := set(interval) - {"start_frame", "end_frame"}:
        raise TypeError(f"Unexpected interval arguments: {sorted(unknown)!r}")
    if not all(
        math.isfinite(value) and value >= 0
        for value in (kinematic_loss, physics_loss, threshold_delta)
    ):
        raise ValueError("losses and threshold_delta must be finite and nonnegative")
    start_frame, end_frame = interval.get("start_frame", 0), interval.get("end_frame", 1)
    if end_frame < start_frame:
        raise ValueError("end_frame must be greater than or equal to start_frame")
    driven = entity.is_kinematic_carrier or (
        entity.forcing in {ForcingKind.AGENT_GRASP, ForcingKind.TOOL_MEDIATED}
        and not has_physical_trigger
    )
    delta = kinematic_loss - physics_loss
    if not n1_reachable:
        mode, reason = ActivationMode.L0_OOD, "Outside the selected backend's capability domain"
    elif driven:
        mode, reason = ActivationMode.L1_DRIVEN, "Dynamical coordinates remain externally driven"
    elif not physically_consistent:
        mode, reason = ActivationMode.L0_INFEASIBLE, "Physical consistency or clearance failed"
    elif delta > threshold_delta:
        mode, reason = ActivationMode.L3_AUTONOMOUS, "Counterfactual gain exceeds threshold"
    elif has_physical_trigger and kinematic_loss == physics_loss == 0.0:
        mode, reason = (
            ActivationMode.L3_AUTONOMOUS,
            "Clean physical motion needs no counterfactual improvement",
        )
    else:
        mode, reason = ActivationMode.L0_LOW_GAIN, "Counterfactual gain does not exceed threshold"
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
        committed_mode=mode,
        reason=reason,
    )
