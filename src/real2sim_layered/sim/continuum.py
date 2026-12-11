"""First-class v1 unloaded ContinuumHandoverState builder and capability gates."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import (
    ActivationMode,
    ContinuumHandoverState,
    EntitySpec,
    HandoverState,
    ModeDecision,
    PartSpec,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.schemas.pipeline import BackendCapabilitySpec


def _axis_samples(center: float, extent: float, count: int) -> np.ndarray:
    if count <= 1:
        return np.asarray([center], dtype=float)
    half = 0.5 * extent
    return np.linspace(center - half, center + half, count, dtype=float)


def _part_rest_nodes(part: PartSpec) -> np.ndarray:
    """Build deterministic rest-configuration nodal coordinates for one mechanical part."""
    ox, oy, oz = part.local_offset_m
    sx, sy, sz = part.size_m
    if part.continuum is not None:
        nx, ny, nz = part.continuum.grid_counts
        xs = _axis_samples(ox, sx, max(1, nx))
        ys = _axis_samples(oy, sy, max(1, ny))
        zs = _axis_samples(oz, sz, max(1, nz))
    else:
        xs = _axis_samples(ox, sx, 2)
        ys = _axis_samples(oy, sy, 2)
        zs = _axis_samples(oz, sz, 2)
    grid = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack([g.ravel() for g in grid], axis=-1)


def _to_vec3_list(points: np.ndarray) -> list[Vec3]:
    return [(float(row[0]), float(row[1]), float(row[2])) for row in points]


def build_unloaded_continuum_handover(
    entity: EntitySpec, state: HandoverState
) -> ContinuumHandoverState:
    """Build an unloaded elastic ContinuumHandoverState (X, u, u_dot, Q) with zero strain energy."""
    if state.entity_id != entity.entity_id:
        raise ValueError(
            f"HandoverState entity_id '{state.entity_id}' does not match EntitySpec '{entity.entity_id}'"
        )
    rest = np.concatenate([_part_rest_nodes(part) for part in entity.parts], axis=0)
    rotation = Rotation.from_quat(state.quat_wxyz, scalar_first=True)
    position = np.asarray(state.position_m, dtype=float)
    linear_vel = np.asarray(state.linear_vel_mps, dtype=float)
    angular_vel = np.asarray(state.angular_vel_rps, dtype=float)

    # Unloaded rigid isometry: x = R X + p => u = R X + p - X, u_dot = v + omega x (R X).
    rotated = np.asarray(rotation.apply(rest), dtype=float)
    displacement = rotated + position - rest
    velocity = linear_vel + np.cross(angular_vel, rotated)

    return ContinuumHandoverState(
        entity_id=entity.entity_id,
        rest_positions_m=_to_vec3_list(rest),
        displacement_m=_to_vec3_list(displacement),
        velocity_mps=_to_vec3_list(velocity),
        internal_state={
            "ray_lambda": float(state.ray_lambda),
            "observability_weight": float(state.observability_weight),
            "input_view_iou": float(state.input_view_iou),
            "unloaded": 1.0,
        },
        strain_energy_j=0.0,
    )


def gate_continuum_handover(cap: BackendCapabilitySpec, *, is_loaded: bool) -> ModeDecision:
    """Gate continuum handover against backend continuum_loaded_handover capability."""
    if is_loaded and not cap.supports_continuum_loaded_handover:
        return ModeDecision(
            level=ActivationMode.L0_OOD,
            reason="Loaded continuum handover requires continuum_loaded_handover capability",
        )
    return ModeDecision(
        level=ActivationMode.L2_BRIDGE,
        reason="Continuum handover supported",
    )


def gate_interface_surgery(cap: BackendCapabilitySpec, *, is_nonplanar: bool) -> ModeDecision:
    """Gate interface surgery against backend nonplanar_interface capability."""
    if is_nonplanar and not cap.supports_nonplanar_interface:
        return ModeDecision(
            level=ActivationMode.L0_OOD,
            reason="Non-planar interface surgery requires nonplanar_interface capability",
        )
    return ModeDecision(
        level=ActivationMode.L2_BRIDGE,
        reason="Planar interface surgery supported",
    )
