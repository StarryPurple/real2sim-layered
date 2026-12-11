"""First-class v1 planar InterfaceSurgeryProtocol with mass and momentum conservation."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import (
    EntitySpec,
    FactorizedSceneIR,
    HandoverWindow,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    OwnershipSpec,
    PartSpec,
    SceneEventKind,
    SceneEventSpec,
    SurgeryOutcome,
    TopologyKind,
)
from real2sim_layered.schemas.models import KeyframePose, QuatWxyz, Vec3
from real2sim_layered.sim.trajectory import EntityPoseTrajectory

MIN_SPLIT_FRACTION = 0.15
MAX_SPLIT_FRACTION = 0.85
_MIN_SPAN_M = 1e-6


def _to_vec3(values: np.ndarray) -> Vec3:
    return (float(values[0]), float(values[1]), float(values[2]))


def _to_quat_wxyz(rotation: Rotation) -> QuatWxyz:
    quat = rotation.as_quat(scalar_first=True)
    return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def _normalize_plane(plane_point_m: Vec3, plane_normal: Vec3) -> tuple[np.ndarray, np.ndarray]:
    point = np.asarray(plane_point_m, dtype=float)
    normal = np.asarray(plane_normal, dtype=float)
    if point.shape != (3,) or normal.shape != (3,):
        raise ValueError("Cutting plane point and normal must be 3D vectors")
    norm = float(np.linalg.norm(normal))
    if not np.all(np.isfinite(point)) or not np.all(np.isfinite(normal)) or norm <= 0.0:
        raise ValueError("Cutting plane requires a finite point and finite nonzero normal")
    return point, normal / norm


def _find_entity(ir: FactorizedSceneIR, entity_id: str) -> EntitySpec | None:
    for entity in ir.entities:
        if entity.entity_id == entity_id:
            return entity
    return None


def _entity_total_mass(entity: EntitySpec) -> float:
    return float(sum(part.mass_kg for part in entity.parts))


def _parent_kinematics_at_frame(
    entity: EntitySpec, split_frame: int, fps: float
) -> tuple[np.ndarray, Rotation, np.ndarray, np.ndarray]:
    trajectory = EntityPoseTrajectory.from_entity(entity)
    pose = trajectory.evaluate(float(split_frame))
    if pose is None:
        return np.zeros(3), Rotation.identity(), np.zeros(3), np.zeros(3)
    twist = trajectory.evaluate_twist(float(split_frame), fps)
    linear_vel, angular_vel = twist if twist is not None else (np.zeros(3), np.zeros(3))
    return (
        np.asarray(pose[0], dtype=float),
        pose[1],
        np.asarray(linear_vel, dtype=float),
        np.asarray(angular_vel, dtype=float),
    )


def _projected_com_and_span(
    entity: EntitySpec,
    parent_pos: np.ndarray,
    parent_rot: Rotation,
    normal: np.ndarray,
    total_mass: float,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    com_local = (
        sum(
            (part.mass_kg * np.asarray(part.local_offset_m, dtype=float) for part in entity.parts),
            np.zeros(3, dtype=float),
        )
        / total_mass
    )
    parent_com = parent_pos + parent_rot.apply(com_local)
    local_normal = np.asarray(parent_rot.inv().apply(normal), dtype=float)
    abs_local_normal = np.abs(local_normal)

    min_proj = math.inf
    max_proj = -math.inf
    for part in entity.parts:
        part_world = parent_pos + parent_rot.apply(np.asarray(part.local_offset_m, dtype=float))
        center_proj = float(np.dot(part_world - parent_com, normal))
        half_proj = float(abs_local_normal @ (np.asarray(part.size_m, dtype=float) * 0.5))
        min_proj = min(min_proj, center_proj - half_proj)
        max_proj = max(max_proj, center_proj + half_proj)
    return parent_com, min_proj, max_proj, local_normal


def _scale_axis(size_m: Vec3, axis: int, factor: float) -> Vec3:
    scaled = [float(size_m[0]), float(size_m[1]), float(size_m[2])]
    scaled[axis] *= factor
    return (scaled[0], scaled[1], scaled[2])


def _split_parts(
    parent_parts: list[PartSpec], frac_a: float, dom_axis: int
) -> tuple[list[PartSpec], list[PartSpec]]:
    parts_a: list[PartSpec] = []
    parts_b: list[PartSpec] = []
    frac_b = 1.0 - frac_a
    for part in parent_parts:
        mass_a = float(part.mass_kg * frac_a)
        mass_b = float(part.mass_kg - mass_a)
        parts_a.append(
            part.model_copy(
                deep=True,
                update={
                    "part_id": f"{part.part_id}_piece_a",
                    "label": f"{part.label}_piece_a",
                    "mass_kg": mass_a,
                    "size_m": _scale_axis(part.size_m, dom_axis, frac_a),
                },
            )
        )
        parts_b.append(
            part.model_copy(
                deep=True,
                update={
                    "part_id": f"{part.part_id}_piece_b",
                    "label": f"{part.label}_piece_b",
                    "mass_kg": mass_b,
                    "size_m": _scale_axis(part.size_m, dom_axis, frac_b),
                },
            )
        )
    return parts_a, parts_b


def _build_child_keyframes(
    parent: EntitySpec,
    split_frame: int,
    parent_pos: np.ndarray,
    parent_rot: Rotation,
    delta_world: np.ndarray,
    delta_local: np.ndarray,
) -> list[KeyframePose]:
    """Inherit parent rigid trajectory only up to split_frame (Proposition 1)."""
    pre_split = sorted(
        (kf for kf in parent.keyframes if kf.frame_idx <= split_frame),
        key=lambda kf: kf.frame_idx,
    )
    keyframes: list[KeyframePose] = []
    for kf in pre_split:
        rot_kf = Rotation.from_quat(kf.quat_wxyz, scalar_first=True)
        pos_kf = np.asarray(kf.position, dtype=float) + rot_kf.apply(delta_local)
        keyframes.append(
            KeyframePose(
                frame_idx=kf.frame_idx,
                position=_to_vec3(pos_kf),
                quat_wxyz=kf.quat_wxyz,
                scale=kf.scale,
            )
        )
    if not any(kf.frame_idx == split_frame for kf in keyframes):
        keyframes.append(
            KeyframePose(
                frame_idx=split_frame,
                position=_to_vec3(parent_pos + delta_world),
                quat_wxyz=_to_quat_wxyz(parent_rot),
            )
        )
    return keyframes


def _unique_id(existing: set[str], base: str) -> str:
    if base not in existing:
        return base
    suffix = 1
    while f"{base}_{suffix}" in existing:
        suffix += 1
    return f"{base}_{suffix}"


def _remap_existing_constraints(
    constraints: list[MechanicsConstraintSpec],
    parent_part_ids: set[str],
) -> list[MechanicsConstraintSpec]:
    remapped: list[MechanicsConstraintSpec] = []
    for constraint in constraints:
        part_a = (
            f"{constraint.part_a}_piece_a"
            if constraint.part_a in parent_part_ids
            else constraint.part_a
        )
        part_b = (
            f"{constraint.part_b}_piece_a"
            if constraint.part_b in parent_part_ids
            else constraint.part_b
        )
        if part_a == part_b:
            continue
        remapped.append(
            constraint.model_copy(deep=True, update={"part_a": part_a, "part_b": part_b})
        )
    return remapped


def _remap_handover_windows(
    windows: list[HandoverWindow],
    parent_entity_id: str,
    child_ids: list[str],
) -> list[HandoverWindow]:
    updated: list[HandoverWindow] = []
    for window in windows:
        if parent_entity_id not in window.entity_ids:
            updated.append(window.model_copy(deep=True))
            continue
        new_ids: list[str] = []
        for eid in window.entity_ids:
            if eid == parent_entity_id:
                new_ids.extend(child_ids)
            else:
                new_ids.append(eid)
        updated.append(window.model_copy(deep=True, update={"entity_ids": new_ids}))
    return updated


class PlanarInterfaceSurgery:
    """First-class v1 planar InterfaceSurgeryProtocol conserving mass and linear momentum."""

    @property
    def supports_nonplanar(self) -> bool:
        return False

    def can_apply(self, ir: FactorizedSceneIR, parent_entity_id: str) -> bool:
        """Verify parent entity exists in IR and carries positive finite mass."""
        parent = _find_entity(ir, parent_entity_id)
        if parent is None or not parent.parts:
            return False
        total_mass = _entity_total_mass(parent)
        return math.isfinite(total_mass) and total_mass > 0.0

    def apply_split(
        self,
        ir: FactorizedSceneIR,
        parent_entity_id: str,
        *,
        plane_point_m: Vec3,
        plane_normal: Vec3,
        split_frame: int,
    ) -> tuple[FactorizedSceneIR, SurgeryOutcome]:
        """Split parent entity along a plane into two mass/momentum-conserving child entities."""
        if split_frame < 0:
            raise ValueError(f"split_frame must be >= 0, got {split_frame}")
        if not self.can_apply(ir, parent_entity_id):
            raise ValueError(
                f"Cannot apply planar surgery to entity '{parent_entity_id}': missing or non-positive mass"
            )
        plane_point, normal = _normalize_plane(plane_point_m, plane_normal)
        parent = _find_entity(ir, parent_entity_id)
        assert parent is not None

        child_a_id = f"{parent_entity_id}_piece_a"
        child_b_id = f"{parent_entity_id}_piece_b"
        existing_entity_ids = {e.entity_id for e in ir.entities if e.entity_id != parent_entity_id}
        if child_a_id in existing_entity_ids or child_b_id in existing_entity_ids:
            raise ValueError(
                f"Target split child IDs '{child_a_id}'/'{child_b_id}' already exist in IR"
            )

        total_mass = _entity_total_mass(parent)
        parent_pos, parent_rot, v_parent, omega_parent = _parent_kinematics_at_frame(
            parent, split_frame, ir.fps
        )
        parent_com, min_proj, max_proj, local_normal = _projected_com_and_span(
            parent, parent_pos, parent_rot, normal, total_mass
        )
        span = max(max_proj - min_proj, _MIN_SPAN_M)
        plane_offset = float(np.dot(plane_point - parent_com, normal))
        raw_frac_a = (max_proj - plane_offset) / span
        frac_a = float(np.clip(raw_frac_a, MIN_SPLIT_FRACTION, MAX_SPLIT_FRACTION))

        dom_axis = int(np.argmax(np.abs(local_normal)))
        parts_a, parts_b = _split_parts(parent.parts, frac_a, dom_axis)
        mass_a = float(sum(p.mass_kg for p in parts_a))
        mass_b = float(sum(p.mass_kg for p in parts_b))

        # Place child COMs symmetrically so m_a * delta_a + m_b * delta_b == 0 exactly.
        delta_a_world = (+0.5 * (mass_b / total_mass) * span) * normal
        delta_b_world = (-0.5 * (mass_a / total_mass) * span) * normal
        delta_a_local = np.asarray(parent_rot.inv().apply(delta_a_world), dtype=float)
        delta_b_local = np.asarray(parent_rot.inv().apply(delta_b_world), dtype=float)

        # Proposition 1 rigid velocity field: v_j = v^- + omega^- x (c_j - c^-).
        v_a = v_parent + np.cross(omega_parent, delta_a_world)
        v_b = v_parent + np.cross(omega_parent, delta_b_world)

        mass_err = abs((mass_a + mass_b) - total_mass)
        momentum_err = float(
            np.linalg.norm((mass_a * v_a + mass_b * v_b) - (total_mass * v_parent))
        )

        ownership = OwnershipSpec(
            parent_entity_id=parent_entity_id,
            relation="derived_event_object",
            birth_frame=split_frame,
        )
        child_a = EntitySpec(
            entity_id=child_a_id,
            label=f"{parent.label}_piece_a",
            topology=TopologyKind.FISSION_SPLIT,
            forcing=parent.forcing,
            observability=parent.observability,
            support_state=parent.support_state,
            is_kinematic_carrier=parent.is_kinematic_carrier,
            split_parent_id=parent_entity_id,
            ownership=ownership.model_copy(deep=True),
            phases=[phase.model_copy(deep=True) for phase in parent.phases],
            parts=parts_a,
            keyframes=_build_child_keyframes(
                parent, split_frame, parent_pos, parent_rot, delta_a_world, delta_a_local
            ),
        )
        child_b = EntitySpec(
            entity_id=child_b_id,
            label=f"{parent.label}_piece_b",
            topology=TopologyKind.FISSION_SPLIT,
            forcing=parent.forcing,
            observability=parent.observability,
            support_state=parent.support_state,
            is_kinematic_carrier=parent.is_kinematic_carrier,
            split_parent_id=parent_entity_id,
            ownership=ownership.model_copy(deep=True),
            phases=[phase.model_copy(deep=True) for phase in parent.phases],
            parts=parts_b,
            keyframes=_build_child_keyframes(
                parent, split_frame, parent_pos, parent_rot, delta_b_world, delta_b_local
            ),
        )

        new_entities: list[EntitySpec] = []
        for entity in ir.entities:
            if entity.entity_id == parent_entity_id:
                new_entities.extend([child_a, child_b])
            else:
                new_entities.append(entity.model_copy(deep=True))

        parent_part_ids = {p.part_id for p in parent.parts}
        new_constraints = _remap_existing_constraints(ir.constraints, parent_part_ids)
        constraint_id = _unique_id(
            {c.constraint_id for c in new_constraints},
            f"cohesive_{parent_entity_id}",
        )
        new_constraints.append(
            MechanicsConstraintSpec(
                constraint_id=constraint_id,
                kind=MechanicsConstraintKind.COHESIVE_INTERFACE,
                part_a=parts_a[0].part_id,
                part_b=parts_b[0].part_id,
                persistent=False,
                active_from_frame=0,
                release_frame=split_frame,
            )
        )

        new_windows = _remap_handover_windows(
            ir.handover_windows, parent_entity_id, [child_a_id, child_b_id]
        )
        new_events = [event.model_copy(deep=True) for event in ir.events]
        event_id = _unique_id(
            {e.event_id for e in new_events},
            f"fission_{parent_entity_id}_{split_frame}",
        )
        new_events.append(
            SceneEventSpec(
                event_id=event_id,
                kind=SceneEventKind.FISSION_SPLIT,
                time_s=float(split_frame) / ir.fps,
                entity_ids=[child_a_id, child_b_id],
                parent_entity_id=parent_entity_id,
                evidence_frame=split_frame,
            )
        )

        updated_ir = ir.model_copy(
            deep=True,
            update={
                "entities": new_entities,
                "constraints": new_constraints,
                "handover_windows": new_windows,
                "events": new_events,
            },
        )
        outcome = SurgeryOutcome(
            parent_entity_id=parent_entity_id,
            child_entity_ids=[child_a_id, child_b_id],
            mass_conservation_err=mass_err,
            momentum_conservation_err=momentum_err,
            notes=[
                f"planar split at frame {split_frame}: frac_a={frac_a:.4f} (raw={raw_frac_a:.4f})",
                f"cohesive_constraint={constraint_id}",
            ],
        )
        return updated_ir, outcome
