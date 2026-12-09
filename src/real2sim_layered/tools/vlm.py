"""OpenAI-compatible Vision-Language client for factorized scene reasoning."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from openai import OpenAI
from PIL import Image
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas import (
    CameraDepthBundle,
    ConstitutiveKind,
    EntitySpec,
    FactorizedSceneIR,
    HandoverWindow,
    HollowShellSpec,
    InstanceTrackBundle,
    InterfaceKind,
    KeyframePose,
    MechanicalDomainKind,
    MechanicalDomainSpec,
    MechanicsConstraintKind,
    MultiGranularityPartGraph,
    MvoikCase,
    PartGeometryNode,
    PartSpec,
    PhysicsDiagnostics,
    SceneEventKind,
    SceneEventSpec,
    StiffnessTier,
    SupportEvidence,
    SupportState,
    VlmConfig,
)
from real2sim_layered.schemas.models import QuatWxyz
from real2sim_layered.tools.mvoik4d import anonymize_case_token, sample_frame_indices

FACTORIZED_SYSTEM_PROMPT = """\
You are a physical 4D scene reasoning agent for Real2Sim reconstruction.
Given ordered RGBA key frames from a monocular video of multi-object interactions,
output ONLY a single valid JSON object conforming strictly to FactorizedSceneIR.
Never output prose outside the JSON object.

Orthogonal physical rules:
- Plane I describes independent intrinsic axes: entity topology and forcing,
  part constitutive mechanics and contact interface.
- Plane II describes epistemic observability independently of Plane I.
  Solver activation is derived downstream, never an unconstrained physical label.
- Decompose each physical object into Entity (separable unit: topology, forcing, observability)
  and one or more Parts (constitutive mechanics, contact interface, internal boundary_attachment).
- Never force separability and deformability into mutually exclusive labels: e.g., a detached
  backpack is ONE detachable entity with stiff shell part + flexible_1d_2d strap parts joined
  by persistent boundary_attachment constraints.
- Use engine-agnostic mechanics constraints only: bilateral_coupling, cohesive_interface,
  boundary_attachment, revolute_joint, prismatic_joint, pairwise_contact_exclusion,
  hollow_shell_collider.
"""

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
_GEOMETRY_FIELDS = (
    "primitive",
    "mesh_path",
    "texture_path",
    "collision_mesh_paths",
    "size_m",
    "local_offset_m",
)
_SUPPORT_TOLERANCE_M = 0.03
_SUPPORT_CONFIDENCE_THRESHOLD = 0.4
_FREE_FALL_ACCEL_THRESHOLD_MPS2 = -5.0
_FALL_DROP_MIN_M = 0.04
_FALL_SEGMENT_ACCEL_THRESHOLD_MPS2 = -3.0

BoundsByEntity = Mapping[str, Mapping[int, tuple[np.ndarray, np.ndarray]]]


def _default_hollow_shell(
    part: PartSpec, entity_id: str, all_entity_ids: list[str]
) -> HollowShellSpec:
    occupant = next((eid for eid in all_entity_ids if eid != entity_id), entity_id)
    half_extents = (
        max(0.025, float(part.size_m[0]) * 0.5),
        max(0.025, float(part.size_m[1]) * 0.5),
        max(0.025, float(part.size_m[2]) * 0.5),
    )
    wall = max(0.005, min(half_extents) * 0.14)
    return HollowShellSpec(
        container_part_id=part.part_id,
        occupant_entity_id=occupant,
        outer_half_extents_m=half_extents,
        wall_thickness_m=wall,
        open_face="-z",
    )


def _normalize_part_spec(part: PartSpec, entity_id: str, all_entity_ids: list[str]) -> PartSpec:
    updates: dict[str, Any] = {}
    if part.interface == InterfaceKind.HOLLOW_CAVITY:
        if part.constitutive != ConstitutiveKind.RIGID:
            updates["constitutive"] = ConstitutiveKind.RIGID
        half_extents = (
            max(0.02, float(part.size_m[0]) * 0.5),
            max(0.02, float(part.size_m[1]) * 0.5),
            max(0.02, float(part.size_m[2]) * 0.5),
        )
        wall = max(0.004, min(half_extents) * 0.14)
        if part.hollow_shell is None:
            updates["hollow_shell"] = _default_hollow_shell(part, entity_id, all_entity_ids)
        else:
            updates["hollow_shell"] = part.hollow_shell.model_copy(
                update={
                    "container_part_id": part.part_id,
                    "outer_half_extents_m": half_extents,
                    "wall_thickness_m": wall,
                }
            )
    elif (
        part.constitutive in {ConstitutiveKind.ELASTIC_SOLID, ConstitutiveKind.FLEXIBLE_1D_2D}
        and part.mechanical_domain is None
    ):
        solid = part.constitutive == ConstitutiveKind.ELASTIC_SOLID
        updates["mechanical_domain"] = MechanicalDomainSpec(
            domain_kind=MechanicalDomainKind.SOLID if solid else MechanicalDomainKind.SHELL,
            young_modulus_pa={
                StiffnessTier.SOFT: 1.5e4,
                StiffnessTier.MEDIUM: 8e4,
                StiffnessTier.STIFF: 3e5,
            }[part.stiffness_tier],
            poisson_ratio=0.3,
            damping=1.5,
            thickness_m=None if solid else min(part.size_m),
        )
    return part.model_copy(update=updates) if updates else part


def _constraint_is_valid(constraint: Any, parts_by_id: Mapping[str, tuple[Any, PartSpec]]) -> bool:
    if (
        constraint.part_a not in parts_by_id
        or constraint.part_b not in parts_by_id
        or constraint.part_a == constraint.part_b
    ):
        return False
    _, part_a = parts_by_id[constraint.part_a]
    ent_b, part_b = parts_by_id[constraint.part_b]
    if (
        constraint.kind == MechanicsConstraintKind.HOLLOW_SHELL_COLLIDER
        and part_a.hollow_shell is None
    ):
        return False
    if constraint.kind in {
        MechanicsConstraintKind.BILATERAL_COUPLING,
        MechanicsConstraintKind.COHESIVE_INTERFACE,
        MechanicsConstraintKind.PAIRWISE_CONTACT_EXCLUSION,
    }:
        return (
            part_a.constitutive == ConstitutiveKind.RIGID
            and part_b.constitutive == ConstitutiveKind.RIGID
        )
    structural = {
        MechanicsConstraintKind.BOUNDARY_ATTACHMENT,
        MechanicsConstraintKind.REVOLUTE_JOINT,
        MechanicsConstraintKind.PRISMATIC_JOINT,
    }
    if constraint.kind not in structural:
        return True
    if part_a.constitutive != ConstitutiveKind.RIGID or ent_b.is_kinematic_carrier:
        return False
    return (
        constraint.kind == MechanicsConstraintKind.BOUNDARY_ATTACHMENT
        or part_b.constitutive == ConstitutiveKind.RIGID
    )


def _normalize_ir_mechanics(ir: FactorizedSceneIR) -> FactorizedSceneIR:
    """Complete physical domains, release events and valid mechanical constraints."""
    revised = ir.model_copy(deep=True)
    entity_ids = [entity.entity_id for entity in revised.entities]
    for entity in revised.entities:
        entity.parts = [
            _normalize_part_spec(part, entity.entity_id, entity_ids) for part in entity.parts
        ]
    parts_by_id = revised.part_map()
    valid_constraints = []
    seen_ids: set[str] = set()
    for constraint in revised.constraints:
        if constraint.constraint_id in seen_ids or not _constraint_is_valid(
            constraint, parts_by_id
        ):
            continue
        seen_ids.add(constraint.constraint_id)
        valid_constraints.append(constraint)
    revised.constraints = valid_constraints
    # Keep coupled targets dynamic so bilateral_coupling enforces a physical constraint without muting collisions.
    for constraint in valid_constraints:
        if constraint.kind == MechanicsConstraintKind.BILATERAL_COUPLING:
            ent_a, _ = parts_by_id[constraint.part_a]
            ent_b, _ = parts_by_id[constraint.part_b]
            if ent_a.is_kinematic_carrier and ent_b.is_kinematic_carrier:
                ent_b.is_kinematic_carrier = False
    rigid_entities = {
        entity.entity_id
        for entity in revised.entities
        if all(part.constitutive == ConstitutiveKind.RIGID for part in entity.parts)
    }
    valid_cids = {c.constraint_id for c in valid_constraints}
    valid_windows = []
    for window in revised.handover_windows:
        kept_ids = [eid for eid in window.entity_ids if eid in rigid_entities]
        if not kept_ids:
            continue
        rel_cid = (
            window.constraint_to_release if window.constraint_to_release in valid_cids else None
        )
        valid_windows.append(
            window.model_copy(update={"entity_ids": kept_ids, "constraint_to_release": rel_cid})
        )
    revised.handover_windows = valid_windows
    _synthesize_releases(revised)
    return revised


def _synthesize_releases(ir: FactorizedSceneIR) -> None:
    owners = ir.part_map()
    for constraint in ir.constraints:
        if (
            constraint.persistent
            or constraint.release_frame is None
            or constraint.kind
            not in {
                MechanicsConstraintKind.BILATERAL_COUPLING,
                MechanicsConstraintKind.COHESIVE_INTERFACE,
            }
        ):
            continue
        owner_a, owner_b = owners[constraint.part_a][0], owners[constraint.part_b][0]
        carrier = next((owner for owner in (owner_a, owner_b) if owner.is_kinematic_carrier), None)
        identities = sorted(
            {owner.entity_id for owner in (owner_a, owner_b) if owner is not carrier}
        )
        if not identities:
            continue
        release = constraint.release_frame
        if not any(
            window.constraint_to_release == constraint.constraint_id
            or (
                set(identities) <= set(window.entity_ids)
                and window.start_frame <= release <= window.end_frame
            )
            for window in ir.handover_windows
        ):
            ir.handover_windows.append(
                HandoverWindow(
                    window_id=f"release_{constraint.constraint_id}",
                    entity_ids=identities,
                    carrier_entity_id=carrier.entity_id if carrier else None,
                    start_frame=release,
                    end_frame=max(release, min(ir.num_frames - 1, release + 2)),
                    constraint_to_release=constraint.constraint_id,
                    observability=owner_b.observability,
                )
            )
        kind = (
            SceneEventKind.FISSION_SPLIT
            if constraint.kind == MechanicsConstraintKind.COHESIVE_INTERFACE
            else SceneEventKind.GRASP_RELEASE
        )
        if not any(
            event.kind == kind
            and event.time_s == release / ir.fps
            and set(identities) <= set(event.entity_ids)
            for event in ir.events
        ):
            ir.events.append(
                SceneEventSpec(
                    event_id=f"release_{constraint.constraint_id}",
                    kind=kind,
                    time_s=release / ir.fps,
                    entity_ids=identities,
                    evidence_frame=release,
                )
            )


def _unit_orientation(quaternion: QuatWxyz) -> QuatWxyz:
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Depth orientations must be finite nonzero quaternions")
    if abs(norm - 1.0) <= 1e-12:
        return quaternion
    return (quaternion[0] / norm, quaternion[1] / norm, quaternion[2] / norm, quaternion[3] / norm)


def _ground_keyframes_from_depth(
    ir: FactorizedSceneIR, depth: CameraDepthBundle | None
) -> FactorizedSceneIR:
    """Lock tracked entities to real metric 3D trajectories and annotate tri-state support."""
    revised = ir.model_copy(deep=True)
    if depth is not None and depth.positions_3d_by_instance:
        for entity in revised.entities:
            traj = depth.positions_3d_by_instance.get(entity.entity_id)
            if not traj and entity.split_parent_id:
                traj = depth.positions_3d_by_instance.get(entity.split_parent_id)
            if not traj:
                continue
            orientations = dict(depth.orientations_3d_by_instance.get(entity.entity_id, []))
            if not orientations and entity.split_parent_id:
                orientations = dict(
                    depth.orientations_3d_by_instance.get(entity.split_parent_id, [])
                )
            if len(traj) > 16:
                picks = sorted({round(i * (len(traj) - 1) / 15) for i in range(16)})
                traj = [traj[p] for p in picks]
            entity.keyframes = [
                KeyframePose(
                    frame_idx=int(frame_idx),
                    position=(float(pos[0]), float(pos[1]), float(pos[2])),
                    quat_wxyz=_unit_orientation(
                        orientations.get(int(frame_idx), (1.0, 0.0, 0.0, 0.0))
                    ),
                    scale=(1.0, 1.0, 1.0),
                )
                for frame_idx, pos in traj
            ]
    return annotate_ir_support_states(revised, depth)


def _preserve_part_geometry(
    ir: FactorizedSceneIR,
    sources: Mapping[str, PartGeometryNode | PartSpec],
    *,
    depth: CameraDepthBundle | None = None,
) -> FactorizedSceneIR:
    """Restore lifted 3D meshes/textures, ground real MoGe-2 3D trajectories, and normalize IR."""
    if not sources:
        return _normalize_ir_mechanics(_ground_keyframes_from_depth(ir, depth))
    revised = ir.model_copy(deep=True)
    by_entity: dict[str, list[PartGeometryNode | PartSpec]] = {}
    for source in sources.values():
        if isinstance(source, PartGeometryNode):
            by_entity.setdefault(source.entity_id, []).append(source)
    ordered_sources = list(sources.values())
    fallback_cursor = 0
    for entity in revised.entities:
        entity_pool = by_entity.get(entity.entity_id, [])
        for index, part in enumerate(entity.parts):
            source = sources.get(part.part_id)
            if source is None and index < len(entity_pool):
                source = entity_pool[index]
            if source is None and fallback_cursor < len(ordered_sources):
                source = ordered_sources[fallback_cursor]
            if source is None:
                continue
            fallback_cursor += 1
            geometry = source.model_dump(include=set(_GEOMETRY_FIELDS))
            geometry["rgba"] = source.rgba if isinstance(source, PartSpec) else source.mean_rgba
            entity.parts[index] = PartSpec.model_validate(part.model_dump() | geometry)
    return _normalize_ir_mechanics(_ground_keyframes_from_depth(revised, depth))


def _perception_context(
    tracks: InstanceTrackBundle | None,
    parts: MultiGranularityPartGraph | None,
    depth: CameraDepthBundle | None,
    visible_frames: int,
    fps: float,
) -> str:
    context: dict[str, Any] = {}
    if tracks is not None:
        context["detected_entity_ids"] = tracks.instance_ids
        if tracks.labels_by_instance:
            context["detected_labels_by_instance"] = tracks.labels_by_instance
        context["centroids_px_by_instance"] = {
            entity_id: [
                {"frame_idx": frame, "centroid_px": centroid}
                for frame, centroid in zip(tracks.frame_indices, centroids, strict=True)
                if 0 <= frame < visible_frames
            ]
            for entity_id, centroids in tracks.centroids_px_by_instance.items()
        }
        for field in ("detected_split_frame", "detected_compression_peak"):
            frame = getattr(tracks, field)
            if frame is not None and 0 <= frame < visible_frames:
                context[field] = frame
    if parts is not None:
        context["detected_parts_by_entity"] = {
            entity_id: [
                node.model_dump(mode="json", include={"part_id", "primitive", "size_m"})
                for node in nodes
            ]
            for entity_id, nodes in parts.parts_by_entity.items()
        }
        context["internal_adjacency"] = parts.internal_adjacency
    if depth is not None:
        context["camera_depth"] = depth.model_dump(
            mode="json",
            exclude={"estimator_id", "pointcloud_paths_by_instance"},
        )
        if parts is not None:
            entities = [
                EntitySpec(
                    entity_id=identity,
                    label=identity,
                    parts=[
                        PartSpec(
                            part_id=node.part_id,
                            label=node.label,
                            size_m=node.size_m,
                            local_offset_m=node.local_offset_m,
                        )
                        for node in nodes
                    ],
                )
                for identity, nodes in parts.parts_by_entity.items()
                if nodes
            ]
            grounded = _ground_keyframes_from_depth(
                FactorizedSceneIR(
                    case_token="telemetry",
                    num_frames=visible_frames,
                    fps=fps,
                    floor_z_m=depth.floor_z_m,
                    entities=entities,
                ),
                depth,
            )
            for entity in grounded.entities:
                entity.keyframes = [
                    pose for pose in entity.keyframes if pose.frame_idx < visible_frames
                ]
            context["motion_telemetry"] = _motion_telemetry(grounded, depth=depth)
    return json.dumps(context)


def _pose_bounds(entity: EntitySpec, pose: KeyframePose) -> tuple[np.ndarray, np.ndarray]:
    rotation = Rotation.from_quat(pose.quat_wxyz, scalar_first=True).as_matrix()
    scale = np.asarray(pose.scale)
    centers = [
        np.asarray(pose.position) + rotation @ (np.asarray(part.local_offset_m) * scale)
        for part in entity.parts
    ]
    halves = [np.abs(rotation) @ (np.asarray(part.size_m) * scale * 0.5) for part in entity.parts]
    return (
        np.min([center - half for center, half in zip(centers, halves, strict=True)], axis=0),
        np.max([center + half for center, half in zip(centers, halves, strict=True)], axis=0),
    )


def _sorted_unique_poses(entity: EntitySpec) -> list[KeyframePose]:
    return sorted(
        {pose.frame_idx: pose for pose in entity.keyframes}.values(),
        key=lambda pose: pose.frame_idx,
    )


def _scene_pose_bounds(
    ir: FactorizedSceneIR,
) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    return {
        entity.entity_id: {pose.frame_idx: _pose_bounds(entity, pose) for pose in entity.keyframes}
        for entity in ir.entities
    }


def _depth_support_evidence(
    entity: EntitySpec, depth: CameraDepthBundle | None
) -> SupportEvidence | None:
    if depth is None:
        return None
    evidence = depth.support_evidence_by_instance.get(entity.entity_id)
    if evidence is None and entity.split_parent_id:
        evidence = depth.support_evidence_by_instance.get(entity.split_parent_id)
    return evidence


def _vertical_kinematics(
    poses: list[KeyframePose], fps: float
) -> tuple[float | None, np.ndarray, np.ndarray]:
    if len(poses) < 3:
        empty = np.empty(0, dtype=np.float64)
        return None, empty, empty
    times = np.asarray([pose.frame_idx / fps for pose in poses], dtype=np.float64)
    zs = np.asarray([pose.position[2] for pose in poses], dtype=np.float64)
    velocities = np.diff(zs) / np.diff(times)
    accels = np.diff(velocities) / ((times[2:] - times[:-2]) * 0.5)
    return float(np.median(accels)), velocities, accels


def _is_supported_by_other_entity(
    entity_id: str,
    frame_idx: int,
    bottom: np.ndarray,
    top: np.ndarray,
    bounds: BoundsByEntity,
) -> bool:
    return any(
        identity != entity_id
        and other_bottom[2] < bottom[2]
        and abs(other_top[2] - bottom[2]) <= _SUPPORT_TOLERANCE_M
        and bool(np.all(other_top[:2] >= bottom[:2]))
        and bool(np.all(top[:2] >= other_bottom[:2]))
        for identity, frames in bounds.items()
        if frame_idx in frames
        for other_bottom, other_top in [frames[frame_idx]]
    )


def _classify_frame_support(
    entity: EntitySpec,
    poses: list[KeyframePose],
    bounds: BoundsByEntity,
    *,
    floor_z_m: float,
    floor_trusted: bool,
) -> tuple[list[int], list[int], list[int]]:
    entity_bounds = bounds.get(entity.entity_id, {})
    floor_frames: list[int] = []
    entity_frames: list[int] = []
    elevated_frames: list[int] = []
    for pose in poses:
        frame_bounds = entity_bounds.get(pose.frame_idx)
        bottom, top = _pose_bounds(entity, pose) if frame_bounds is None else frame_bounds
        if floor_trusted and float(bottom[2]) <= floor_z_m + _SUPPORT_TOLERANCE_M:
            floor_frames.append(pose.frame_idx)
        elif _is_supported_by_other_entity(entity.entity_id, pose.frame_idx, bottom, top, bounds):
            entity_frames.append(pose.frame_idx)
        else:
            elevated_frames.append(pose.frame_idx)
    return floor_frames, entity_frames, elevated_frames


def _sustained_fall_acceleration(
    poses: list[KeyframePose],
    elevated_set: set[int],
    velocities: np.ndarray,
    accels: np.ndarray,
) -> float | None:
    """Return median downward acceleration of a sustained elevated falling run, if any."""
    if len(poses) < 3 or not elevated_set:
        return None
    zs = [pose.position[2] for pose in poses]
    n = len(poses)
    idx = 0
    best_accel: float | None = None
    while idx < n - 1:
        if zs[idx + 1] >= zs[idx]:
            idx += 1
            continue
        start = idx
        while idx < n - 1 and zs[idx + 1] < zs[idx]:
            idx += 1
        end = idx
        elevated_interior = [k for k in range(start + 1, end) if poses[k].frame_idx in elevated_set]
        if not elevated_interior:
            continue
        fall_end = min(end, elevated_interior[-1] + 1)
        if zs[fall_end] - zs[start] > -_FALL_DROP_MIN_M:
            continue
        seg_median = float(np.median([float(accels[k - 1]) for k in elevated_interior]))
        if seg_median <= _FALL_SEGMENT_ACCEL_THRESHOLD_MPS2 and float(
            velocities[fall_end - 1]
        ) < float(velocities[start]):
            best_accel = seg_median if best_accel is None else min(best_accel, seg_median)
    return best_accel


def _resolve_support_state(
    *,
    explicit_depth_state: SupportState | None,
    pose_count: int,
    supported_count: int,
    acceleration: float | None,
    fall_accel: float | None,
    z_span_m: float,
) -> SupportState:
    if explicit_depth_state is not None:
        return explicit_depth_state
    if pose_count == 0:
        return SupportState.UNKNOWN
    if fall_accel is not None:
        return SupportState.DISPROVED
    if supported_count * 2 >= pose_count:
        return SupportState.OBSERVED
    is_free_fall = (
        acceleration is not None
        and acceleration <= _FREE_FALL_ACCEL_THRESHOLD_MPS2
        and z_span_m >= 0.01
    )
    return SupportState.DISPROVED if is_free_fall else SupportState.UNKNOWN


def _evaluate_entity_support(
    entity: EntitySpec,
    ir_or_bounds: FactorizedSceneIR | BoundsByEntity,
    *,
    floor_z_m: float,
    floor_confidence: float = 0.0,
    depth_evidence: SupportEvidence | None = None,
    fps: float | None = None,
) -> tuple[SupportState, float | None, list[int], list[int], list[int], bool]:
    if isinstance(ir_or_bounds, FactorizedSceneIR):
        bounds: BoundsByEntity = _scene_pose_bounds(ir_or_bounds)
        fps_val = ir_or_bounds.fps if fps is None else fps
    else:
        bounds = ir_or_bounds
        fps_val = 10.0 if fps is None else fps

    poses = _sorted_unique_poses(entity)
    acceleration, velocities, accels = _vertical_kinematics(poses, fps_val)
    floor_trusted = floor_confidence >= _SUPPORT_CONFIDENCE_THRESHOLD or depth_evidence is None
    floor_frames, entity_frames, elevated_frames = _classify_frame_support(
        entity, poses, bounds, floor_z_m=floor_z_m, floor_trusted=floor_trusted
    )
    fall_accel = _sustained_fall_acceleration(poses, set(elevated_frames), velocities, accels)
    free_fall = (acceleration is not None and abs(acceleration + 9.81) < 2.0) or (
        fall_accel is not None and abs(fall_accel + 9.81) < 2.0
    )
    explicit_depth_state = (
        depth_evidence.state
        if depth_evidence is not None
        and depth_evidence.confidence >= _SUPPORT_CONFIDENCE_THRESHOLD
        and depth_evidence.state in {SupportState.OBSERVED, SupportState.DISPROVED}
        else None
    )
    z_values = [pose.position[2] for pose in poses]
    z_span_m = (max(z_values) - min(z_values)) if z_values else 0.0
    support_state = _resolve_support_state(
        explicit_depth_state=explicit_depth_state,
        pose_count=len(poses),
        supported_count=len(floor_frames) + len(entity_frames),
        acceleration=acceleration,
        fall_accel=fall_accel,
        z_span_m=z_span_m,
    )
    if support_state == SupportState.DISPROVED or free_fall:
        unsupported_frames = list(elevated_frames)
        unknown_support_frames: list[int] = []
    elif explicit_depth_state == SupportState.OBSERVED:
        unsupported_frames = []
        unknown_support_frames = []
    else:
        unsupported_frames = []
        unknown_support_frames = list(elevated_frames)
    return (
        support_state,
        acceleration,
        entity_frames,
        unknown_support_frames,
        unsupported_frames,
        free_fall,
    )


def infer_entity_support_state(
    entity: EntitySpec,
    ir_or_bounds: FactorizedSceneIR | BoundsByEntity,
    *,
    floor_z_m: float,
    floor_confidence: float = 0.0,
    depth_evidence: SupportEvidence | None = None,
    fps: float | None = None,
) -> SupportState:
    """Infer engine-agnostic tri-state support without modifying entity poses."""
    state, *_ = _evaluate_entity_support(
        entity,
        ir_or_bounds,
        floor_z_m=floor_z_m,
        floor_confidence=floor_confidence,
        depth_evidence=depth_evidence,
        fps=fps,
    )
    return state


def annotate_ir_support_states(
    ir: FactorizedSceneIR,
    depth: CameraDepthBundle | None = None,
    *,
    preserved_states: Mapping[str, SupportState] | None = None,
) -> FactorizedSceneIR:
    """Populate each entity's support_state from depth evidence and observed kinematics."""
    revised = ir.model_copy(deep=True)
    bounds = _scene_pose_bounds(revised)
    floor_z = depth.floor_z_m if depth is not None else revised.floor_z_m
    floor_confidence = depth.floor_confidence if depth is not None else 0.0
    for entity in revised.entities:
        evidence = _depth_support_evidence(entity, depth)
        if evidence is None and preserved_states is not None:
            prior = preserved_states.get(entity.entity_id)
            if prior is None and entity.split_parent_id:
                prior = preserved_states.get(entity.split_parent_id)
            if prior is not None and prior != SupportState.UNKNOWN:
                entity.support_state = prior
                continue
        entity.support_state = infer_entity_support_state(
            entity,
            bounds,
            floor_z_m=floor_z,
            floor_confidence=floor_confidence,
            depth_evidence=evidence,
            fps=revised.fps,
        )
    return revised


def _motion_telemetry(
    ir: FactorizedSceneIR,
    depth: CameraDepthBundle | None = None,
) -> dict[str, Any]:
    bounds = _scene_pose_bounds(ir)
    floor_z = depth.floor_z_m if depth is not None else ir.floor_z_m
    floor_confidence = depth.floor_confidence if depth is not None else 0.0
    telemetry: dict[str, Any] = {}
    for entity in ir.entities:
        evidence = _depth_support_evidence(entity, depth)
        (
            support_state,
            acceleration,
            entity_supported,
            unknown_support,
            unsupported,
            free_fall,
        ) = _evaluate_entity_support(
            entity,
            bounds,
            floor_z_m=floor_z,
            floor_confidence=floor_confidence,
            depth_evidence=evidence,
            fps=ir.fps,
        )
        telemetry[entity.entity_id] = {
            "vertical_acceleration_mps2": acceleration,
            "support_state": support_state.value,
            "entity_supported_frames": entity_supported,
            "unknown_support_frames": unknown_support,
            "unsupported_frames": unsupported,
            "free_fall": free_fall,
        }
    return telemetry


def factorized_prompt_digest() -> str:
    """Fingerprint the complete versioned prompt contract."""
    payload = json.dumps(["prompt-features-v2", FACTORIZED_SYSTEM_PROMPT, _COMPACT_IR_CONTRACT])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class _CompletionsEndpoint(Protocol):
    def create(self, **_: Any) -> Any: ...


class _ChatNamespace(Protocol):
    @property
    def completions(self) -> _CompletionsEndpoint: ...


class ChatCompletionsClient(Protocol):
    """Minimal structural interface satisfied by `openai.OpenAI` and unit-test doubles."""

    @property
    def chat(self) -> _ChatNamespace: ...


def compute_union_alpha_bbox(
    paths: list[Path],
    alpha_threshold: int = 16,
    pad_ratio: float = 0.15,
) -> tuple[int, int, int, int] | None:
    """Compute a shared (x0, y0, x1, y1) foreground bounding box across sampled RGBA frames."""
    x0: int | None = None
    y0: int | None = None
    x1 = 0
    y1 = 0
    img_w = 0
    img_h = 0

    lut = [255 if val >= alpha_threshold else 0 for val in range(256)]
    for path in paths:
        with Image.open(path) as img:
            rgba = img.convert("RGBA")
            img_w, img_h = rgba.size
            bbox = rgba.getchannel("A").point(lut).getbbox()
            if bbox is None:
                continue
            bx0, by0, bx1, by1 = bbox
            x0 = bx0 if x0 is None else min(x0, bx0)
            y0 = by0 if y0 is None else min(y0, by0)
            x1 = max(x1, bx1)
            y1 = max(y1, by1)

    if x0 is None or y0 is None or img_w <= 0 or img_h <= 0:
        return None

    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    pad_x = round(bw * pad_ratio)
    pad_y = round(bh * pad_ratio)
    return (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(img_w, x1 + pad_x),
        min(img_h, y1 + pad_y),
    )


_COMPACT_IR_CONTRACT = """\
Required JSON schema (output ONLY valid JSON, no markdown, no explanation):
{
  "case_token": "<string>",
  "num_frames": <int>,
  "fps": <actual clip fps>,
  "floor_z_m": 0.0,
  "entities": [
    {
      "entity_id": "<use detected entity_id>",
      "label": "<short object name>",
      "topology": "intact|detachable_coupling|fission_split|articulated_joint|merging_adhesion",
      "forcing": "autonomous|agent_grasp|tool_mediated|self_actuated",
      "observability": "fully_visible|contact_occluded|enclosed_unobserved",
      "is_kinematic_carrier": false,
      "split_parent_id": null,
      "parts": [
        {
          "part_id": "<use detected part_id>",
          "label": "<part name>",
          "constitutive": "rigid|elastic_solid|flexible_1d_2d|plastic_or_fracture|fluid_or_multiphysics",
          "interface": "convex_hull|hollow_cavity|boundary_attachment|friction_support",
          "stiffness_tier": "soft|medium|stiff",
          "primitive": "box|sphere|cylinder|capsule",
          "size_m": [0.08, 0.08, 0.08],
          "mass_kg": 0.2
        }
      ],
      "keyframes": [
        {"frame_idx": 0, "position": [0.0, 0.0, 0.12], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
      ]
    }
  ],
  "constraints": [
    {
      "constraint_id": "<id>",
      "kind": "bilateral_coupling|cohesive_interface|boundary_attachment|revolute_joint|prismatic_joint|pairwise_contact_exclusion|hollow_shell_collider",
      "part_a": "<part_id>",
      "part_b": "<part_id>",
      "persistent": false,
      "active_from_frame": 0,
      "release_frame": null
    }
  ],
  "handover_windows": [],
  "notes": []
}
Rules:
- Bright regions are the segmented target entities; dimmed regions show real contextual tabletop and human hands/arms. Use the dimmed hands to determine which entity is actively held/driven (`forcing="agent_grasp"`, `is_kinematic_carrier=true`) vs. which entity responds physically under gravity/contact (`forcing="autonomous"`, `is_kinematic_carrier=false`).
- Keep JSON compact (minimal whitespace, no extra keys): emit at most 2 keyframes per entity (start and end frame); dense metric 3D trajectories are grounded automatically from camera_depth downstream.
- Distinguish active kinematic tools / hand-held drivers (e.g. knife, pressing rod, tongs/clip) with is_kinematic_carrier=true and forcing="agent_grasp", vs carried/physical targets with is_kinematic_carrier=false.
- COUPLING RULE: Whenever a gripper/tongs/clip/tool clamps, holds, lifts, or carries another object together (e.g. tongs lifting a cup), set the gripper `is_kinematic_carrier=true, forcing="agent_grasp"` and the carried object `is_kinematic_carrier=false, topology="detachable_coupling", forcing="tool_mediated"`, AND emit a `bilateral_coupling` constraint with `part_a=<gripper_part_id>, part_b=<carried_part_id>, persistent=true` (or `release_frame` if released). Do NOT emit `bilateral_coupling` for cutting/slicing/pressing tools (e.g. knife cutting an apple or rod pressing a ball)—their target must remain `forcing="autonomous"` without welding.
- For gravity/free-fall/dropping/toppling/bouncing/compression targets, set forcing="autonomous" and is_kinematic_carrier=false so L3 physics activates.
- CRITICAL OOD RULE: If ANY entity or scene interaction involves a syringe, pipette, dropper, liquid puddle, pouring, drawing/ejecting fluid (cola/water), splashing, smoke, or combustion/flame, you MUST set that part's `constitutive="fluid_or_multiphysics"` (EVEN IF the syringe barrel is plastic!) so the engine routes to L0_OOD.
- For hollow container containment (cups/lids covering objects), set constitutive="rigid", interface="hollow_cavity", and include hollow_shell={"container_part_id": "...", "occupant_entity_id": "...", "open_face": "-z"}.
- For cutting/splitting into 2 halves, emit 2 entities with topology="fission_split", split_parent_id="parent", and a cohesive_interface constraint with release_frame (keep rigid parts so cohesive_interface compiles cleanly).
- For elastic squeezing/compression (soft sponge/wire ball), set constitutive="elastic_solid", stiffness_tier="soft" (continuum grid spacing is scaled automatically from part size_m).
"""


def _encode_image_data_url(
    path: Path,
    *,
    max_side: int = 384,
    crop_box: tuple[int, int, int, int] | None = None,
) -> str:
    import numpy as np

    with Image.open(path) as img:
        rgba = img.convert("RGBA")
        if crop_box is not None:
            rgba = rgba.crop(crop_box)
        arr = np.asarray(rgba)
        bg_px = arr[arr[..., 3] < 16, :3]
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        rgb = arr[..., :3].astype(np.float32)
        if bg_px.size >= 64 and float(bg_px.std()) > 5.0:
            # Show bright foreground objects over 45%-dimmed real tabletop/hand context.
            comp = np.clip(rgb * alpha + (rgb * 0.45 + 15.0) * (1.0 - alpha), 0, 255).astype(
                np.uint8
            )
        else:
            comp = np.clip(rgb * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(comp, mode="RGB")
        pil_img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_json_text(raw_text: str) -> str:
    raw_text = _THINK_BLOCK_RE.sub("", raw_text)
    raw_text = re.split(r"</think\s*>", raw_text, flags=re.IGNORECASE)[-1]
    if re.search(r"<think\b", raw_text, flags=re.IGNORECASE):
        raise ValueError("VLM output contains an unterminated think block")
    match = _JSON_BLOCK_RE.search(raw_text)
    if match is not None:
        raw_text = match.group(1)
    start = raw_text.find("{")
    if start != -1:
        _, end = json.JSONDecoder().raw_decode(raw_text[start:])
        return raw_text[start : start + end]
    return raw_text.strip()


def _compact_ir_for_refiner(ir: FactorizedSceneIR) -> str:
    """Serialize IR without bulky file paths or dense trajectories to stay well within VLM context."""
    payload = ir.model_dump(mode="json")
    for ent in payload.get("entities", []):
        kfs = ent.get("keyframes") or []
        if len(kfs) > 2:
            ent["keyframes"] = [kfs[0], kfs[-1]]
        for part in ent.get("parts", []):
            for bulky in ("mesh_path", "texture_path", "collision_mesh_paths"):
                part.pop(bulky, None)
    return json.dumps(payload, separators=(",", ":"))


def _restore_dense_keyframes(
    revised: FactorizedSceneIR, original: FactorizedSceneIR
) -> FactorizedSceneIR:
    """Keep dense metric trajectories and support states from the original IR."""
    orig_by_id = {ent.entity_id: ent.keyframes for ent in original.entities if ent.keyframes}
    orig_support = {ent.entity_id: ent.support_state for ent in original.entities}
    updated = revised.model_copy(deep=True)
    for ent in updated.entities:
        orig_kf = orig_by_id.get(ent.entity_id)
        if orig_kf and len(ent.keyframes) < len(orig_kf):
            ent.keyframes = [kf.model_copy(deep=True) for kf in orig_kf]
    return annotate_ir_support_states(updated, preserved_states=orig_support)


@dataclass
class OpenAICompatVlmClient:
    """OpenAI-compatible Vision-Language client emitting validated FactorizedSceneIR."""

    config: VlmConfig
    client: ChatCompletionsClient | None = None

    def _get_client(self) -> ChatCompletionsClient:
        if self.client is None:
            self.client = cast(
                ChatCompletionsClient,
                OpenAI(
                    base_url=self.config.base_url,
                    api_key=self.config.api_key,
                    timeout=self.config.timeout_s,
                ),
            )
        return self.client

    def propose_ir(
        self,
        case: MvoikCase,
        *,
        max_frames: int = 6,
        tracks: InstanceTrackBundle | None = None,
        parts: MultiGranularityPartGraph | None = None,
        depth: CameraDepthBundle | None = None,
        cutoff_frame: int | None = None,
    ) -> FactorizedSceneIR:
        """Propose an initial FactorizedSceneIR strictly from anonymized prefix frames."""
        if cutoff_frame is not None and cutoff_frame < 1:
            raise ValueError("cutoff_frame must be positive")
        visible_count = min(len(case.input_frames), case.num_frames)
        if cutoff_frame is not None:
            visible_count = min(visible_count, cutoff_frame)
        if tracks is not None:
            visible_count = min(visible_count, tracks.cutoff_frame)
        visible_frames = case.input_frames[:visible_count]
        indices = sample_frame_indices(len(visible_frames), max_frames=min(max_frames, 6))
        sampled_paths = [visible_frames[idx] for idx in indices]
        crop_box = compute_union_alpha_bbox(sampled_paths, pad_ratio=0.35)
        case_token = anonymize_case_token(case.case_id)

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Analyze clip '{case_token}' ({len(visible_frames)} visible frames; "
                    f"sampled indices {indices}; full clip length {case.num_frames}; "
                    f"original image size {case.width}x{case.height}; fps {case.fps}). "
                    "Use the detected entity and part IDs unchanged. Only prefix evidence is "
                    "observed; do not describe later frames as observations. "
                    "Centroids use full-original-frame pixels, not cropped image coordinates.\n"
                    f"Perception:\n{_perception_context(tracks, parts, depth, visible_count, case.fps)}\n"
                    f"{_COMPACT_IR_CONTRACT}"
                ),
            }
        ]
        content.extend(
            {
                "type": "image_url",
                "image_url": {"url": _encode_image_data_url(path, crop_box=crop_box)},
            }
            for path in sampled_paths
        )
        ir = self._call_and_parse(content, case_token=case_token)
        ir.fps = case.fps
        sources = {
            node.part_id: node
            for nodes in (parts.parts_by_entity.values() if parts is not None else [])
            for node in nodes
        }
        return _preserve_part_geometry(ir, sources, depth=depth)

    def refine_ir(
        self,
        ir: FactorizedSceneIR,
        diagnostics: PhysicsDiagnostics,
        *,
        round_idx: int,
    ) -> FactorizedSceneIR:
        """Revise a FactorizedSceneIR given structured PhysicsDiagnostics from the simulator."""
        prompt = (
            f"Diagnostic revision round {round_idx}. Fix physical anomalies while preserving "
            "valid orthogonal axes and Entity/Part granularity. Output compact valid JSON "
            "(at most 2 keyframes per entity; file paths and dense trajectories are restored automatically).\n"
            f"Current IR:\n{_compact_ir_for_refiner(ir)}\n"
            f"Motion telemetry:\n{json.dumps(_motion_telemetry(ir))}\n"
            f"Simulator Diagnostics:\n{json.dumps(diagnostics.model_dump(mode='json'), separators=(',', ':'))}"
        )
        revised = self._call_and_parse([{"type": "text", "text": prompt}], case_token=ir.case_token)
        restored = _preserve_part_geometry(
            revised, {part.part_id: part for entity in ir.entities for part in entity.parts}
        )
        return _restore_dense_keyframes(restored, ir)

    def _call_and_parse(
        self,
        user_content: list[dict[str, Any]],
        *,
        case_token: str,
        max_attempts: int = 3,
    ) -> FactorizedSceneIR:
        base_messages: list[dict[str, Any]] = [
            {"role": "system", "content": FACTORIZED_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        messages = list(base_messages)
        total_tokens = 0
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            temp = self.config.temperature if attempt == 0 else max(self.config.temperature, 0.2)
            resp = self._get_client().chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=temp,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object"},
            )
            raw_text = str(resp.choices[0].message.content or "")
            total_tokens += int(getattr(getattr(resp, "usage", None), "total_tokens", 0) or 0)
            try:
                payload = json.loads(_extract_json_text(raw_text))
                ir = FactorizedSceneIR.model_validate(payload)
                return ir.model_copy(
                    update={
                        "case_token": case_token,
                        "reasoner_tag": f"vlm:{self.config.model}",
                        "reasoner_tokens_used": total_tokens,
                    }
                )
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    break
                messages = [
                    *base_messages,
                    {"role": "assistant", "content": raw_text[:600]},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed JSON/FactorizedSceneIR validation: {exc}. "
                            "Output ONLY a single compact valid JSON object conforming to "
                            "FactorizedSceneIR with at most 2 keyframes per entity and no prose."
                        ),
                    },
                ]
        raise ValueError(
            f"VLM output failed FactorizedSceneIR validation: {last_exc}"
        ) from last_exc
