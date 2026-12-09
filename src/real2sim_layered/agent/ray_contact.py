"""Physics-first, ray-consistent non-penetrating contact depth disambiguation.

Strictly enforces the architecture contract invariant:
- Never infer 3D contact from single-frame 2D mask adjacency or "should touch" assumptions.
- Trigger depth disambiguation only from temporal Newtonian/force-balance evidence.
- Constrain every position adjustment strictly to the calibrated pinhole camera ray
  p(lambda) = o_cam + lambda * (p_0 - o_cam) with non-penetrating signed distance d >= 0.
- Surface unresolved off-ray geometric residuals in diagnostics rather than hiding them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from real2sim_layered.schemas import (
    CameraDepthBundle,
    ConstitutiveKind,
    EntitySpec,
    FactorizedSceneIR,
    MechanicsConstraintKind,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.schemas.pipeline import (
    DistanceQuery,
    DistanceStatus,
    PhysicsBackendProtocol,
    PhysicsSessionProtocol,
)
from real2sim_layered.sim.trajectory import EntityPoseTrajectory


@dataclass(frozen=True)
class RayContactResolution:
    """Updated IR plus transparent resolved-pair logs and unresolved off-ray residuals."""

    ir: FactorizedSceneIR
    resolved_pairs: tuple[str, ...] = ()
    residual_diagnostics: tuple[str, ...] = ()


def _rigid_primary_part_id(entity: EntitySpec) -> str | None:
    for part in entity.parts:
        if part.constitutive == ConstitutiveKind.RIGID:
            return part.part_id
    return None


def _entity_bottom_z(entity: EntitySpec, pos: Vec3) -> float:
    half_z = max((part.size_m[2] * 0.5 for part in entity.parts), default=0.02)
    return float(pos[2]) - half_z


def _trajectory_stats(
    entity: EntitySpec, fps: float
) -> tuple[np.ndarray, float, float, float, float]:
    """Return (mean_vel_mps, max_disp_m, peak_speed_mps, z_lift_m, min_bottom_z_m)."""
    ordered = sorted(entity.keyframes, key=lambda kf: kf.frame_idx)
    if len(ordered) < 2:
        p0 = ordered[0].position if ordered else (0.0, 0.0, 0.0)
        return np.zeros(3, dtype=float), 0.0, 0.0, 0.0, _entity_bottom_z(entity, p0)
    pts = np.asarray([kf.position for kf in ordered], dtype=float)
    times = np.asarray([kf.frame_idx / max(fps, 1e-6) for kf in ordered], dtype=float)
    dt = np.maximum(np.diff(times), 1e-3)
    vels = np.diff(pts, axis=0) / dt[:, None]
    speeds = np.linalg.norm(vels, axis=1)
    max_disp = float(np.max(np.linalg.norm(pts - pts[0], axis=1)))
    z_lift = float(np.max(pts[:, 2]) - pts[0, 2])
    min_bottom = min(_entity_bottom_z(entity, tuple(p)) for p in pts)
    return np.mean(vels, axis=0), max_disp, float(np.max(speeds)), z_lift, min_bottom


def _has_newtonian_interaction_evidence(
    carrier: EntitySpec,
    target: EntitySpec,
    *,
    floor_z: float,
    fps: float,
    explicitly_coupled: bool,
) -> bool:
    """Require temporal Newtonian/force-balance violation before disambiguating contact depth."""
    if len(carrier.keyframes) < 2 or len(target.keyframes) < 2:
        return False
    v_c, disp_c, speed_c, _, _ = _trajectory_stats(carrier, fps)
    v_t, disp_t, speed_t, lift_t, min_bottom_t = _trajectory_stats(target, fps)

    # Reject completely static floor-supported targets (guards against pure 2D visual occlusion).
    is_suspended = min_bottom_t > floor_z + 0.018
    is_lifted = lift_t > 0.008
    is_moving = disp_t > 0.012 and speed_t > 0.015
    if not (is_suspended or is_lifted or is_moving):
        return False

    # Require the driver/carrier itself to exhibit motion consistent with forcing.
    if disp_c <= 0.008 and speed_c <= 0.012:
        return False

    norm_c, norm_t = float(np.linalg.norm(v_c)), float(np.linalg.norm(v_t))
    if norm_c <= 1e-3 or norm_t <= 1e-3 or not is_moving:
        return False
    frames = sorted(
        {pose.frame_idx for pose in carrier.keyframes}
        & {pose.frame_idx for pose in target.keyframes}
    )
    if len(frames) < 3:
        return False
    carrier_poses = {pose.frame_idx: np.asarray(pose.position) for pose in carrier.keyframes}
    target_poses = {pose.frame_idx: np.asarray(pose.position) for pose in target.keyframes}
    times = np.diff(frames) / fps
    carrier_motion = np.diff([carrier_poses[frame] for frame in frames], axis=0) / times[:, None]
    target_motion = np.diff([target_poses[frame] for frame in frames], axis=0) / times[:, None]
    separation = [np.linalg.norm(carrier_poses[frame] - target_poses[frame]) for frame in frames]
    extent = sum(max(part.size_m) for entity in (carrier, target) for part in entity.parts)
    return explicitly_coupled or bool(
        max(separation) <= extent
        and np.linalg.norm(carrier_motion - target_motion) <= 0.25 * np.linalg.norm(carrier_motion)
        and np.linalg.norm(np.diff(target_motion, axis=0)) > 0.01
    )


def _ray_point(cam_pos: np.ndarray, anchor: np.ndarray, lam: float) -> np.ndarray:
    return cam_pos + lam * (anchor - cam_pos)


class _UnsupportedProbe(ValueError):
    pass


@dataclass(frozen=True)
class _RayProbe:
    session: PhysicsSessionProtocol
    query: DistanceQuery
    camera: np.ndarray
    anchor: np.ndarray

    def distance(self, lam: float) -> float:
        position = _ray_point(self.camera, self.anchor, lam)
        result = self.session.probe_distance(
            self.query.model_copy(
                update={
                    "candidate_pos_a": tuple(float(value) for value in position),
                }
            )
        )
        if result.status == DistanceStatus.UNSUPPORTED or result.distance_m is None:
            raise _UnsupportedProbe(result.note or "distance query unsupported")
        if not math.isfinite(result.distance_m):
            raise _UnsupportedProbe("nonfinite signed distance")
        return result.distance_m - (
            result.tolerance_m if result.status == DistanceStatus.BOUNDED else 0.0
        )


def _solve_on_ray_signed_distance(
    probe: _RayProbe, bounds: tuple[float, float]
) -> tuple[float, float, bool] | None:
    lam_min, lam_max = bounds
    nearest = min(lam_max, max(lam_min, 1.0))
    lams = sorted({*np.linspace(lam_min, lam_max, 121).tolist(), nearest})
    distances = [probe.distance(lam) for lam in lams]
    roots = []
    for index, (left, right) in enumerate(pairwise(lams)):
        dist_left, dist_right = distances[index : index + 2]
        if (dist_left >= 0) == (dist_right >= 0):
            continue
        positive, negative = (left, right) if dist_left >= 0 else (right, left)
        for _ in range(32):
            middle = (positive + negative) * 0.5
            if probe.distance(middle) >= 0:
                positive = middle
            else:
                negative = middle
        roots.append((positive, probe.distance(positive)))
    initial = distances[lams.index(nearest)]
    if roots:
        lam, distance = min(roots, key=lambda item: abs(item[0] - 1.0))
        return lam, distance, True
    feasible = [
        (lam, distance) for lam, distance in zip(lams, distances, strict=True) if distance >= 0
    ]
    if not feasible:
        return None
    if initial >= 0:
        return nearest, initial, initial <= 1e-6
    lam, distance = min(feasible, key=lambda item: abs(item[0] - 1.0))
    return lam, distance, distance <= 1e-6


def _floor_feasible_range(
    entity: EntitySpec, cam_pos: np.ndarray, floor_z: float
) -> tuple[float, float] | None:
    lower, upper = 0.65, 1.55
    clearance = floor_z + 0.005
    for pose in entity.keyframes:
        vertical = pose.position[2] - cam_pos[2]
        if abs(vertical) < 1e-12:
            if cam_pos[2] < clearance:
                return None
        elif vertical > 0:
            lower = max(lower, (clearance - cam_pos[2]) / vertical)
        else:
            upper = min(upper, (clearance - cam_pos[2]) / vertical)
    return (lower, upper) if lower <= upper else None


def _scale_entity_keyframes_on_ray(entity: EntitySpec, cam_pos: np.ndarray, lam: float) -> None:
    for kf in entity.keyframes:
        shifted = _ray_point(cam_pos, np.asarray(kf.position, dtype=float), lam)
        kf.position = (
            float(shifted[0]),
            float(shifted[1]),
            float(shifted[2]),
        )


def _build_kinematic_probe_ir(ir: FactorizedSceneIR) -> FactorizedSceneIR | None:
    rigid_entities = [
        entity.model_copy(
            update={
                "is_kinematic_carrier": True,
                "parts": [p for p in entity.parts if p.constitutive == ConstitutiveKind.RIGID],
            },
            deep=True,
        )
        for entity in ir.entities
        if any(p.constitutive == ConstitutiveKind.RIGID for p in entity.parts)
    ]
    if len(rigid_entities) < 2:
        return None
    return ir.model_copy(
        update={"entities": rigid_entities, "constraints": [], "handover_windows": []},
        deep=True,
    )


def _collect_candidate_pairs(ir: FactorizedSceneIR) -> list[tuple[str, str, bool]]:
    part_owner = {part_id: ent.entity_id for part_id, (ent, _) in ir.part_map().items()}
    explicit_pairs = {
        (part_owner[c.part_a], part_owner[c.part_b])
        for c in ir.constraints
        if c.kind
        in {
            MechanicsConstraintKind.BILATERAL_COUPLING,
            MechanicsConstraintKind.COHESIVE_INTERFACE,
        }
        and c.part_a in part_owner
        and c.part_b in part_owner
        and part_owner[c.part_a] != part_owner[c.part_b]
    }
    candidates = [(ea_id, eb_id, True) for ea_id, eb_id in sorted(explicit_pairs)]
    seen = set(explicit_pairs)
    for ea in ir.entities:
        if not ea.is_kinematic_carrier:
            continue
        for eb in ir.entities:
            pair = (ea.entity_id, eb.entity_id)
            if eb.entity_id != ea.entity_id and not eb.is_kinematic_carrier and pair not in seen:
                candidates.append((ea.entity_id, eb.entity_id, False))
    return candidates


def _contact_backend(backend: PhysicsBackendProtocol | None) -> PhysicsBackendProtocol:
    if backend is not None:
        return backend
    from real2sim_layered.sim import build_backend_registry

    return build_backend_registry().get("mujoco")


def resolve_ray_consistent_contacts(
    ir: FactorizedSceneIR,
    depth: CameraDepthBundle | None,
    *,
    backend: PhysicsBackendProtocol | None = None,
) -> RayContactResolution:
    """Disambiguate coupled trajectories using protocol distance queries on calibrated rays."""
    if depth is None or len(ir.entities) < 2:
        return RayContactResolution(ir=ir)
    if _build_kinematic_probe_ir(ir) is None:
        return RayContactResolution(ir=ir)

    revised = ir.model_copy(deep=True)
    candidates = _collect_candidate_pairs(revised)
    if not candidates:
        return RayContactResolution(ir=revised)

    entities_by_id = {entity.entity_id: entity for entity in revised.entities}
    backend = _contact_backend(backend)
    cam_pos = np.asarray(depth.camera.position, dtype=float)
    resolved_pairs: list[str] = []
    residuals: list[str] = []
    adjusted: set[str] = set()

    for ea_id, eb_id, explicit in candidates:
        ea, eb = entities_by_id.get(ea_id), entities_by_id.get(eb_id)
        if ea_id in adjusted or ea is None or eb is None:
            continue
        pa, pb = _rigid_primary_part_id(ea), _rigid_primary_part_id(eb)
        if (
            pa is None
            or pb is None
            or not ea.keyframes
            or not eb.keyframes
            or (
                not explicit
                and not _has_newtonian_interaction_evidence(
                    ea, eb, floor_z=revised.floor_z_m, fps=revised.fps, explicitly_coupled=explicit
                )
            )
        ):
            continue

        frame = next(
            (
                constraint.active_from_frame
                for constraint in revised.constraints
                if {constraint.part_a, constraint.part_b} == {pa, pb}
                and constraint.kind
                in {
                    MechanicsConstraintKind.BILATERAL_COUPLING,
                    MechanicsConstraintKind.COHESIVE_INTERFACE,
                }
            ),
            0,
        )
        pose = EntityPoseTrajectory.from_entity(ea).evaluate(float(frame))
        assert pose is not None
        anchor_a, rotation = pose
        bounds = _floor_feasible_range(ea, cam_pos, revised.floor_z_m)
        if bounds is None:
            residuals.append(f"ray_contact_residual:{pa}<->{pb}:infeasible floor clearance")
            continue
        probe_ir = _build_kinematic_probe_ir(revised)
        assert probe_ir is not None
        probe = _RayProbe(
            backend.compile(probe_ir),
            DistanceQuery(
                part_a=pa,
                part_b=pb,
                time_s=frame / revised.fps,
                candidate_quat_a=tuple(rotation.as_quat(scalar_first=True)),
            ),
            cam_pos,
            anchor_a,
        )
        try:
            solved = _solve_on_ray_signed_distance(probe, bounds)
        except _UnsupportedProbe as exc:
            residuals.append(f"ray_contact_residual:{pa}<->{pb}:unsupported:{exc}")
            continue
        if solved is None:
            residuals.append(
                f"ray_contact_residual:{pa}<->{pb}:no nonpenetrating floor-feasible lambda"
            )
            continue
        lam_star, d_star, tangent = solved
        if lam_star != 1.0:
            _scale_entity_keyframes_on_ray(ea, cam_pos, lam_star)
            adjusted.add(ea_id)
        if tangent:
            resolved_pairs.append(f"{pa}<->{pb}:d={d_star * 1000.0:.2f}mm@lambda={lam_star:.3f}")
        else:
            residuals.append(
                f"ray_contact_residual:{pa}<->{pb}:min_on_ray_dist={d_star * 1000.0:.2f}mm@lambda={lam_star:.3f}"
            )

    return RayContactResolution(
        ir=revised,
        resolved_pairs=tuple(resolved_pairs),
        residual_diagnostics=tuple(residuals),
    )
