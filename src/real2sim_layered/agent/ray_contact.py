"""Physics-first, ray-consistent non-penetrating contact depth disambiguation.

Strictly enforces the architecture contract invariant:
- Never infer 3D contact from single-frame 2D mask adjacency or "should touch" assumptions.
- Trigger depth disambiguation only from temporal Newtonian/force-balance evidence.
- Constrain every position adjustment strictly to the calibrated pinhole camera ray
  p(lambda) = o_cam + lambda * (p_0 - o_cam) with non-penetrating signed distance d >= 0.
- Surface unresolved off-ray geometric residuals in diagnostics rather than hiding them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from real2sim_layered.schemas import (
    CameraDepthBundle,
    ConstitutiveKind,
    EntitySpec,
    FactorizedSceneIR,
    MechanicsConstraintKind,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.sim._mujoco import body_name_id
from real2sim_layered.sim.backends.mujoco import MuJoCoBackend, MuJoCoSession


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

    if explicitly_coupled:
        return True

    # For uncoupled pairs, require correlated motion (anti-gravity lift) or close approach.
    norm_c, norm_t = float(np.linalg.norm(v_c)), float(np.linalg.norm(v_t))
    if is_lifted and norm_c > 1e-3 and norm_t > 1e-3:
        cos_sim = float(np.dot(v_c, v_t) / (norm_c * norm_t))
        if cos_sim > 0.55:
            return True
    p_c0 = np.asarray(sorted(carrier.keyframes, key=lambda k: k.frame_idx)[0].position, dtype=float)
    p_t0 = np.asarray(sorted(target.keyframes, key=lambda k: k.frame_idx)[0].position, dtype=float)
    return is_moving and float(np.linalg.norm(p_c0 - p_t0)) < 0.16


def _ray_point(cam_pos: np.ndarray, anchor: np.ndarray, lam: float) -> np.ndarray:
    return cam_pos + lam * (anchor - cam_pos)


def _solve_on_ray_signed_distance(
    session: MuJoCoSession,
    part_a: str,
    part_b: str,
    cam_pos: np.ndarray,
    anchor_a: np.ndarray,
    *,
    lam_min: float = 0.65,
    lam_max: float = 1.55,
    num_samples: int = 61,
) -> tuple[float, float, bool]:
    """Find non-penetrating on-ray scalar lambda closest to 1.0 using MuJoCo pair_signed_distance.

    Returns (lambda_star, signed_dist_at_star, reached_tangent_contact).
    """
    model, data = session.model, session.data
    body_id = body_name_id(model, part_a)
    if body_id is None:
        return 1.0, float("inf"), False
    mocap_id = int(model.body_mocapid[body_id])
    if mocap_id < 0:
        return 1.0, float("inf"), False

    def eval_dist(lam: float) -> float:
        data.mocap_pos[mocap_id] = _ray_point(cam_pos, anchor_a, lam)
        return float(session.pair_signed_distance(part_a, part_b))

    orig_pos = data.mocap_pos[mocap_id].copy()
    try:
        lams = np.linspace(lam_min, lam_max, num_samples)
        dists = [eval_dist(float(lam)) for lam in lams]
        d_orig = eval_dist(1.0)

        # Look for exact zero-crossing brackets (d > 0 to d <= 0) closest to lambda = 1.0.
        brackets: list[tuple[float, float]] = []
        for k in range(len(lams) - 1):
            d0, d1 = dists[k], dists[k + 1]
            if (d0 > 0.0 and d1 <= 0.0) or (d0 <= 0.0 and d1 > 0.0):
                brackets.append((float(lams[k]), float(lams[k + 1])))

        if brackets:
            lo, hi = min(brackets, key=lambda b: abs(0.5 * (b[0] + b[1]) - 1.0))
            pos_lam, neg_lam = (lo, hi) if eval_dist(lo) > 0.0 else (hi, lo)
            for _ in range(20):
                mid = 0.5 * (pos_lam + neg_lam)
                if eval_dist(mid) >= 0.0:
                    pos_lam = mid
                else:
                    neg_lam = mid
            return pos_lam, eval_dist(pos_lam), True

        # No zero-crossing on ray: stay strictly on-ray and never fabricate contact or penetration.
        best_idx = int(np.argmin(dists))
        best_lam = float(lams[best_idx])
        best_d = float(dists[best_idx])
        if best_d >= 0.0 and best_d < d_orig - 0.003:
            return best_lam, best_d, False
        return 1.0, d_orig, False
    finally:
        data.mocap_pos[mocap_id] = orig_pos


def _scale_entity_keyframes_on_ray(
    entity: EntitySpec, cam_pos: np.ndarray, lam: float, floor_z: float
) -> None:
    if abs(lam - 1.0) < 1e-6:
        return
    for kf in entity.keyframes:
        shifted = _ray_point(cam_pos, np.asarray(kf.position, dtype=float), lam)
        kf.position = (
            float(shifted[0]),
            float(shifted[1]),
            max(floor_z + 0.005, float(shifted[2])),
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


def resolve_ray_consistent_contacts(
    ir: FactorizedSceneIR,
    depth: CameraDepthBundle | None,
) -> RayContactResolution:
    """Disambiguate monocular depth strictly along pinhole rays via non-penetrating MuJoCo d >= 0."""
    if depth is None or len(ir.entities) < 2:
        return RayContactResolution(ir=ir)
    probe_ir = _build_kinematic_probe_ir(ir)
    if probe_ir is None:
        return RayContactResolution(ir=ir)

    revised = ir.model_copy(deep=True)
    candidates = _collect_candidate_pairs(revised)
    if not candidates:
        return RayContactResolution(ir=revised)

    entities_by_id = {entity.entity_id: entity for entity in revised.entities}
    session = MuJoCoBackend().compile(probe_ir)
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
            or not _has_newtonian_interaction_evidence(
                ea, eb, floor_z=revised.floor_z_m, fps=revised.fps, explicitly_coupled=explicit
            )
        ):
            continue

        anchor_a = np.asarray(
            sorted(ea.keyframes, key=lambda k: k.frame_idx)[0].position, dtype=float
        )
        lam_star, d_star, tangent = _solve_on_ray_signed_distance(
            session, pa, pb, cam_pos, anchor_a
        )
        if abs(lam_star - 1.0) > 1e-4:
            _scale_entity_keyframes_on_ray(ea, cam_pos, lam_star, revised.floor_z_m)
            bid = body_name_id(session.model, pa)
            if bid is not None and (mid := int(session.model.body_mocapid[bid])) >= 0:
                session.data.mocap_pos[mid] = _ray_point(cam_pos, anchor_a, lam_star)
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
