"""Handover blank-window bridging (Phi_bridge): ray depth calibration, de-spiking, clearance."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from real2sim_layered.schemas import (
    DynamicCueSummary,
    HandoverPredictor,
    HandoverProposal,
    HandoverWindow,
    StiffnessTier,
    Vec3,
)

RayScoreFn = Callable[[Vec3], tuple[float, float, bool]]
SignedDistFn = Callable[[int], float]

_DEFAULT_RAY_LAMBDAS: tuple[float, ...] = (0.75, 0.85, 0.92, 1.0, 1.08, 1.15, 1.25)
_IOU_RANK_WEIGHT = 0.6
_CONTACT_RANK_WEIGHT = 0.4
_MIN_DT_S = 1e-9
_MAX_DESPIKE_INTERVALS = 5


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _rank_score(iou: float, contact_stability: float) -> float:
    return _IOU_RANK_WEIGHT * iou + _CONTACT_RANK_WEIGHT * contact_stability


def _robust_smooth_velocity(velocities: np.ndarray) -> np.ndarray:
    """Reject outlier spikes via MAD filtering and average inliers with recency weighting."""
    count = int(velocities.shape[0])
    if count == 1:
        return velocities[0]
    if count == 2:
        return 0.5 * (velocities[0] + velocities[1])

    median = np.median(velocities, axis=0)
    abs_dev = np.abs(velocities - median)
    mad = np.median(abs_dev, axis=0)
    # Use a small tolerance floor so constant-velocity ramps reject single-frame spikes cleanly.
    scale = np.maximum(2.5 * mad, 0.25)
    inlier_mask = np.all(abs_dev <= scale, axis=1)

    if not np.any(inlier_mask):
        return median

    inliers = velocities[inlier_mask]
    weights = np.arange(1, inliers.shape[0] + 1, dtype=np.float64)
    return np.average(inliers, axis=0, weights=weights)


def compute_despiked_release_velocity(
    positions: Sequence[Vec3],
    timestamps: Sequence[float],
    *,
    carrier_omega: Vec3 = (0.0, 0.0, 0.0),
    lever_arm_r: Vec3 = (0.0, 0.0, 0.0),
) -> Vec3:
    """Estimate pre-release linear velocity, skipping the final tearing frame and adding omega x r."""
    if len(positions) != len(timestamps):
        msg = "positions and timestamps must have equal length"
        raise ValueError(msg)

    omega = np.asarray(carrier_omega, dtype=np.float64)
    lever = np.asarray(lever_arm_r, dtype=np.float64)
    lever_vel = np.cross(omega, lever)

    if len(positions) < 2:
        return (float(lever_vel[0]), float(lever_vel[1]), float(lever_vel[2]))

    # Drop the final transition frame whenever >= 3 frames are available to eliminate mask-tearing spikes.
    usable_pos = np.asarray(positions[:-1] if len(positions) >= 3 else positions, dtype=np.float64)
    usable_ts = np.asarray(
        timestamps[:-1] if len(timestamps) >= 3 else timestamps, dtype=np.float64
    )

    deltas = np.diff(usable_pos, axis=0)
    dts = np.diff(usable_ts)
    valid_vels = [
        deltas[idx] / float(dts[idx])
        for idx in range(len(dts))
        if float(dts[idx]) > _MIN_DT_S and np.all(np.isfinite(deltas[idx]))
    ]

    if not valid_vels:
        v_lin = np.zeros(3, dtype=np.float64)
    else:
        window_vels = np.asarray(valid_vels[-_MAX_DESPIKE_INTERVALS:], dtype=np.float64)
        v_lin = _robust_smooth_velocity(window_vels)

    v_total = v_lin + lever_vel
    return (float(v_total[0]), float(v_total[1]), float(v_total[2]))


def calibrate_depth_along_camera_ray(
    camera_pos: Vec3,
    anchor_pos: Vec3,
    candidate_lambdas: Sequence[float],
    score_fn: RayScoreFn,
    *,
    top_k: int = 2,
    object_id: str = "target",
    linear_vel_mps: Vec3 = (0.0, 0.0, 0.0),
) -> list[HandoverProposal]:
    """Slide depth along p(lambda) = c_cam + lambda * r using input-view-only scoring."""
    if top_k <= 0:
        return []

    cam = np.asarray(camera_pos, dtype=np.float64)
    anchor = np.asarray(anchor_pos, dtype=np.float64)
    ray = anchor - cam

    scored: list[tuple[float, float, HandoverProposal]] = []
    for raw_lam in candidate_lambdas:
        lam = float(raw_lam)
        if not math.isfinite(lam) or lam <= 0.0:
            continue
        cand_pos = cam + lam * ray
        pos_tuple: Vec3 = (float(cand_pos[0]), float(cand_pos[1]), float(cand_pos[2]))
        raw_iou, raw_stab, feasible = score_fn(pos_tuple)
        if not feasible or not (math.isfinite(raw_iou) and math.isfinite(raw_stab)):
            continue
        iou = _clamp_unit(raw_iou)
        stab = _clamp_unit(raw_stab)
        proposal = HandoverProposal(
            object_id=object_id,
            position_m=pos_tuple,
            linear_vel_mps=linear_vel_mps,
            ray_lambda=lam,
            input_view_iou=iou,
            contact_stability=stab,
            feasible=True,
            source="ray_search",
        )
        scored.append((_rank_score(iou, stab), -abs(lam - 1.0), proposal))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:top_k]]


def _score_predictor_proposals(
    proposals: list[HandoverProposal],
    score_fn: RayScoreFn,
    primary_object_id: str,
    top_k: int = 2,
) -> list[HandoverProposal]:
    scored: list[tuple[float, HandoverProposal]] = []
    for prop in proposals:
        raw_iou, raw_stab, feasible = score_fn(prop.position_m)
        if not feasible or not (math.isfinite(raw_iou) and math.isfinite(raw_stab)):
            continue
        iou = _clamp_unit(raw_iou)
        stab = _clamp_unit(raw_stab)
        updated = prop.model_copy(
            update={
                "object_id": prop.object_id or primary_object_id,
                "input_view_iou": iou,
                "contact_stability": stab,
                "feasible": True,
            }
        )
        scored.append((_rank_score(iou, stab), updated))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def bridge_handover_window(  # noqa: PLR0913  # Public Phi_bridge handover API exposes explicit ray, velocity, and predictor arguments
    window: HandoverWindow,
    cues: DynamicCueSummary,
    *,
    camera_pos: Vec3,
    anchor_pos: Vec3,
    pre_release_positions: Sequence[Vec3],
    timestamps: Sequence[float],
    score_fn: RayScoreFn,
    predictor: HandoverPredictor | None = None,
    stiffness_tier: StiffnessTier = StiffnessTier.STIFF,
    carrier_omega: Vec3 = (0.0, 0.0, 0.0),
    lever_arm_r: Vec3 = (0.0, 0.0, 0.0),
) -> list[HandoverProposal]:
    """Project monocular handover state via optional Flow Expert warm-start or 1-D ray calibration."""
    prior_vel = compute_despiked_release_velocity(
        pre_release_positions,
        timestamps,
        carrier_omega=carrier_omega,
        lever_arm_r=lever_arm_r,
    )
    primary_object_id = window.object_ids[0]

    if predictor is not None:
        predicted = predictor.predict(window, cues, anchor_pos, prior_vel, stiffness_tier)
        feasible_predicted = _score_predictor_proposals(predicted, score_fn, primary_object_id)
        if feasible_predicted:
            return feasible_predicted

    return calibrate_depth_along_camera_ray(
        camera_pos,
        anchor_pos,
        _DEFAULT_RAY_LAMBDAS,
        score_fn,
        top_k=2,
        object_id=primary_object_id,
        linear_vel_mps=prior_vel,
    )


def step_clearance_gate(
    signed_dist_fn: SignedDistFn,
    *,
    clearance_margin_m: float,
    max_steps: int,
    view_ray_uncertainty_m: float = 0.004,
) -> tuple[bool, int]:
    """Timeout-bounded hysteretic clearance gate preventing coincident-face deadlocks."""
    if max_steps <= 0:
        return False, 0

    threshold = max(0.0, float(clearance_margin_m)) + max(0.0, float(view_ray_uncertainty_m))
    required_consecutive = 1 if max_steps == 1 else 2
    consecutive_clear = 0
    prev_dist: float | None = None

    for step_idx in range(max_steps):
        dist = float(signed_dist_fn(step_idx))
        not_closing = prev_dist is None or dist >= prev_dist - 1e-6
        if math.isfinite(dist) and dist >= threshold and not_closing:
            consecutive_clear += 1
            if consecutive_clear >= required_consecutive:
                return True, step_idx + 1
        else:
            consecutive_clear = 0
        prev_dist = dist if math.isfinite(dist) else None

    return False, max_steps
