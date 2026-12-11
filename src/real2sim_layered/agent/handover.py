"""Observability-weighted release proposals and transactional clearance."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from itertools import pairwise
from statistics import median
from typing import cast

from pydantic import ValidationError

from real2sim_layered.schemas.ir import (
    HandoverState,
    HandoverWindow,
    ObservabilityKind,
    PhysicsDiagnostics,
)
from real2sim_layered.schemas.models import QuatWxyz, Vec3
from real2sim_layered.schemas.pipeline import (
    DistanceQuery,
    DistanceStatus,
    PhysicsSessionProtocol,
    TimeInterval,
)
from real2sim_layered.sim.trajectory import compute_despiked_angular_velocity as _angular_velocity


def compute_despiked_angular_velocity(quats_wxyz: list[QuatWxyz], timestamps: list[float]) -> Vec3:
    return _angular_velocity(quats_wxyz, timestamps)


def read_session_diagnostics(session: PhysicsSessionProtocol, num_steps: int) -> PhysicsDiagnostics:
    """Prefer interval diagnostics; isolate legacy readers behind a full snapshot."""
    snapshot = session.snapshot()
    time_s = session.time_s
    reader = cast(Callable[[TimeInterval | int], PhysicsDiagnostics], session.read_diagnostics)
    try:
        try:
            diagnostics = reader(TimeInterval(start_s=0.0, end_s=time_s))
        except (TypeError, ValidationError):
            session.restore(snapshot)
            diagnostics = reader(max(1, num_steps))
        if session.time_s != time_s:
            diagnostics.notes.append("Legacy diagnostic rollout isolated; live session restored")
        return diagnostics
    finally:
        session.restore(snapshot)


def compute_despiked_release_velocity(
    positions: list[Vec3],
    timestamps: list[float],
    *,
    carrier_omega_rps: Vec3 = (0.0, 0.0, 0.0),
    lever_arm_m: Vec3 = (0.0, 0.0, 0.0),
) -> Vec3:
    """Return componentwise median finite differences plus rigid lever-arm velocity."""
    if len(positions) != len(timestamps) or len(positions) < 2:
        raise ValueError("release velocity requires at least two matched positions and timestamps")
    values = [*timestamps, *carrier_omega_rps, *lever_arm_m]
    values.extend(value for position in positions for value in position)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("release samples and twist must be finite")
    intervals = [after - before for before, after in pairwise(timestamps)]
    if any(interval <= 0 for interval in intervals):
        raise ValueError("timestamps must be strictly increasing")
    velocity = [
        median(
            (after[axis] - before[axis]) / interval
            for before, after, interval in zip(
                positions[:-1], positions[1:], intervals, strict=True
            )
        )
        for axis in range(3)
    ]
    omega_x, omega_y, omega_z = carrier_omega_rps
    arm_x, arm_y, arm_z = lever_arm_m
    return (
        velocity[0] + omega_y * arm_z - omega_z * arm_y,
        velocity[1] + omega_z * arm_x - omega_x * arm_z,
        velocity[2] + omega_x * arm_y - omega_y * arm_x,
    )


def observability_visual_weight(obs: ObservabilityKind) -> float:
    """Return the fixed input-view evidence weight for an observation regime."""
    return {
        ObservabilityKind.FULLY_VISIBLE: 1.0,
        ObservabilityKind.CONTACT_OCCLUDED: 0.35,
        ObservabilityKind.ENCLOSED_UNOBSERVED: 0.0,
    }[obs]


def bridge_handover_window(
    window: HandoverWindow,
    *,
    camera_pos: Vec3,
    anchor_pos: Vec3 | Mapping[str, Vec3],
    pre_release_positions: list[Vec3],
    timestamps: list[float],
    score_fn: Callable[[Vec3], tuple[float, float, bool]],
    carrier_omega_rps: Vec3 = (0.0, 0.0, 0.0),
    lever_arm_m: Vec3 = (0.0, 0.0, 0.0),
) -> list[HandoverState]:
    """Sweep nine depths in [0.8, 1.2] along calibrated ray; return top two feasible states per entity."""
    if not all(math.isfinite(value) for value in camera_pos):
        raise ValueError("camera position must be finite")
    velocity = compute_despiked_release_velocity(
        pre_release_positions,
        timestamps,
        carrier_omega_rps=carrier_omega_rps,
        lever_arm_m=lever_arm_m,
    )
    weight = observability_visual_weight(window.observability)
    results: list[HandoverState] = []
    for entity_id in window.entity_ids:
        ent_anchor: Vec3 = anchor_pos[entity_id] if isinstance(anchor_pos, Mapping) else anchor_pos
        if not all(math.isfinite(value) for value in ent_anchor):
            raise ValueError(f"anchor position for {entity_id!r} must be finite")
        ranked: list[tuple[float, HandoverState]] = []
        for depth in (1.0, 0.95, 1.05, 0.9, 1.1, 0.85, 1.15, 0.8, 1.2):
            position: Vec3 = (
                camera_pos[0] + depth * (ent_anchor[0] - camera_pos[0]),
                camera_pos[1] + depth * (ent_anchor[1] - camera_pos[1]),
                camera_pos[2] + depth * (ent_anchor[2] - camera_pos[2]),
            )
            iou, stability, feasible = score_fn(position)
            if not feasible:
                continue
            state = HandoverState(
                entity_id=entity_id,
                position_m=position,
                linear_vel_mps=velocity,
                angular_vel_rps=carrier_omega_rps,
                ray_lambda=depth,
                observability_weight=weight,
                input_view_iou=iou,
                contact_stability=stability,
            )
            ranked.append((weight * iou + (1 - weight) * stability, state))
        ranked.sort(key=lambda item: item[0], reverse=True)
        results.extend(state for _, state in ranked[:2])
    return results


def _wait_for_clearance(
    session: PhysicsSessionProtocol, window: HandoverWindow, part_a: str, part_b: str
) -> tuple[bool, int]:
    for steps in range(window.max_clearance_steps + 1):
        result = session.probe_distance(
            DistanceQuery(part_a=part_a, part_b=part_b, time_s=session.time_s)
        )
        distance = result.distance_m
        if (
            result.status == DistanceStatus.UNSUPPORTED
            or distance is None
            or not math.isfinite(distance)
        ):
            return False, steps
        tolerance = result.tolerance_m if result.status == DistanceStatus.BOUNDED else 0.0
        if distance - tolerance >= window.clearance_margin_m:
            return True, steps
        if steps < window.max_clearance_steps:
            advanced = session.advance_to(session.time_s + 0.002)
            diagnostics = read_session_diagnostics(session, steps + 1)
            if (
                not advanced.stable
                or not diagnostics.stable
                or diagnostics.fatal_error
                or any(diagnostics.warning_flags.values())
            ):
                return False, steps + 1
    return False, window.max_clearance_steps


def run_clearance_and_inject(
    session: PhysicsSessionProtocol,
    window: HandoverWindow,
    proposal: HandoverState,
    *,
    part_a: str | None = None,
    part_b: str | None = None,
) -> tuple[bool, int]:
    """Inject and release transactionally; restore the complete snapshot on failure."""
    if (part_a is None) != (part_b is None):
        raise ValueError("clearance requires both part_a and part_b, or neither")
    if proposal.entity_id not in window.entity_ids:
        raise ValueError("proposal entity does not belong to the handover window")
    if not proposal.feasible:
        return False, 0
    snapshot = session.snapshot()
    accepted = False
    steps = 0
    try:
        if part_a is not None and part_b is not None:
            session.set_pair_collision(part_a, part_b, False)
        if window.constraint_to_release is not None:
            session.set_constraint_active(window.constraint_to_release, False)
        session.inject_state(proposal)
        if part_a is None or part_b is None:
            accepted = True
            return True, steps
        cleared, steps = _wait_for_clearance(session, window, part_a, part_b)
        if cleared:
            session.set_pair_collision(part_a, part_b, True)
            accepted = True
        return accepted, steps
    finally:
        if not accepted:
            session.restore(snapshot)
