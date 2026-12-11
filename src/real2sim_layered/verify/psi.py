"""Solver-independent geometric and dynamical admissibility diagnostics (Psi)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import (
    EntitySpec,
    FactorizedSceneIR,
    HandoverWindow,
    MechanicsConstraintKind,
    PsiDiagnostics,
)
from real2sim_layered.schemas.models import SUPPORT_PHYSICS, QuatWxyz
from real2sim_layered.sim.trajectory import compute_despiked_angular_velocity
from real2sim_layered.verify.sdf import (
    entity_characteristic_length,
    entity_inertia_per_mass,
    entity_signed_distance,
    parse_pose,
    sample_entity_surface_points,
)

_GRAVITY_MPS2 = 9.81
_GRAVITY_VEC = np.array([0.0, 0.0, -_GRAVITY_MPS2], dtype=np.float64)
_FLOAT_ACCEL_TOL_MPS2 = 3.0
_HANDOVER_REF_STEPS = 5

_ParsedSample = tuple[int, np.ndarray, Rotation]


def _parse_entity_trajectory(
    raw_samples: Sequence[tuple[int, np.ndarray, np.ndarray]],
) -> list[_ParsedSample]:
    by_frame: dict[int, tuple[np.ndarray, Rotation]] = {}
    for frame_idx, raw_pos, raw_orient in raw_samples:
        pos, rot = parse_pose((raw_pos, raw_orient))
        by_frame[int(frame_idx)] = (pos, rot)
    return [(frame, by_frame[frame][0], by_frame[frame][1]) for frame in sorted(by_frame)]


def _joint_exempt_pairs(ir: FactorizedSceneIR) -> set[frozenset[str]]:
    part_to_entity = {part.part_id: ent.entity_id for ent in ir.entities for part in ent.parts}
    exempt: set[frozenset[str]] = set()
    for constraint in ir.constraints:
        if constraint.kind in (
            MechanicsConstraintKind.REVOLUTE_JOINT,
            MechanicsConstraintKind.PRISMATIC_JOINT,
        ):
            ent_a = part_to_entity.get(constraint.part_a)
            ent_b = part_to_entity.get(constraint.part_b)
            if ent_a is not None and ent_b is not None and ent_a != ent_b:
                exempt.add(frozenset((ent_a, ent_b)))
    return exempt


def _compute_entity_e_pen(
    entity: EntitySpec,
    entity_samples: Sequence[_ParsedSample],
    all_entities: Mapping[str, EntitySpec],
    pose_maps: Mapping[str, Mapping[int, tuple[np.ndarray, Rotation]]],
    exempt_pairs: set[frozenset[str]],
    n_surface_points: int,
) -> float:
    depth_chunks: list[np.ndarray] = []
    other_ids = [
        other_id
        for other_id in all_entities
        if other_id != entity.entity_id
        and frozenset((entity.entity_id, other_id)) not in exempt_pairs
    ]
    for frame_idx, pos, rot in entity_samples:
        present_others = [oid for oid in other_ids if frame_idx in pose_maps[oid]]
        if not present_others:
            continue
        pts_world = sample_entity_surface_points(entity, (pos, rot), n_points=n_surface_points)
        if len(pts_world) == 0:
            continue
        min_sdf = np.full(len(pts_world), np.inf, dtype=np.float64)
        for other_id in present_others:
            sdf_other = entity_signed_distance(
                all_entities[other_id], pose_maps[other_id][frame_idx], pts_world
            )
            min_sdf = np.minimum(min_sdf, sdf_other)
        depth_chunks.append(np.maximum(0.0, -min_sdf))
    if not depth_chunks:
        return 0.0
    all_depths = np.concatenate(depth_chunks)
    l_i = entity_characteristic_length(entity)
    return float(np.quantile(all_depths, 0.99)) / l_i


def _jump_score(
    ref_state: tuple[np.ndarray, np.ndarray, float],
    post_state: tuple[np.ndarray, np.ndarray, float],
    l_i: float,
    bar_i: np.ndarray,
    *,
    dt_gap_s: float = 0.0,
) -> float:
    v_ref, w_ref_body, z_ref = ref_state
    v_post, w_post_body, z_post = post_state
    char_speed = math.sqrt(_GRAVITY_MPS2 * l_i)
    vel_denom = max(float(np.linalg.norm(v_ref)), char_speed)
    # Allow either supported constant-velocity motion or gravity-ballistic free-fall without penalty.
    v_ballistic = v_ref + np.array(
        [0.0, 0.0, -_GRAVITY_MPS2 * max(0.0, dt_gap_s)], dtype=np.float64
    )
    vel_diff = min(
        float(np.linalg.norm(v_post - v_ref)), float(np.linalg.norm(v_post - v_ballistic))
    )
    vel_term = vel_diff / vel_denom
    ke_ref = float(np.dot(v_ref, v_ref) + w_ref_body @ bar_i @ w_ref_body)
    ke_post = float(np.dot(v_post, v_post) + w_post_body @ bar_i @ w_post_body)
    energy_term = abs((z_post - z_ref) / l_i + (ke_post - ke_ref) / (2.0 * _GRAVITY_MPS2 * l_i))
    return max(vel_term, energy_term)


def _window_jump_score(
    samples: Sequence[_ParsedSample],
    window: HandoverWindow,
    fps: float,
    l_i: float,
    bar_i: np.ndarray,
) -> float | None:
    pre = [s for s in samples if s[0] <= window.start_frame]
    post = [s for s in samples if s[0] >= window.end_frame]
    if len(pre) < 2 or len(post) < 2:
        return None
    tail = pre[-(_HANDOVER_REF_STEPS + 1) :]
    pre_vels = [
        (tail[k + 1][1] - tail[k][1]) * fps / (tail[k + 1][0] - tail[k][0])
        for k in range(len(tail) - 1)
    ]
    v_ref = np.median(np.asarray(pre_vels, dtype=np.float64), axis=0)
    quats_wxyz: list[QuatWxyz] = []
    for _, _, rot in tail:
        q = rot.as_quat(scalar_first=True)
        quats_wxyz.append((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
    times = [frame / fps for frame, _, _ in tail]
    w_ref_world = np.asarray(compute_despiked_angular_velocity(quats_wxyz, times), dtype=np.float64)
    w_ref_body = tail[-1][2].inv().apply(w_ref_world)
    z_ref = float(tail[-1][1][2])

    dt_post = (post[1][0] - post[0][0]) / fps
    v_post = (post[1][1] - post[0][1]) / dt_post
    w_post_world = (post[1][2] * post[0][2].inv()).as_rotvec() / dt_post
    w_post_body = post[0][2].inv().apply(w_post_world)
    z_post = float(post[0][1][2])
    dt_gap = max(0.0, (post[0][0] - tail[-1][0]) / fps)
    return _jump_score(
        (v_ref, w_ref_body, z_ref),
        (v_post, w_post_body, z_post),
        l_i,
        bar_i,
        dt_gap_s=dt_gap,
    )


def _step_jump_score(
    samples: Sequence[_ParsedSample],
    fps: float,
    l_i: float,
    bar_i: np.ndarray,
) -> float:
    if len(samples) < 3:
        return 0.0
    worst = 0.0
    for idx in range(1, len(samples) - 1):
        f_prev, p_prev, r_prev = samples[idx - 1]
        f_cur, p_cur, r_cur = samples[idx]
        f_next, p_next, r_next = samples[idx + 1]
        dt_prev = (f_cur - f_prev) / fps
        dt_next = (f_next - f_cur) / fps
        v_prev = (p_cur - p_prev) / dt_prev
        v_next = (p_next - p_cur) / dt_next
        w_prev = r_cur.inv().apply((r_cur * r_prev.inv()).as_rotvec() / dt_prev)
        w_next = r_cur.inv().apply((r_next * r_cur.inv()).as_rotvec() / dt_next)
        z_prev = 0.5 * float(p_prev[2] + p_cur[2])
        z_next = 0.5 * float(p_cur[2] + p_next[2])
        dt_gap = 0.5 * (dt_prev + dt_next)
        score = _jump_score(
            (v_prev, w_prev, z_prev),
            (v_next, w_next, z_next),
            l_i,
            bar_i,
            dt_gap_s=dt_gap,
        )
        worst = max(worst, score)
    return worst


def _compute_entity_e_jump(
    entity: EntitySpec,
    samples: Sequence[_ParsedSample],
    windows: Sequence[HandoverWindow],
    fps: float,
) -> float:
    if len(samples) < 2:
        return 0.0
    l_i = entity_characteristic_length(entity)
    bar_i = entity_inertia_per_mass(entity)
    entity_windows = [w for w in windows if entity.entity_id in w.entity_ids]
    if entity_windows:
        scores = [
            score
            for win in entity_windows
            if (score := _window_jump_score(samples, win, fps, l_i, bar_i)) is not None
        ]
        if scores:
            return max(scores)
    return _step_jump_score(samples, fps, l_i, bar_i)


def _has_hand_contact(hand_masks: Any, entity_id: str, frame_idx: int) -> bool:
    source: Any = hand_masks
    if isinstance(hand_masks, Mapping) and entity_id in hand_masks:
        source = hand_masks[entity_id]
    entry: Any = None
    if isinstance(source, Mapping):
        entry = source.get(frame_idx)
    elif (
        isinstance(source, Sequence)
        and not isinstance(source, (str, bytes))
        and 0 <= frame_idx < len(source)
    ):
        entry = source[frame_idx]
    if entry is None:
        return False
    if isinstance(entry, np.ndarray):
        return bool(np.any(entry > 0))
    return bool(entry)


def _compute_accelerations(samples: Sequence[_ParsedSample], fps: float) -> np.ndarray:
    count = len(samples)
    accels = np.zeros((count, 3), dtype=np.float64)
    if count < 3:
        return accels
    for idx in range(1, count - 1):
        dt_prev = (samples[idx][0] - samples[idx - 1][0]) / fps
        dt_next = (samples[idx + 1][0] - samples[idx][0]) / fps
        v_prev = (samples[idx][1] - samples[idx - 1][1]) / dt_prev
        v_next = (samples[idx + 1][1] - samples[idx][1]) / dt_next
        accels[idx] = (v_next - v_prev) / (0.5 * (dt_prev + dt_next))
    accels[0] = accels[1]
    accels[-1] = accels[-2]
    return accels


def _compute_entity_e_float(
    entity: EntitySpec,
    samples: Sequence[_ParsedSample],
    all_entities: Mapping[str, EntitySpec],
    pose_maps: Mapping[str, Mapping[int, tuple[np.ndarray, Rotation]]],
    floor_z_m: float,
    fps: float,
    hand_masks: Any,
    n_surface_points: int,
) -> float:
    if not samples:
        return 0.0
    accels = _compute_accelerations(samples, fps)
    other_ids = [oid for oid in all_entities if oid != entity.entity_id]
    floating_frames = 0
    for idx, (frame_idx, pos, rot) in enumerate(samples):
        if _has_hand_contact(hand_masks, entity.entity_id, frame_idx):
            continue
        accel_err = float(np.linalg.norm(accels[idx] - _GRAVITY_VEC))
        if accel_err <= _FLOAT_ACCEL_TOL_MPS2:
            continue
        pts_world = sample_entity_surface_points(entity, (pos, rot), n_points=n_surface_points)
        if len(pts_world) == 0:
            continue
        min_gap = float(np.min(pts_world[:, 2])) - floor_z_m
        for other_id in other_ids:
            other_pose = pose_maps[other_id].get(frame_idx)
            if other_pose is None:
                continue
            other_gap = float(
                np.min(entity_signed_distance(all_entities[other_id], other_pose, pts_world))
            )
            min_gap = min(min_gap, other_gap)
        if min_gap > SUPPORT_PHYSICS.floating_clearance_m:
            floating_frames += 1
    return floating_frames / len(samples)


def compute_psi_diagnostics(
    ir: FactorizedSceneIR,
    trajectories: Mapping[str, Sequence[tuple[int, np.ndarray, np.ndarray]]],
    *,
    fps: float | None = None,
    hand_masks: Any = None,
    n_surface_points: int = 128,
) -> PsiDiagnostics:
    """Compute solver-independent geometric and dynamical admissibility Psi."""
    effective_fps = float(ir.fps) if fps is None else float(fps)
    if not math.isfinite(effective_fps) or effective_fps <= 0.0:
        raise ValueError("fps must be finite and positive")

    sorted_entities = sorted(ir.entities, key=lambda ent: ent.entity_id)
    entity_map = {ent.entity_id: ent for ent in sorted_entities}
    parsed_trajs = {
        ent.entity_id: _parse_entity_trajectory(trajectories.get(ent.entity_id, ()))
        for ent in sorted_entities
    }
    pose_maps = {
        eid: {frame: (pos, rot) for frame, pos, rot in samples}
        for eid, samples in parsed_trajs.items()
    }
    exempt_pairs = _joint_exempt_pairs(ir)

    per_entity_e_pen: dict[str, float] = {}
    per_entity_e_jump: dict[str, float] = {}
    per_entity_e_float: dict[str, float] = {}

    for ent in sorted_entities:
        eid = ent.entity_id
        samples = parsed_trajs[eid]
        per_entity_e_pen[eid] = _compute_entity_e_pen(
            ent, samples, entity_map, pose_maps, exempt_pairs, n_surface_points
        )
        per_entity_e_jump[eid] = _compute_entity_e_jump(
            ent, samples, ir.handover_windows, effective_fps
        )
        if hand_masks is not None:
            per_entity_e_float[eid] = _compute_entity_e_float(
                ent,
                samples,
                entity_map,
                pose_maps,
                ir.floor_z_m,
                effective_fps,
                hand_masks,
                n_surface_points,
            )

    e_pen = max(per_entity_e_pen.values(), default=0.0)
    e_jump = max(per_entity_e_jump.values(), default=0.0)
    e_float: float | None = (
        max(per_entity_e_float.values(), default=0.0) if hand_masks is not None else None
    )
    psi_total = e_pen + e_jump + (e_float or 0.0)
    return PsiDiagnostics(
        e_pen=e_pen,
        e_jump=e_jump,
        e_float=e_float,
        psi_total=psi_total,
        per_entity_e_pen=per_entity_e_pen,
        per_entity_e_jump=per_entity_e_jump,
    )
