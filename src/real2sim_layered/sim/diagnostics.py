"""Deterministic MuJoCo physical diagnostics (delivered trajectory + counterfactual checks)."""

from __future__ import annotations

import copy
import itertools
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from real2sim_layered.schemas import (
    CoarseSceneSpec,
    KeyframePose,
    PerturbationMetrics,
    PhysicsMetrics,
    UnifiedPhysicsDiagnostics,
    Vec3,
)
from real2sim_layered.sim._mujoco import (
    MjData,
    MjModel,
    ResolvedWeldSchedule,
    ScopedContactFilter,
    WeldSchedule,
    _body_linear_velocity,
    _contact_force_magnitude,
    _mj,
    _update_mj_kinematics,
    body_name_id,
    body_pair_min_distance,
    joint_qpos_adr,
    load_mjcf_model,
    mj_forward,
    mj_step,
    new_mj_data,
    read_warning_counts,
    resolve_weld_schedule,
)

_POSITION_BOUND_M = 20.0
_FLOATING_HEIGHT_M = 0.03
_FLOATING_SPEED_MPS = 0.05


def _euler_to_quat_wxyz(euler_xyz: tuple[float, float, float]) -> tuple[float, float, float, float]:
    rx, ry, rz = euler_xyz
    cx, sx = math.cos(0.5 * rx), math.sin(0.5 * rx)
    cy, sy = math.cos(0.5 * ry), math.sin(0.5 * ry)
    cz, sz = math.cos(0.5 * rz), math.sin(0.5 * rz)
    return (
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    )


def _bodies_within_bounds(data: Any, dynamic_body_ids: list[int]) -> int | None:
    """Return the first body ID outside scene bounds, or None if all are within bounds."""
    for body_id in dynamic_body_ids:
        if float(np.linalg.norm(data.xpos[body_id])) > _POSITION_BOUND_M:
            return body_id
    return None


def _step_contact_summary(model: Any, data: Any) -> tuple[float, set[int]]:
    """Return (max_penetration_m, body_ids_in_contact) for the current MuJoCo state."""
    max_pen = 0.0
    touching_bodies: set[int] = set()
    for c_idx in range(int(data.ncon)):
        contact = data.contact[c_idx]
        dist = float(contact.dist)
        if dist < 0.0:
            max_pen = max(max_pen, -dist)
        touching_bodies.add(int(model.geom_bodyid[contact.geom1]))
        touching_bodies.add(int(model.geom_bodyid[contact.geom2]))
    return max_pen, touching_bodies


def _body_half_heights(
    model: Any,
    dynamic_body_ids: list[int],
    scene: CoarseSceneSpec | None = None,
) -> dict[int, float]:
    """Estimate vertical half-extent per dynamic body from scene spec or attached geoms."""
    half_z: dict[int, float] = {bid: 0.05 for bid in dynamic_body_ids}
    scene_hz_by_name = (
        {obj.object_id: float(obj.size_m[2]) for obj in scene.objects} if scene else {}
    )
    for bid in dynamic_body_ids:
        bname = str(model.body(bid).name)
        if bname in scene_hz_by_name:
            half_z[bid] = max(0.01, scene_hz_by_name[bname])
            continue
    for geom_id in range(int(model.ngeom)):
        bid = int(model.geom_bodyid[geom_id])
        if bid not in half_z or str(model.body(bid).name) in scene_hz_by_name:
            continue
        size = model.geom_size[geom_id]
        hz = float(size[2]) if float(size[2]) > 0.0 else float(size[0])
        if hz <= 0.0:
            hz = float(model.geom_rbound[geom_id])
        half_z[bid] = max(0.01, hz)
    return half_z


def _count_floating_bodies(
    model: Any,
    data: Any,
    dynamic_body_ids: list[int],
    touching_bodies: set[int],
    body_hz: dict[int, float],
    floor_z: float = 0.0,
) -> int:
    """Count dynamic bodies that are unsupported, elevated above floor, and nearly stationary."""
    floating = 0
    for bid in dynamic_body_ids:
        if bid in touching_bodies:
            continue
        z_bottom = float(data.xpos[bid][2]) - body_hz[bid] - floor_z
        dof_adr = int(model.body_dofadr[bid])
        dof_num = int(model.body_dofnum[bid])
        speed = (
            float(np.linalg.norm(data.qvel[dof_adr : dof_adr + min(3, dof_num)]))
            if dof_num > 0
            else 0.0
        )
        if z_bottom > _FLOATING_HEIGHT_M and speed < _FLOATING_SPEED_MPS:
            floating += 1
    return floating


def _interp_kf_pos(
    keyframes: list[KeyframePose],
    frame_idx: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    ordered = sorted(keyframes, key=lambda k: k.frame_idx)
    if frame_idx <= ordered[0].frame_idx:
        return ordered[0].position, ordered[0].euler_xyz
    if frame_idx >= ordered[-1].frame_idx:
        return ordered[-1].position, ordered[-1].euler_xyz
    for left, right in itertools.pairwise(ordered):
        if left.frame_idx <= frame_idx <= right.frame_idx:
            alpha = (frame_idx - left.frame_idx) / float(max(1, right.frame_idx - left.frame_idx))
            pos = tuple(
                left.position[i] * (1.0 - alpha) + right.position[i] * alpha for i in range(3)
            )
            eul = tuple(
                left.euler_xyz[i] * (1.0 - alpha) + right.euler_xyz[i] * alpha for i in range(3)
            )
            return (pos[0], pos[1], pos[2]), (eul[0], eul[1], eul[2])
    return ordered[-1].position, ordered[-1].euler_xyz


def _evaluate_delivered_keyframes(
    model: Any,
    delivered_scene: CoarseSceneSpec,
    ref_scene: CoarseSceneSpec | None,
) -> tuple[float, float, float]:
    """Evaluate contact penetration, floating, and tracking error along delivered keyframes."""
    data = new_mj_data(model)
    dynamic_body_ids = [
        body_id for body_id in range(1, model.nbody) if model.body_dofnum[body_id] > 0
    ]
    body_hz = _body_half_heights(model, dynamic_body_ids, scene=delivered_scene)
    qpos_adrs = {
        obj.object_id: joint_qpos_adr(model, f"{obj.object_id}_jnt")
        for obj in delivered_scene.objects
        if obj.is_dynamic
    }
    body_id_by_obj = {
        obj.object_id: int(model.jnt_bodyid[int(model.joint(f"{obj.object_id}_jnt").id)])
        for obj in delivered_scene.objects
        if obj.is_dynamic and qpos_adrs.get(obj.object_id) is not None
    }

    frame_set = sorted({kf.frame_idx for obj in delivered_scene.objects for kf in obj.keyframes})
    if not frame_set:
        return 0.0, 0.0, 0.0

    max_pen = 0.0
    float_body_frames = 0
    total_body_frames = 0
    track_errs: list[float] = []
    ref_by_id = {obj.object_id: obj for obj in ref_scene.objects} if ref_scene else {}

    for idx, frame_idx in enumerate(frame_set):
        data.qvel[:] = 0.0
        for obj in delivered_scene.objects:
            adr = qpos_adrs.get(obj.object_id)
            if adr is None:
                continue
            pos, eul = _interp_kf_pos(obj.keyframes, frame_idx)
            data.qpos[adr : adr + 3] = pos
            data.qpos[adr + 3 : adr + 7] = _euler_to_quat_wxyz(eul)
            bid = body_id_by_obj.get(obj.object_id)
            if bid is not None and len(frame_set) >= 2:
                prev_f = frame_set[max(0, idx - 1)]
                next_f = frame_set[min(len(frame_set) - 1, idx + 1)]
                p_prev, _ = _interp_kf_pos(obj.keyframes, prev_f)
                p_next, _ = _interp_kf_pos(obj.keyframes, next_f)
                dt_s = max(1e-3, (next_f - prev_f) / max(1.0, delivered_scene.fps))
                dof_adr = int(model.body_dofadr[bid])
                data.qvel[dof_adr : dof_adr + 3] = (
                    np.array(p_next, dtype=np.float64) - np.array(p_prev, dtype=np.float64)
                ) / dt_s
            ref_obj = ref_by_id.get(obj.object_id)
            if ref_obj is not None:
                r_pos, _ = _interp_kf_pos(ref_obj.keyframes, frame_idx)
                track_errs.append(
                    float(
                        np.linalg.norm(
                            np.array(pos, dtype=np.float64) - np.array(r_pos, dtype=np.float64)
                        )
                    )
                )

        mj_forward(model, data)
        pen, touching = _step_contact_summary(model, data)
        max_pen = max(max_pen, pen)
        if dynamic_body_ids:
            float_body_frames += _count_floating_bodies(
                model,
                data,
                dynamic_body_ids,
                touching,
                body_hz,
                floor_z=delivered_scene.floor_z,
            )
            total_body_frames += len(dynamic_body_ids)

    float_ratio = float_body_frames / float(max(1, total_body_frames))
    mean_track_err = float(np.mean(track_errs)) if track_errs else 0.0
    return max_pen, float_ratio, mean_track_err


def _step_and_collect(
    model: Any,
    num_steps: int,
    perturb_vel: float = 0.0,
    floor_z: float = 0.0,
    scene: CoarseSceneSpec | None = None,
) -> tuple[bool, bool, float, float, float, list[str]]:
    """Run free MuJoCo rollout from initial state and collect per-body stability diagnostics."""
    data = new_mj_data(model)
    if perturb_vel != 0.0 and model.nv > 0:
        data.qvel[:] = perturb_vel

    dynamic_body_ids = [
        body_id for body_id in range(1, model.nbody) if model.body_dofnum[body_id] > 0
    ]
    body_hz = _body_half_heights(model, dynamic_body_ids, scene=scene)

    max_penetration = 0.0
    floating_body_steps = 0
    total_body_steps = 0
    finite_ok = True
    bounds_ok = True
    notes: list[str] = []
    vel_norms: list[float] = []

    for step in range(num_steps):
        mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            finite_ok = False
            notes.append(f"Non-finite state detected at step {step}")
            break

        escaped_body = _bodies_within_bounds(data, dynamic_body_ids)
        if escaped_body is not None:
            bounds_ok = False
            notes.append(f"Body {escaped_body} exited scene bounds at step {step}")
            break

        step_pen, touching = _step_contact_summary(model, data)
        max_penetration = max(max_penetration, step_pen)
        vel_norms.append(float(np.linalg.norm(data.qvel)) if model.nv > 0 else 0.0)

        if dynamic_body_ids:
            floating_body_steps += _count_floating_bodies(
                model, data, dynamic_body_ids, touching, body_hz, floor_z=floor_z
            )
            total_body_steps += len(dynamic_body_ids)

    floating_ratio = floating_body_steps / float(max(1, total_body_steps))
    tail = vel_norms[max(0, len(vel_norms) - max(1, len(vel_norms) // 5)) :]
    mean_tail_speed = float(np.mean(tail)) if tail else 0.0
    support_stability = float(math.exp(-mean_tail_speed)) if (finite_ok and bounds_ok) else 0.0
    return finite_ok, bounds_ok, max_penetration, floating_ratio, support_stability, notes


def evaluate_mujoco_scene(
    mjcf_xml: str,
    num_steps: int = 200,
    counterfactual_perturb_vel: float = 0.05,
    scene: CoarseSceneSpec | None = None,
    delivered_scene: CoarseSceneSpec | None = None,
) -> PhysicsMetrics:
    """Verify delivered multi-frame trajectory plus free-rollout counterfactual survival."""
    model = load_mjcf_model(mjcf_xml)
    active_scene = delivered_scene or scene
    floor_z = active_scene.floor_z if active_scene is not None else 0.0
    finite_ok, bounds_ok, roll_pen, roll_float, stability, notes = _step_and_collect(
        model, num_steps=num_steps, perturb_vel=0.0, floor_z=floor_z, scene=active_scene
    )

    if delivered_scene is not None:
        traj_pen, traj_float, track_err = _evaluate_delivered_keyframes(
            model, delivered_scene=delivered_scene, ref_scene=scene
        )
        max_pen = max(traj_pen, roll_pen)
        float_ratio = traj_float
    else:
        max_pen = roll_pen
        float_ratio = roll_float
        track_err = 0.0

    cf_finite, cf_bounds, cf_pen, cf_float, _, _ = _step_and_collect(
        model,
        num_steps=num_steps,
        perturb_vel=counterfactual_perturb_vel,
        floor_z=floor_z,
        scene=active_scene,
    )
    counterfactual_ok = cf_finite and cf_bounds and cf_pen < 0.03 and cf_float < 0.5
    if max_pen > 0.02:
        notes.append(f"Excessive contact penetration: {max_pen:.4f} m")
    if float_ratio > 0.25:
        notes.append(f"High per-body floating ratio: {float_ratio:.2%}")
    if not counterfactual_ok:
        notes.append("Scene failed small-velocity counterfactual perturbation check")

    return PhysicsMetrics(
        simulator="mujoco",
        num_steps=num_steps,
        stable=finite_ok and bounds_ok,
        object_permanence_ok=finite_ok and bounds_ok,
        max_penetration_m=max_pen,
        floating_frame_ratio=float_ratio,
        support_stability_score=stability,
        trajectory_tracking_err_m=track_err,
        counterfactual_survival=counterfactual_ok,
        notes=notes,
    )


_RESET_WARNINGS = {"mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC"}
_UNSTABLE_WARNINGS = _RESET_WARNINGS | {"mjWARN_CONTACTFULL"}
BodyRef = str | int
BodyPair = tuple[BodyRef, BodyRef]


@dataclass(frozen=True)
class PerturbationSpec:
    """Apply a world-frame impulse at elapsed time_s and observe each target for duration_s."""

    time_s: float = 0.1
    duration_s: float = 0.2
    impulse_ns: Vec3 = (0.05, 0.0, 0.0)
    body_ids: tuple[BodyRef, ...] | None = None
    min_velocity_response_mps: float = 0.001

    def __post_init__(self) -> None:
        times = (self.time_s, self.duration_s, self.min_velocity_response_mps)
        if (
            not all(math.isfinite(value) for value in times)
            or self.time_s < 0
            or self.duration_s <= 0
            or self.min_velocity_response_mps <= 0
        ):
            raise ValueError("Perturbation requires finite nonnegative time and positive limits")
        magnitude = math.hypot(*self.impulse_ns)
        if len(self.impulse_ns) != 3 or not math.isfinite(magnitude) or magnitude == 0:
            raise ValueError("Perturbation requires a finite nonzero 3D impulse")


def _resolve_body(model: MjModel, name: BodyRef) -> int:
    body_id = body_name_id(model, name) if isinstance(name, str) else name
    if body_id is None or not 0 <= body_id < model.nbody:
        raise ValueError(f"Unknown MuJoCo body {name!r}")
    return body_id


def _handover_bodies(
    model: MjModel, releases: dict[int, tuple[int, ...]], num_steps: int
) -> dict[int, set[int]]:
    bodies: dict[int, set[int]] = {}
    for release, ids in releases.items():
        affected = set()
        for eq_id in ids:
            endpoints = (model.eq_obj1id[eq_id], model.eq_obj2id[eq_id])
            if model.eq_objtype[eq_id] == _mj.mjtObj.mjOBJ_SITE:
                endpoints = tuple(model.site_bodyid[site] for site in endpoints)
            affected.update(int(body) for body in endpoints if body > 0)
        for step in range(max(0, release - 1), min(num_steps, release + 2)):
            bodies.setdefault(step, set()).update(affected)
    return bodies


def _rollout_issue(data: MjData, ids: list[int], warnings: Mapping[str, int]) -> str | None:
    if _UNSTABLE_WARNINGS.intersection(warnings):
        return "MuJoCo reported an unstable step"
    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
        return "Non-finite state"
    escaped = _bodies_within_bounds(data, ids)
    return None if escaped is None else f"Body {escaped} exited scene bounds"


def _contact_metrics(
    model: MjModel, data: MjData, handover_bodies: set[int]
) -> tuple[float, float]:
    penetration = impulse = 0.0
    for index in range(data.ncon):
        contact = data.contact[index]
        penetration = max(penetration, -float(contact.dist))
        if handover_bodies and any(
            geom >= 0 and int(model.geom_bodyid[geom]) in handover_bodies for geom in contact.geom
        ):
            impulse += _contact_force_magnitude(model, data, index) * model.opt.timestep
    return penetration, impulse


def _scene_scale(model: MjModel) -> float:
    diameters = [
        2 * (float(model.geom_rbound[gid]) + float(np.linalg.norm(model.geom_pos[gid])))
        for gid in range(model.ngeom)
        if model.geom_bodyid[gid] > 0 and model.geom_rbound[gid] > 0
    ]
    for start, count in zip(model.flex_vertadr, model.flex_vertnum, strict=True):
        vertices = model.flex_vert0[start : start + count]
        diameters.append(float(np.linalg.norm(np.ptp(vertices, axis=0))))
    return max(1e-6, float(np.median(diameters))) if diameters else 1.0


def _advance_perturbation(
    model: MjModel,
    data: MjData,
    step: int,
    events: ResolvedWeldSchedule,
    dynamic: list[int],
) -> tuple[bool, Counter[str]]:
    for eq_id, active in events.get(step, {}).items():
        data.eq_active[eq_id] = active
    mj_step(model, data)
    warnings = Counter(read_warning_counts(data))
    _update_mj_kinematics(model, data)
    return _rollout_issue(data, dynamic, warnings) is None, warnings


def _perturb_body(
    model: MjModel,
    data: MjData,
    body_id: int,
    start: int,
    spec: PerturbationSpec,
    events: ResolvedWeldSchedule,
    muted: tuple[tuple[int, int], ...],
    dynamic: list[int],
) -> tuple[bool, int, int]:
    impulse = np.asarray(spec.impulse_ns)
    dt = float(model.opt.timestep)
    baseline, branch = copy.copy(data), copy.copy(data)
    baseline.warning.number[:] = 0
    branch.warning.number[:] = 0
    with ScopedContactFilter.mute(baseline, muted), ScopedContactFilter.mute(branch, muted):
        baseline_ok, baseline_warnings = _advance_perturbation(
            model, baseline, start, events, dynamic
        )
        baseline_velocity = _body_linear_velocity(model, baseline, body_id)
        branch.xfrc_applied[body_id, :3] += impulse / dt
        ok, warnings = _advance_perturbation(model, branch, start, events, dynamic)
        branch.xfrc_applied[body_id, :3] = data.xfrc_applied[body_id, :3]
        velocity_change = _body_linear_velocity(model, branch, body_id) - baseline_velocity
        responds = float(velocity_change @ impulse / np.linalg.norm(impulse))
        ok = ok and baseline_ok and responds >= spec.min_velocity_response_mps
        for step in range(start + 1, start + math.ceil(spec.duration_s / dt)):
            if not ok:
                break
            ok, step_warnings = _advance_perturbation(model, branch, step, events, dynamic)
            warnings |= step_warnings
    resets = sum(
        bool(_RESET_WARNINGS.intersection(counters)) for counters in (warnings, baseline_warnings)
    )
    return ok, sum((warnings + baseline_warnings).values()), resets


def _evaluate_perturbation(
    model: MjModel,
    checkpoint: tuple[int, MjData] | None,
    spec: PerturbationSpec,
    events: ResolvedWeldSchedule,
    muted: tuple[tuple[int, int], ...],
    dynamic: list[int],
) -> PerturbationMetrics:
    targets = (
        dynamic
        if spec.body_ids is None
        else list(dict.fromkeys(_resolve_body(model, body) for body in spec.body_ids))
    )
    eligible = [body for body in targets if body in dynamic]
    if checkpoint is None or not eligible:
        return PerturbationMetrics(abstained_count=max(1, len(targets)))
    result = PerturbationMetrics(
        eligible_bodies=len(eligible), abstained_count=len(targets) - len(eligible)
    )
    step, data = checkpoint
    for body in eligible:
        survived, warnings, resets = _perturb_body(
            model, data, body, step, spec, events, muted, dynamic
        )
        result.warning_count += warnings
        result.solver_reset_count += resets
        result.survived_bodies += int(survived)
        if not survived:
            result.failed_bodies.append(model.body(body).name or str(body))
    result.survival_rate = result.survived_bodies / result.eligible_bodies
    return result


def _geometric_penetration(model: MjModel, data: MjData, pairs: list[tuple[int, int]]) -> float:
    distances = (body_pair_min_distance(model, data, a, b) for a, b in pairs)
    return max(0.0, -min(distances, default=0.0))


def _final_contact_penetration(
    model: MjModel, data: MjData, muted: tuple[tuple[int, int], ...]
) -> tuple[float, dict[str, int]]:
    final = copy.copy(data)
    with ScopedContactFilter.mute(final, muted):
        mj_forward(model, final)
    return _contact_metrics(model, final, set())[0], read_warning_counts(final)


def evaluate_unified_rollout(
    model: MjModel,
    data: MjData,
    *,
    num_steps: int,
    release_schedule: WeldSchedule | None = None,
    muted_pairs: Iterable[BodyPair] | None = None,
    required_pairs: Iterable[BodyPair] | None = None,
    perturbation_spec: PerturbationSpec | None = None,
    elastic_fallback_used: bool = False,
) -> UnifiedPhysicsDiagnostics:
    """Advance MjData and score penetration, weld releases and optional impulse branches.

    Schedule keys are zero-based step indices. A bare weld name schedules release.
    The handover window covers the release step and its immediate neighbors. Penetration is scaled by median body diameter.
    Perturbations start at the first step boundary at or after the requested elapsed time.
    """
    if num_steps < 1:
        raise ValueError("A rollout requires at least one step")
    events = resolve_weld_schedule(model, release_schedule or {}, num_steps)
    releases = {
        step: tuple(eq_id for eq_id, active in switches.items() if not active)
        for step, switches in events.items()
    }
    handover = _handover_bodies(model, releases, num_steps)
    muted = tuple((_resolve_body(model, a), _resolve_body(model, b)) for a, b in muted_pairs or ())
    required = [(_resolve_body(model, a), _resolve_body(model, b)) for a, b in required_pairs or ()]
    dynamic = [body for body in range(1, model.nbody) if model.body_dofnum[body] > 0]
    summary = UnifiedPhysicsDiagnostics(
        num_steps=num_steps, stable=True, elastic_fallback_used=elastic_fallback_used
    )
    warnings = Counter(read_warning_counts(data))
    checkpoint = None
    dt = float(model.opt.timestep)
    with ScopedContactFilter.mute(data, muted):
        _update_mj_kinematics(model, data)
        summary.raw_max_penetration_m = _geometric_penetration(model, data, required)
        for step in range(num_steps):
            if (
                perturbation_spec is not None
                and checkpoint is None
                and step * dt + 1e-12 >= perturbation_spec.time_s
            ):
                checkpoint = step, copy.copy(data)
            affected = handover.get(step, set())
            before = {body: _body_linear_velocity(model, data, body) for body in affected}
            for eq_id, active in events.get(step, {}).items():
                data.eq_active[eq_id] = active
            mj_step(model, data)
            step_warnings = read_warning_counts(data)
            warnings |= Counter(step_warnings)
            penetration, impulse = _contact_metrics(model, data, affected)
            summary.handover_impulse_ns += impulse
            summary.raw_max_penetration_m = max(summary.raw_max_penetration_m, penetration)
            _update_mj_kinematics(model, data)
            issue = _rollout_issue(data, dynamic, warnings)
            if issue is not None:
                summary.stable = False
                summary.notes.append(f"{issue} at step {step}")
                break
            for body, velocity in before.items():
                jump = np.linalg.norm(_body_linear_velocity(model, data, body) - velocity)
                summary.handover_max_vel_jump_mps = max(
                    summary.handover_max_vel_jump_mps, float(jump)
                )
            summary.raw_max_penetration_m = max(
                summary.raw_max_penetration_m, _geometric_penetration(model, data, required)
            )
    if summary.stable:
        final_penetration, final_warnings = _final_contact_penetration(model, data, muted)
        warnings |= Counter(final_warnings)
        summary.raw_max_penetration_m = max(summary.raw_max_penetration_m, final_penetration)
        if _UNSTABLE_WARNINGS.intersection(final_warnings):
            summary.stable = False
            summary.notes.append("MuJoCo reported an unstable final state")
    summary.warning_flags = dict(warnings)
    summary.scale_normalized_max_pen = summary.raw_max_penetration_m / _scene_scale(model)
    if perturbation_spec is not None:
        summary.perturbation = _evaluate_perturbation(
            model, checkpoint, perturbation_spec, events, muted, dynamic
        )
    return summary
