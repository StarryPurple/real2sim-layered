"""Deterministic MuJoCo physical rollout diagnostics."""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from real2sim_layered.schemas import PerturbationMetrics, PhysicsDiagnostics, Vec3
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
    mj_forward,
    mj_step,
    read_warning_counts,
    resolve_weld_schedule,
)

_POSITION_BOUND_M = 20.0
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


def _bodies_within_bounds(data: Any, dynamic_body_ids: list[int]) -> int | None:
    for body_id in dynamic_body_ids:
        if float(np.linalg.norm(data.xpos[body_id])) > _POSITION_BOUND_M:
            return body_id
    return None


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
        affected: set[int] = set()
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
    if not all(np.all(np.isfinite(values)) for values in (data.qpos, data.qvel, data.qacc)):
        return "Non-finite state"
    escaped = _bodies_within_bounds(data, ids)
    return None if escaped is None else f"Body {escaped} exited scene bounds"


def _contact_metrics(
    model: MjModel, data: MjData, handover_bodies: set[int]
) -> tuple[float, float, set[int]]:
    penetration = impulse = 0.0
    touching: set[int] = set()
    for index in range(data.ncon):
        contact = data.contact[index]
        penetration = max(penetration, -float(contact.dist))
        for geom in contact.geom:
            if geom >= 0:
                touching.add(int(model.geom_bodyid[geom]))
        if handover_bodies and any(
            geom >= 0 and int(model.geom_bodyid[geom]) in handover_bodies for geom in contact.geom
        ):
            impulse += _contact_force_magnitude(model, data, index) * model.opt.timestep
    return penetration, impulse, touching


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


def _contact_owner(model: MjModel, contact: Any, side: int) -> str:
    flex = int(contact.flex[side])
    geom = int(contact.geom[side])
    if flex >= 0:
        return str(_mj.mj_id2name(model, _mj.mjtObj.mjOBJ_FLEX, flex))
    if geom >= 0:
        body = int(model.geom_bodyid[geom])
        return str(model.body(body).name) if body else "__floor"
    return "__unknown"


def capture_mujoco_diagnostics(
    model: MjModel, data: MjData, owners: Mapping[str, tuple[str, float]] | None = None
) -> PhysicsDiagnostics:
    """Read one evaluated contact state, separating rigid and deformable penetration."""
    scale = _scene_scale(model)
    identities = owners or {}
    dynamic = [body for body in range(1, model.nbody) if model.body_dofnum[body] > 0]
    warnings = read_warning_counts(data)
    summary = PhysicsDiagnostics(
        backend_id="mujoco",
        num_steps=1,
        stable=_rollout_issue(data, dynamic, warnings) is None,
        warning_flags=warnings,
        interval_start_s=float(data.time),
        interval_end_s=float(data.time),
        per_entity_max_pen={entity: 0.0 for entity, _ in identities.values()},
    )
    for contact in data.contact[: data.ncon]:
        penetration = max(0.0, -float(contact.dist))
        is_flex = bool(np.any(contact.geom < 0) or np.any(contact.flex >= 0))
        field = "flex_scale_normalized_max_pen" if is_flex else "scale_normalized_max_pen"
        setattr(summary, field, max(getattr(summary, field), penetration / scale))
        names = [_contact_owner(model, contact, side) for side in (0, 1)]
        if penetration > summary.raw_max_penetration_m:
            summary.raw_max_penetration_m = penetration
            summary.worst_contact_pair = "|".join(names)
        for name in names:
            if name == "__floor":
                continue
            entity, entity_scale = identities.get(name, (name, scale))
            summary.per_entity_max_pen[entity] = max(
                summary.per_entity_max_pen.get(entity, 0.0), penetration / max(entity_scale, 1e-6)
            )
    touching = _contact_metrics(model, data, set())[2]
    summary.floating_ratio = float(_is_floating_step(model, data, dynamic, touching))
    return summary


def summarize_diagnostics(
    samples: Iterable[PhysicsDiagnostics], start_s: float, end_s: float
) -> PhysicsDiagnostics:
    """Aggregate recorded samples without evaluating or advancing the simulator."""
    records = list(samples)
    if not records:
        raise ValueError("No recorded diagnostics in requested interval")
    result = PhysicsDiagnostics(
        backend_id=records[0].backend_id,
        num_steps=len(records),
        stable=all(sample.stable for sample in records),
        interval_start_s=start_s,
        interval_end_s=end_s,
    )
    warnings: Counter[str] = Counter()
    traj_err_sums: dict[str, float] = {}
    traj_err_counts: dict[str, int] = {}
    for sample in records:
        warnings |= Counter(sample.warning_flags)
        if sample.raw_max_penetration_m > result.raw_max_penetration_m:
            result.raw_max_penetration_m = sample.raw_max_penetration_m
            result.worst_contact_pair = sample.worst_contact_pair
        for field in (
            "scale_normalized_max_pen",
            "flex_scale_normalized_max_pen",
            "handover_max_vel_jump_mps",
        ):
            setattr(result, field, max(getattr(result, field), getattr(sample, field)))
        for entity, penetration in sample.per_entity_max_pen.items():
            result.per_entity_max_pen[entity] = max(
                result.per_entity_max_pen.get(entity, 0.0), penetration
            )
        for entity, traj_err in sample.per_entity_traj_err_norm.items():
            traj_err_sums[entity] = traj_err_sums.get(entity, 0.0) + traj_err
            traj_err_counts[entity] = traj_err_counts.get(entity, 0) + 1
        result.handover_impulse_ns += sample.handover_impulse_ns
    result.warning_flags = dict(warnings)
    result.floating_ratio = sum(sample.floating_ratio for sample in records) / len(records)
    result.per_entity_traj_err_norm = {
        entity: traj_err_sums[entity] / traj_err_counts[entity] for entity in traj_err_sums
    }
    return result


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
    dt = float(model.opt.timestep)
    impulse = np.asarray(spec.impulse_ns)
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


def _is_floating_step(model: MjModel, data: MjData, dynamic: list[int], touching: set[int]) -> bool:
    return bool(dynamic) and all(
        body not in touching
        and float(data.xpos[body][2]) > 0.08
        and float(np.linalg.norm(_body_linear_velocity(model, data, body))) < 0.05
        for body in dynamic
    )


def _rollout_contact_summary(
    model: MjModel,
    data: MjData,
    muted: tuple[tuple[int, int], ...],
    summary: PhysicsDiagnostics,
    recorded: list[PhysicsDiagnostics],
    required: list[tuple[int, int]],
) -> None:
    final = copy.copy(data)
    with ScopedContactFilter.mute(final, muted):
        mj_forward(model, final)
    recorded.append(capture_mujoco_diagnostics(model, final))
    contacts = summarize_diagnostics(recorded, summary.interval_start_s, float(data.time))
    summary.scale_normalized_max_pen = max(
        contacts.scale_normalized_max_pen,
        _geometric_penetration(model, data, required) / _scene_scale(model),
    )
    summary.flex_scale_normalized_max_pen = contacts.flex_scale_normalized_max_pen
    summary.per_entity_max_pen = contacts.per_entity_max_pen
    summary.worst_contact_pair = contacts.worst_contact_pair
    summary.interval_end_s = float(data.time)


def evaluate_mujoco_rollout(
    model: MjModel,
    data: MjData,
    *,
    num_steps: int,
    release_schedule: WeldSchedule | None = None,
    muted_pairs: Iterable[BodyPair] | None = None,
    required_pairs: Iterable[BodyPair] | None = None,
    perturbation_spec: PerturbationSpec | None = None,
    backend_id: str = "mujoco",
) -> PhysicsDiagnostics:
    """Advance MjData and score penetration, floating, constraint releases, and perturbations."""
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
    summary = PhysicsDiagnostics(
        backend_id=backend_id, num_steps=num_steps, stable=True, interval_start_s=float(data.time)
    )
    recorded: list[PhysicsDiagnostics] = []
    warnings = Counter(read_warning_counts(data))
    checkpoint, floating_steps, executed_steps = None, 0, 0
    with ScopedContactFilter.mute(data, muted):
        _update_mj_kinematics(model, data)
        summary.raw_max_penetration_m = _geometric_penetration(model, data, required)
        for step in range(num_steps):
            if (
                perturbation_spec is not None
                and checkpoint is None
                and step * float(model.opt.timestep) + 1e-12 >= perturbation_spec.time_s
            ):
                checkpoint = step, copy.copy(data)
            affected = handover.get(step, set())
            before = {body: _body_linear_velocity(model, data, body) for body in affected}
            for eq_id, active in events.get(step, {}).items():
                data.eq_active[eq_id] = active
            mj_step(model, data)
            executed_steps += 1
            warnings |= Counter(read_warning_counts(data))
            penetration, impulse, touching = _contact_metrics(model, data, affected)
            recorded.append(capture_mujoco_diagnostics(model, data))
            summary.handover_impulse_ns += impulse
            summary.raw_max_penetration_m = max(summary.raw_max_penetration_m, penetration)
            _update_mj_kinematics(model, data)
            floating_steps += int(_is_floating_step(model, data, dynamic, touching))
            issue = _rollout_issue(data, dynamic, warnings)
            if issue is not None:
                summary.stable = False
                summary.notes.append(f"{issue} at step {step}")
                break
            for body, velocity in before.items():
                jump = float(np.linalg.norm(_body_linear_velocity(model, data, body) - velocity))
                summary.handover_max_vel_jump_mps = max(summary.handover_max_vel_jump_mps, jump)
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
    summary.floating_ratio = floating_steps / max(1, executed_steps)
    _rollout_contact_summary(model, data, muted, summary, recorded, required)
    if perturbation_spec is not None:
        summary.perturbation = _evaluate_perturbation(
            model, checkpoint, perturbation_spec, events, muted, dynamic
        )
    return summary
