"""Deterministic MuJoCo physical rollout diagnostics."""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from real2sim_layered.schemas import (
    SUPPORT_PHYSICS,
    EntityLocalDiagnostics,
    PerturbationMetrics,
    PhysicsDiagnostics,
    SupportState,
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
    mj_forward,
    mj_step,
    read_warning_counts,
    resolve_weld_schedule,
)

_POSITION_BOUND_M = 20.0
_POSITION_BOUND_SQ = _POSITION_BOUND_M * _POSITION_BOUND_M
_ENTITY_FLOATING_CLEARANCE_M = SUPPORT_PHYSICS.floating_clearance_m
_FLOATING_SPEED_SQ = 0.05 * 0.05
_RESET_WARNINGS = {"mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC"}
_UNSTABLE_WARNINGS = _RESET_WARNINGS | {"mjWARN_CONTACTFULL"}
_GEOM_SPHERE = int(_mj.mjtGeom.mjGEOM_SPHERE)
_GEOM_BOX = int(_mj.mjtGeom.mjGEOM_BOX)
_GEOM_CYLINDER = int(_mj.mjtGeom.mjGEOM_CYLINDER)
_GEOM_CAPSULE = int(_mj.mjtGeom.mjGEOM_CAPSULE)
_GEOM_MESH = int(_mj.mjtGeom.mjGEOM_MESH)
_JNT_FREE = int(_mj.mjtJoint.mjJNT_FREE)
_WARNING_INDEX_NAMES: tuple[tuple[int, str], ...] = tuple(
    (int(index), name)
    for name, index in _mj.mjtWarning.__members__.items()
    if name.startswith("mjWARN_")
)
BodyRef = str | int
BodyPair = tuple[BodyRef, BodyRef]


@dataclass(slots=True, frozen=True)
class _GeomBottomSpec:
    """Pre-resolved static geometry parameters for fast bottom-Z clearance checks."""

    gtype: int
    s0: float
    s1: float
    s2: float
    rbound: float
    mesh_verts: np.ndarray | None = None
    mesh_bounds: tuple[float, float, float, float, float, float] | None = None
    mesh_extremal: tuple[tuple[float, float, float], ...] = ()


@dataclass(slots=True)
class DiagnosticsModelCache:
    """Model-static lookup tables built once per (MjModel, owners) pair."""

    scene_scale: float
    dynamic_bodies: tuple[int, ...]
    dynamic_entity_bodies: dict[str, tuple[int, ...]]
    known_entities: tuple[str, ...]
    floating_entities: tuple[str, ...]
    geom_bodyid: tuple[int, ...]
    geom_owner_info: tuple[tuple[str, str, float], ...]
    geom_is_known: tuple[bool, ...]
    flex_owner_info: tuple[tuple[str, str, float], ...]
    flex_is_known: tuple[bool, ...]
    unknown_owner_info: tuple[str, str, float]
    all_owners_known: bool
    body_geoms: dict[int, tuple[int, ...]]
    body_geom_type_size: tuple[_GeomBottomSpec | None, ...]
    body_freejoint_dofadr: dict[int, int]
    jac_buf: np.ndarray


@dataclass(slots=True)
class StepDiagnosticSample:
    """Lightweight native-Python per-step telemetry sample (zero Pydantic overhead)."""

    time_s: float
    stable: bool
    fatal_error: bool
    warning_flags: dict[str, int]
    scale_normalized_max_pen: float
    flex_scale_normalized_max_pen: float
    raw_max_penetration_m: float
    worst_contact_pair: str | None
    floating_ratio: float
    handover_impulse_ns: float
    handover_max_vel_jump_mps: float
    per_entity_rigid_pen: dict[str, float]
    per_entity_flex_pen: dict[str, float]
    per_entity_floating: dict[str, float]
    per_entity_traj_err: dict[str, float]
    per_entity_rot_err: dict[str, float]
    per_entity_obs_samples: dict[str, int]
    known_entities: tuple[str, ...] = ()
    floating_entities: tuple[str, ...] = ()
    backend_id: str = "mujoco"
    execution_stage: Literal["candidate_rollout", "replay_baseline", "committed_mixed_mode"] = (
        "candidate_rollout"
    )
    cavity_conflict_detected: bool = False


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


def _bodies_within_bounds(data: Any, dynamic_body_ids: list[int] | tuple[int, ...]) -> int | None:
    xpos = data.xpos
    for body_id in dynamic_body_ids:
        pos = xpos[body_id]
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        if x * x + y * y + z * z > _POSITION_BOUND_SQ:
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


def _rollout_issue(
    data: MjData, ids: list[int] | tuple[int, ...], warnings: Mapping[str, int]
) -> str | None:
    if warnings and _UNSTABLE_WARNINGS.intersection(warnings):
        return "MuJoCo reported an unstable step"
    if not (
        np.isfinite(data.qpos).all()
        and np.isfinite(data.qvel).all()
        and np.isfinite(data.qacc).all()
    ):
        return "Non-finite state"
    escaped = _bodies_within_bounds(data, ids)
    return None if escaped is None else f"Body {escaped} exited scene bounds"


def _read_warning_counts_fast(data: MjData) -> dict[str, int]:
    warning_numbers = data.warning.number
    if not warning_numbers.any():
        return {}
    return {
        name: count for idx, name in _WARNING_INDEX_NAMES if (count := int(warning_numbers[idx]))
    }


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


def _extract_support_state(meta: Any) -> SupportState:
    if isinstance(meta, SupportState):
        return meta
    if isinstance(meta, Mapping):
        raw = meta.get("support_state", SupportState.UNKNOWN)
        return raw if isinstance(raw, SupportState) else SupportState(str(raw))
    raw_attr = getattr(meta, "support_state", None)
    if isinstance(raw_attr, SupportState):
        return raw_attr
    if isinstance(raw_attr, str):
        return SupportState(raw_attr)
    return SupportState.UNKNOWN


def _build_geom_bottom_spec(model: MjModel, gid: int) -> _GeomBottomSpec:
    gtype = int(model.geom_type[gid])
    size = model.geom_size[gid]
    s0, s1, s2 = float(size[0]), float(size[1]), float(size[2])
    rbound = float(model.geom_rbound[gid])
    if gtype == _GEOM_MESH:
        mid = int(model.geom_dataid[gid])
        if mid >= 0:
            v_adr = int(model.mesh_vertadr[mid])
            v_num = int(model.mesh_vertnum[mid])
            if v_num > 0:
                local_v = np.asarray(model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float64)
                mins = local_v.min(axis=0)
                maxs = local_v.max(axis=0)
                bounds = (
                    float(mins[0]),
                    float(maxs[0]),
                    float(mins[1]),
                    float(maxs[1]),
                    float(mins[2]),
                    float(maxs[2]),
                )
                ext_indices = {
                    int(local_v[:, 0].argmin()),
                    int(local_v[:, 0].argmax()),
                    int(local_v[:, 1].argmin()),
                    int(local_v[:, 1].argmax()),
                    int(local_v[:, 2].argmin()),
                    int(local_v[:, 2].argmax()),
                }
                extremal = tuple(
                    (float(local_v[i, 0]), float(local_v[i, 1]), float(local_v[i, 2]))
                    for i in ext_indices
                )
                return _GeomBottomSpec(
                    gtype=gtype,
                    s0=s0,
                    s1=s1,
                    s2=s2,
                    rbound=rbound,
                    mesh_verts=local_v,
                    mesh_bounds=bounds,
                    mesh_extremal=extremal,
                )
    return _GeomBottomSpec(gtype=gtype, s0=s0, s1=s1, s2=s2, rbound=rbound)


def _build_body_geom_cache(
    model: MjModel, dynamic: tuple[int, ...]
) -> tuple[dict[int, tuple[int, ...]], tuple[_GeomBottomSpec | None, ...]]:
    body_geoms: dict[int, tuple[int, ...]] = {}
    specs: list[_GeomBottomSpec | None] = [None] * int(model.ngeom)
    for body_id in dynamic:
        start = int(model.body_geomadr[body_id])
        stop = start + int(model.body_geomnum[body_id])
        if stop <= start:
            continue
        collision = tuple(
            gid
            for gid in range(start, stop)
            if model.geom_contype[gid] or model.geom_conaffinity[gid]
        )
        geoms = collision or tuple(range(start, stop))
        body_geoms[body_id] = geoms
        for gid in geoms:
            if specs[gid] is None:
                specs[gid] = _build_geom_bottom_spec(model, gid)
    return body_geoms, tuple(specs)


def _build_freejoint_dof_map(model: MjModel, dynamic: tuple[int, ...]) -> dict[int, int]:
    freejoint_dofs: dict[int, int] = {}
    for body_id in dynamic:
        if int(model.body_parentid[body_id]) == 0 and int(model.body_jntnum[body_id]) == 1:
            jnt_id = int(model.body_jntadr[body_id])
            if int(model.jnt_type[jnt_id]) == _JNT_FREE:
                freejoint_dofs[body_id] = int(model.jnt_dofadr[jnt_id])
    return freejoint_dofs


def _build_dynamic_entity_bodies(
    model: MjModel,
    dynamic: tuple[int, ...],
    identities: Mapping[str, tuple[str, float]],
) -> dict[str, tuple[int, ...]]:
    grouped: dict[str, list[int]] = {}
    for body_id in dynamic:
        body_name = str(model.body(body_id).name)
        if identities:
            if body_name not in identities:
                continue
            entity_id = identities[body_name][0]
        else:
            entity_id = body_name or str(body_id)
        grouped.setdefault(entity_id, []).append(body_id)
    return {entity_id: tuple(bodies) for entity_id, bodies in grouped.items()}


def build_diagnostics_model_cache(
    model: MjModel,
    owners: Mapping[str, tuple[str, float]] | None = None,
) -> DiagnosticsModelCache:
    """Precompute model-static indices for zero-allocation per-step diagnostics."""
    scale = _scene_scale(model)
    identities = owners or {}
    known_entities = tuple(dict.fromkeys(entity for entity, _ in identities.values()))
    known_set = set(known_entities)
    dynamic = tuple(body for body in range(1, model.nbody) if model.body_dofnum[body] > 0)
    dynamic_entity_bodies = _build_dynamic_entity_bodies(model, dynamic, identities)
    floating_entities = tuple(dict.fromkeys((*known_entities, *dynamic_entity_bodies.keys())))

    geom_bodyid = tuple(int(model.geom_bodyid[gid]) for gid in range(model.ngeom))
    body_names = tuple(
        str(model.body(bid).name) if bid else "__floor" for bid in range(model.nbody)
    )
    geom_owner_info: list[tuple[str, str, float]] = []
    geom_is_known: list[bool] = []
    for body in geom_bodyid:
        raw_name = body_names[body]
        if raw_name == "__floor":
            geom_owner_info.append(("__floor", "__floor", scale))
            geom_is_known.append(True)
        else:
            entity_id, entity_scale = identities.get(raw_name, (raw_name, scale))
            geom_owner_info.append((raw_name, entity_id, max(entity_scale, 1e-6)))
            geom_is_known.append(entity_id in known_set)

    flex_owner_info: list[tuple[str, str, float]] = []
    flex_is_known: list[bool] = []
    for fid in range(model.nflex):
        raw_name = str(_mj.mj_id2name(model, _mj.mjtObj.mjOBJ_FLEX, fid))
        entity_id, entity_scale = identities.get(raw_name, (raw_name, scale))
        flex_owner_info.append((raw_name, entity_id, max(entity_scale, 1e-6)))
        flex_is_known.append(entity_id in known_set)

    unk_entity, unk_scale = identities.get("__unknown", ("__unknown", scale))
    unknown_owner_info = ("__unknown", unk_entity, max(unk_scale, 1e-6))
    body_geoms, body_geom_type_size = _build_body_geom_cache(model, dynamic)
    return DiagnosticsModelCache(
        scene_scale=scale,
        dynamic_bodies=dynamic,
        dynamic_entity_bodies=dynamic_entity_bodies,
        known_entities=known_entities,
        floating_entities=floating_entities,
        geom_bodyid=geom_bodyid,
        geom_owner_info=tuple(geom_owner_info),
        geom_is_known=tuple(geom_is_known),
        flex_owner_info=tuple(flex_owner_info),
        flex_is_known=tuple(flex_is_known),
        unknown_owner_info=unknown_owner_info,
        all_owners_known=all(geom_is_known) and all(flex_is_known),
        body_geoms=body_geoms,
        body_geom_type_size=body_geom_type_size,
        body_freejoint_dofadr=_build_freejoint_dof_map(model, dynamic),
        jac_buf=np.empty((3, int(model.nv)), dtype=np.float64),
    )


def _body_linear_speed_sq(
    model: MjModel, data: MjData, cache: DiagnosticsModelCache, body_id: int
) -> float:
    dof_adr = cache.body_freejoint_dofadr.get(body_id, -1)
    if dof_adr >= 0:
        qvel = data.qvel
        vx, vy, vz = float(qvel[dof_adr]), float(qvel[dof_adr + 1]), float(qvel[dof_adr + 2])
        return vx * vx + vy * vy + vz * vz
    _mj.mj_jacBody(model, data, cache.jac_buf, None, body_id)
    vel = cache.jac_buf @ data.qvel
    vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
    return vx * vx + vy * vy + vz * vz


def _mesh_bottom_z_above(
    spec: _GeomBottomSpec, center_z: float, xmat: Any, threshold_z: float
) -> bool:
    if spec.mesh_verts is None or spec.mesh_bounds is None:
        return center_z - spec.rbound > threshold_z
    r0, r1, r2 = float(xmat[6]), float(xmat[7]), float(xmat[8])
    xmin, xmax, ymin, ymax, zmin, zmax = spec.mesh_bounds
    eps = 1e-9 * max(
        1.0,
        abs(center_z)
        + abs(threshold_z)
        + max(abs(xmin), abs(xmax))
        + max(abs(ymin), abs(ymax))
        + max(abs(zmin), abs(zmax)),
    )
    lb = (
        center_z
        + (r0 * xmin if r0 >= 0.0 else r0 * xmax)
        + (r1 * ymin if r1 >= 0.0 else r1 * ymax)
        + (r2 * zmin if r2 >= 0.0 else r2 * zmax)
    )
    if lb > threshold_z + eps:
        return True
    ub = center_z + min(vx * r0 + vy * r1 + vz * r2 for vx, vy, vz in spec.mesh_extremal)
    if ub < threshold_z - eps:
        return False
    return center_z + float(np.min(spec.mesh_verts @ xmat[6:9])) > threshold_z


def _geom_bottom_z_above(
    spec: _GeomBottomSpec, geom_xpos: Any, geom_xmat: Any, gid: int, threshold_z: float
) -> bool:
    center_z = float(geom_xpos[gid][2])
    gtype = spec.gtype
    if gtype == _GEOM_SPHERE:
        return center_z - spec.s0 > threshold_z
    xmat = geom_xmat[gid]
    if gtype == _GEOM_BOX:
        extent = (
            abs(float(xmat[6])) * spec.s0
            + abs(float(xmat[7])) * spec.s1
            + abs(float(xmat[8])) * spec.s2
        )
        return center_z - extent > threshold_z
    if gtype == _GEOM_CYLINDER:
        axis_z = abs(float(xmat[8]))
        radial_z = math.sqrt(max(0.0, 1.0 - axis_z * axis_z))
        return center_z - axis_z * spec.s1 - radial_z * spec.s0 > threshold_z
    if gtype == _GEOM_CAPSULE:
        return center_z - abs(float(xmat[8])) * spec.s1 - spec.s0 > threshold_z
    if gtype == _GEOM_MESH:
        return _mesh_bottom_z_above(spec, center_z, xmat, threshold_z)
    return center_z - spec.rbound > threshold_z


def _body_bottom_z_above(
    cache: DiagnosticsModelCache, data: MjData, body_id: int, threshold_z: float
) -> bool:
    geoms = cache.body_geoms.get(body_id)
    if not geoms:
        return float(data.xpos[body_id][2]) > threshold_z
    specs = cache.body_geom_type_size
    geom_xpos = data.geom_xpos
    geom_xmat = data.geom_xmat
    for gid in geoms:
        spec = specs[gid]
        if spec is not None and not _geom_bottom_z_above(
            spec, geom_xpos, geom_xmat, gid, threshold_z
        ):
            return False
    return True


def _is_floating_step_cached(
    model: MjModel, data: MjData, cache: DiagnosticsModelCache, touching: set[int]
) -> bool:
    dynamic = cache.dynamic_bodies
    if not dynamic:
        return False
    xpos = data.xpos
    for body in dynamic:
        if (
            body in touching
            or not (float(xpos[body][2]) > 0.08)
            or not (_body_linear_speed_sq(model, data, cache, body) < _FLOATING_SPEED_SQ)
        ):
            return False
    return True


def _is_entity_floating_step_cached(
    model: MjModel,
    data: MjData,
    cache: DiagnosticsModelCache,
    bodies: tuple[int, ...],
    touching: set[int],
    threshold_z: float,
) -> bool:
    """Detect anomalous low-speed mid-air hovering (distinct from ballistic free-fall)."""
    if not bodies:
        return False
    for body in bodies:
        if (
            body in touching
            or not (_body_linear_speed_sq(model, data, cache, body) < _FLOATING_SPEED_SQ)
            or not _body_bottom_z_above(cache, data, body, threshold_z)
        ):
            return False
    return True


def _resolve_contact_side(
    cache: DiagnosticsModelCache, flex_id: int, geom_id: int
) -> tuple[str, str, float, bool]:
    if flex_id >= 0:
        raw_name, entity, denom = cache.flex_owner_info[flex_id]
        return raw_name, entity, denom, cache.flex_is_known[flex_id]
    if geom_id >= 0:
        raw_name, entity, denom = cache.geom_owner_info[geom_id]
        return raw_name, entity, denom, cache.geom_is_known[geom_id]
    raw_name, entity, denom = cache.unknown_owner_info
    return raw_name, entity, denom, False


def _record_contact_entity_pen(
    target_pen: dict[str, float],
    raw_name: str,
    entity: str,
    entity_scale: float,
    is_known: bool,
    penetration: float,
) -> None:
    if raw_name == "__floor" or (penetration == 0.0 and is_known):
        return
    norm_pen = penetration / entity_scale
    prev = target_pen.get(entity)
    if prev is None or norm_pen > prev:
        target_pen[entity] = norm_pen


def _scan_contacts_cached(
    data: MjData, cache: DiagnosticsModelCache
) -> tuple[float, float, float, str | None, dict[str, float], dict[str, float], set[int]]:
    ncon = int(data.ncon)
    if ncon == 0:
        return 0.0, 0.0, 0.0, None, {}, {}, set()
    scale = cache.scene_scale
    geom_bodyid = cache.geom_bodyid
    all_known = cache.all_owners_known
    scale_max_pen = 0.0
    flex_max_pen = 0.0
    raw_max_pen = 0.0
    worst_pair: str | None = None
    rigid_pen: dict[str, float] = {}
    flex_pen: dict[str, float] = {}
    touching: set[int] = set()
    for dist, (g0, g1), (f0, f1) in zip(
        data.contact.dist[:ncon].tolist(),
        data.contact.geom[:ncon].tolist(),
        data.contact.flex[:ncon].tolist(),
        strict=True,
    ):
        if g0 >= 0:
            touching.add(geom_bodyid[g0])
        if g1 >= 0:
            touching.add(geom_bodyid[g1])
        if dist >= 0.0 and all_known and (g0 >= 0 or f0 >= 0) and (g1 >= 0 or f1 >= 0):
            continue
        penetration = -dist if dist < 0.0 else 0.0
        is_flex = g0 < 0 or g1 < 0 or f0 >= 0 or f1 >= 0
        if is_flex:
            flex_max_pen = max(flex_max_pen, penetration / scale)
        else:
            scale_max_pen = max(scale_max_pen, penetration / scale)
        name0, ent0, scale0, known0 = _resolve_contact_side(cache, f0, g0)
        name1, ent1, scale1, known1 = _resolve_contact_side(cache, f1, g1)
        if penetration > raw_max_pen:
            raw_max_pen = penetration
            worst_pair = f"{name0}|{name1}"
        target_pen = flex_pen if is_flex else rigid_pen
        _record_contact_entity_pen(target_pen, name0, ent0, scale0, known0, penetration)
        _record_contact_entity_pen(target_pen, name1, ent1, scale1, known1, penetration)
    return scale_max_pen, flex_max_pen, raw_max_pen, worst_pair, rigid_pen, flex_pen, touching


def capture_mujoco_step_sample(
    model: MjModel,
    data: MjData,
    model_cache: DiagnosticsModelCache,
    *,
    floor_z_m: float = 0.0,
) -> StepDiagnosticSample:
    """Capture one step's physical telemetry into a native-Python dataclass (zero Pydantic)."""
    warnings = _read_warning_counts_fast(data)
    issue = _rollout_issue(data, model_cache.dynamic_bodies, warnings)
    (
        scale_max_pen,
        flex_max_pen,
        raw_max_pen,
        worst_pair,
        rigid_pen,
        flex_pen,
        touching,
    ) = _scan_contacts_cached(data, model_cache)
    floating_ratio = float(_is_floating_step_cached(model, data, model_cache, touching))
    threshold_z = floor_z_m + _ENTITY_FLOATING_CLEARANCE_M
    per_entity_floating: dict[str, float] = {}
    for entity, bodies in model_cache.dynamic_entity_bodies.items():
        if _is_entity_floating_step_cached(model, data, model_cache, bodies, touching, threshold_z):
            per_entity_floating[entity] = 1.0
    return StepDiagnosticSample(
        time_s=float(data.time),
        stable=issue is None,
        fatal_error=issue is not None,
        warning_flags=warnings,
        scale_normalized_max_pen=scale_max_pen,
        flex_scale_normalized_max_pen=flex_max_pen,
        raw_max_penetration_m=raw_max_pen,
        worst_contact_pair=worst_pair,
        floating_ratio=floating_ratio,
        handover_impulse_ns=0.0,
        handover_max_vel_jump_mps=0.0,
        per_entity_rigid_pen=rigid_pen,
        per_entity_flex_pen=flex_pen,
        per_entity_floating=per_entity_floating,
        per_entity_traj_err={},
        per_entity_rot_err={},
        per_entity_obs_samples={},
        known_entities=model_cache.known_entities,
        floating_entities=model_cache.floating_entities,
    )


def capture_mujoco_diagnostics(
    model: MjModel,
    data: MjData,
    owners: Mapping[str, tuple[str, float]] | None = None,
    *,
    floor_z_m: float = 0.0,
    entity_meta: Mapping[str, Any] | None = None,
    model_cache: DiagnosticsModelCache | None = None,
) -> PhysicsDiagnostics:
    """Read one evaluated contact state, separating rigid, deformable, and per-entity signals."""
    cache = model_cache if model_cache is not None else build_diagnostics_model_cache(model, owners)
    sample = capture_mujoco_step_sample(model, data, cache, floor_z_m=floor_z_m)
    support_states = (
        {entity: _extract_support_state(meta) for entity, meta in entity_meta.items()}
        if entity_meta
        else None
    )
    return summarize_diagnostics(
        (sample,),
        sample.time_s,
        sample.time_s,
        entity_support_states=support_states,
    )


@dataclass
class _EntitySummaryAccumulator:
    per_entity_max_pen: dict[str, float] = field(default_factory=dict)
    rigid_pen_max: dict[str, float] = field(default_factory=dict)
    flex_pen_max: dict[str, float] = field(default_factory=dict)
    float_sums: dict[str, float] = field(default_factory=dict)
    float_counts: dict[str, int] = field(default_factory=dict)
    traj_err_sums: dict[str, float] = field(default_factory=dict)
    traj_err_counts: dict[str, int] = field(default_factory=dict)
    rot_err_sums: dict[str, float] = field(default_factory=dict)
    rot_err_counts: dict[str, int] = field(default_factory=dict)
    obs_sample_totals: dict[str, int] = field(default_factory=dict)
    sample_support_states: dict[str, SupportState] = field(default_factory=dict)
    all_entities: set[str] = field(default_factory=set)
    _last_known_entities: tuple[str, ...] | None = None
    _last_float_entities: tuple[str, ...] | None = None
    _float_run_count: int = 0

    def _flush_float_run(self) -> None:
        if self._last_float_entities is None or self._float_run_count == 0:
            return
        run_count = self._float_run_count
        for entity in self._last_float_entities:
            self.all_entities.add(entity)
            self.float_sums.setdefault(entity, 0.0)
            self.float_counts[entity] = self.float_counts.get(entity, 0) + run_count
        self._float_run_count = 0

    def add_step_sample(self, sample: StepDiagnosticSample) -> None:
        if sample.known_entities is not self._last_known_entities:
            self._last_known_entities = sample.known_entities
            for entity in sample.known_entities:
                self.all_entities.add(entity)
                self.per_entity_max_pen.setdefault(entity, 0.0)
        for entity, pen in sample.per_entity_rigid_pen.items():
            self.all_entities.add(entity)
            if pen > self.rigid_pen_max.get(entity, -1.0):
                self.rigid_pen_max[entity] = pen
            if pen > self.per_entity_max_pen.get(entity, -1.0):
                self.per_entity_max_pen[entity] = pen
        for entity, pen in sample.per_entity_flex_pen.items():
            self.all_entities.add(entity)
            if pen > self.flex_pen_max.get(entity, -1.0):
                self.flex_pen_max[entity] = pen
            if pen > self.per_entity_max_pen.get(entity, -1.0):
                self.per_entity_max_pen[entity] = pen
        self._add_step_floating(sample)
        if sample.per_entity_traj_err:
            self._add_weighted_errors(
                sample.per_entity_traj_err,
                sample.per_entity_obs_samples,
                self.traj_err_sums,
                self.traj_err_counts,
            )
        if sample.per_entity_rot_err:
            self._add_weighted_errors(
                sample.per_entity_rot_err,
                sample.per_entity_obs_samples,
                self.rot_err_sums,
                self.rot_err_counts,
            )
        for entity, obs_count in sample.per_entity_obs_samples.items():
            self.all_entities.add(entity)
            self.obs_sample_totals[entity] = self.obs_sample_totals.get(entity, 0) + obs_count

    def _add_step_floating(self, sample: StepDiagnosticSample) -> None:
        if sample.floating_entities:
            if sample.floating_entities is self._last_float_entities:
                self._float_run_count += 1
            else:
                self._flush_float_run()
                self._last_float_entities = sample.floating_entities
                self._float_run_count = 1
            for entity, floating in sample.per_entity_floating.items():
                self.float_sums[entity] = self.float_sums.get(entity, 0.0) + floating
                if entity not in sample.floating_entities:
                    self.all_entities.add(entity)
                    self.float_counts[entity] = self.float_counts.get(entity, 0) + 1
        elif sample.per_entity_floating:
            for entity, floating in sample.per_entity_floating.items():
                self.all_entities.add(entity)
                self.float_sums[entity] = self.float_sums.get(entity, 0.0) + floating
                self.float_counts[entity] = self.float_counts.get(entity, 0) + 1

    def add_physics_sample(self, sample: PhysicsDiagnostics) -> None:
        for entity, penetration in sample.per_entity_max_pen.items():
            self.all_entities.add(entity)
            self.per_entity_max_pen[entity] = max(
                self.per_entity_max_pen.get(entity, 0.0), penetration
            )
            if entity not in sample.per_entity_diagnostics:
                self.rigid_pen_max[entity] = max(self.rigid_pen_max.get(entity, 0.0), penetration)
        for entity, local in sample.per_entity_diagnostics.items():
            self.all_entities.add(entity)
            self.rigid_pen_max[entity] = max(
                self.rigid_pen_max.get(entity, 0.0), local.max_pen_norm
            )
            self.flex_pen_max[entity] = max(
                self.flex_pen_max.get(entity, 0.0), local.flex_max_pen_norm
            )
            if local.support_state != SupportState.UNKNOWN:
                self.sample_support_states[entity] = local.support_state
        for entity, floating in sample.per_entity_floating_ratio.items():
            self.all_entities.add(entity)
            self.float_sums[entity] = self.float_sums.get(entity, 0.0) + floating
            self.float_counts[entity] = self.float_counts.get(entity, 0) + 1
        if sample.per_entity_traj_err_norm:
            self._add_weighted_errors(
                sample.per_entity_traj_err_norm,
                sample.per_entity_obs_samples,
                self.traj_err_sums,
                self.traj_err_counts,
            )
        if sample.per_entity_rot_err_rad:
            self._add_weighted_errors(
                sample.per_entity_rot_err_rad,
                sample.per_entity_obs_samples,
                self.rot_err_sums,
                self.rot_err_counts,
            )
        for entity, obs_count in sample.per_entity_obs_samples.items():
            self.all_entities.add(entity)
            self.obs_sample_totals[entity] = self.obs_sample_totals.get(entity, 0) + obs_count

    def _add_weighted_errors(
        self,
        values: Mapping[str, float],
        obs_counts: Mapping[str, int],
        sums: dict[str, float],
        counts: dict[str, int],
    ) -> None:
        for entity, value in values.items():
            self.all_entities.add(entity)
            weight = max(1, obs_counts.get(entity, 1))
            sums[entity] = sums.get(entity, 0.0) + value * weight
            counts[entity] = counts.get(entity, 0) + weight

    def finalize_fields(
        self,
        entity_support_states: Mapping[str, SupportState] | None,
    ) -> tuple[
        dict[str, float],
        dict[str, float],
        dict[str, float],
        dict[str, float],
        dict[str, int],
        dict[str, EntityLocalDiagnostics],
    ]:
        self._flush_float_run()
        support_map = entity_support_states or {}
        self.all_entities.update(support_map.keys())
        per_entity_floating_ratio = {
            entity: self.float_sums[entity] / self.float_counts[entity]
            for entity in self.float_sums
        }
        per_entity_traj_err_norm = {
            entity: self.traj_err_sums[entity] / self.traj_err_counts[entity]
            for entity in self.traj_err_sums
        }
        per_entity_rot_err_rad = {
            entity: self.rot_err_sums[entity] / self.rot_err_counts[entity]
            for entity in self.rot_err_sums
        }
        per_entity_obs_samples: dict[str, int] = {}
        per_entity_diagnostics: dict[str, EntityLocalDiagnostics] = {}
        for entity in sorted(self.all_entities):
            obs_samples = (
                self.obs_sample_totals[entity]
                if entity in self.obs_sample_totals
                else max(self.traj_err_counts.get(entity, 0), self.rot_err_counts.get(entity, 0))
            )
            per_entity_obs_samples[entity] = obs_samples
            pos_err = (
                per_entity_traj_err_norm[entity]
                if obs_samples > 0 and entity in per_entity_traj_err_norm
                else None
            )
            rot_err = (
                per_entity_rot_err_rad[entity]
                if obs_samples > 0 and entity in per_entity_rot_err_rad
                else None
            )
            per_entity_diagnostics[entity] = EntityLocalDiagnostics(
                max_pen_norm=self.rigid_pen_max.get(entity, 0.0),
                flex_max_pen_norm=self.flex_pen_max.get(entity, 0.0),
                floating_ratio=per_entity_floating_ratio.get(entity, 0.0),
                pos_err_norm=pos_err,
                rot_err_rad=rot_err,
                observed_samples=obs_samples,
                support_state=support_map.get(
                    entity, self.sample_support_states.get(entity, SupportState.UNKNOWN)
                ),
            )
        return (
            self.per_entity_max_pen,
            per_entity_floating_ratio,
            per_entity_traj_err_norm,
            per_entity_rot_err_rad,
            per_entity_obs_samples,
            per_entity_diagnostics,
        )


def summarize_diagnostics(
    samples: Iterable[PhysicsDiagnostics | StepDiagnosticSample],
    start_s: float,
    end_s: float,
    *,
    entity_support_states: Mapping[str, SupportState] | None = None,
) -> PhysicsDiagnostics:
    """Aggregate recorded samples without evaluating or advancing the simulator."""
    records = list(samples)
    if not records:
        raise ValueError("No recorded diagnostics in requested interval")
    stable = True
    fatal_error = False
    cavity_conflict = False
    raw_max_pen = 0.0
    worst_contact_pair: str | None = None
    scale_max_pen = 0.0
    flex_max_pen = 0.0
    handover_max_vel = 0.0
    handover_impulse = 0.0
    floating_sum = 0.0
    warnings: dict[str, int] = {}
    acc = _EntitySummaryAccumulator()
    for sample in records:
        stable = stable and sample.stable
        fatal_error = fatal_error or sample.fatal_error
        cavity_conflict = cavity_conflict or sample.cavity_conflict_detected
        if sample.warning_flags:
            for key, count in sample.warning_flags.items():
                if count > warnings.get(key, 0):
                    warnings[key] = count
        if sample.raw_max_penetration_m > raw_max_pen:
            raw_max_pen = sample.raw_max_penetration_m
            worst_contact_pair = sample.worst_contact_pair
        scale_max_pen = max(scale_max_pen, sample.scale_normalized_max_pen)
        flex_max_pen = max(flex_max_pen, sample.flex_scale_normalized_max_pen)
        handover_max_vel = max(handover_max_vel, sample.handover_max_vel_jump_mps)
        handover_impulse += sample.handover_impulse_ns
        floating_sum += sample.floating_ratio
        if isinstance(sample, StepDiagnosticSample):
            acc.add_step_sample(sample)
        else:
            acc.add_physics_sample(sample)
    (
        per_entity_max_pen,
        per_entity_floating_ratio,
        per_entity_traj_err_norm,
        per_entity_rot_err_rad,
        per_entity_obs_samples,
        per_entity_diagnostics,
    ) = acc.finalize_fields(entity_support_states)
    return PhysicsDiagnostics(
        backend_id=records[0].backend_id,
        num_steps=len(records),
        stable=stable,
        execution_stage=records[0].execution_stage,
        fatal_error=fatal_error,
        warning_flags=warnings,
        scale_normalized_max_pen=scale_max_pen,
        flex_scale_normalized_max_pen=flex_max_pen,
        raw_max_penetration_m=raw_max_pen,
        per_entity_max_pen=per_entity_max_pen,
        per_entity_floating_ratio=per_entity_floating_ratio,
        per_entity_traj_err_norm=per_entity_traj_err_norm,
        per_entity_rot_err_rad=per_entity_rot_err_rad,
        per_entity_obs_samples=per_entity_obs_samples,
        per_entity_diagnostics=per_entity_diagnostics,
        worst_contact_pair=worst_contact_pair,
        interval_start_s=start_s,
        interval_end_s=end_s,
        floating_ratio=floating_sum / len(records),
        handover_max_vel_jump_mps=handover_max_vel,
        handover_impulse_ns=handover_impulse,
        cavity_conflict_detected=cavity_conflict,
    )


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


def _rollout_contact_summary(
    model: MjModel,
    data: MjData,
    muted: tuple[tuple[int, int], ...],
    summary: PhysicsDiagnostics,
    recorded: list[StepDiagnosticSample],
    required: list[tuple[int, int]],
    model_cache: DiagnosticsModelCache,
) -> None:
    final = copy.copy(data)
    with ScopedContactFilter.mute(final, muted):
        mj_forward(model, final)
    recorded.append(capture_mujoco_step_sample(model, final, model_cache))
    contacts = summarize_diagnostics(recorded, summary.interval_start_s, float(data.time))
    summary.scale_normalized_max_pen = max(
        contacts.scale_normalized_max_pen,
        _geometric_penetration(model, data, required) / model_cache.scene_scale,
    )
    summary.flex_scale_normalized_max_pen = contacts.flex_scale_normalized_max_pen
    summary.per_entity_max_pen = contacts.per_entity_max_pen
    summary.per_entity_floating_ratio = contacts.per_entity_floating_ratio
    summary.per_entity_diagnostics = contacts.per_entity_diagnostics
    summary.fatal_error = summary.fatal_error or contacts.fatal_error
    summary.worst_contact_pair = contacts.worst_contact_pair
    summary.interval_end_s = float(data.time)


def _mark_rollout_failure(summary: PhysicsDiagnostics, note: str) -> None:
    summary.stable = False
    summary.fatal_error = True
    summary.notes.append(note)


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
    model_cache = build_diagnostics_model_cache(model)
    dynamic = list(model_cache.dynamic_bodies)
    summary = PhysicsDiagnostics(
        backend_id=backend_id, num_steps=num_steps, stable=True, interval_start_s=float(data.time)
    )
    recorded: list[StepDiagnosticSample] = []
    warnings = Counter(_read_warning_counts_fast(data))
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
            warnings |= Counter(_read_warning_counts_fast(data))
            penetration, impulse, touching = _contact_metrics(model, data, affected)
            recorded.append(capture_mujoco_step_sample(model, data, model_cache))
            summary.handover_impulse_ns += impulse
            summary.raw_max_penetration_m = max(summary.raw_max_penetration_m, penetration)
            _update_mj_kinematics(model, data)
            floating_steps += int(_is_floating_step_cached(model, data, model_cache, touching))
            issue = _rollout_issue(data, dynamic, warnings)
            if issue is not None:
                _mark_rollout_failure(summary, f"{issue} at step {step}")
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
            _mark_rollout_failure(summary, "MuJoCo reported an unstable final state")
    summary.warning_flags = dict(warnings)
    summary.floating_ratio = floating_steps / max(1, executed_steps)
    _rollout_contact_summary(model, data, muted, summary, recorded, required, model_cache)
    if perturbation_spec is not None:
        summary.perturbation = _evaluate_perturbation(
            model, checkpoint, perturbation_spec, events, muted, dynamic
        )
    return summary
