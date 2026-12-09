"""Thin typed adapter for MuJoCo C-extension dynamic exports."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias, cast

import mujoco
import numpy as np

from real2sim_layered.schemas import FactorizedSceneIR, MechanicsConstraintKind

_mj: Any = cast(Any, mujoco)

MujocoFatalError: type[Exception] = _mj.FatalError

if TYPE_CHECKING:
    MjData: TypeAlias = Any
    MjModel: TypeAlias = Any
else:
    MjData = _mj.MjData
    MjModel = _mj.MjModel


def load_mjcf_model(xml: str) -> Any:
    """Compile an MJCF XML string into a `mujoco.MjModel`."""
    return _mj.MjModel.from_xml_string(xml)


def new_mj_data(model: Any) -> Any:
    """Allocate a `mujoco.MjData` instance for `model`."""
    return _mj.MjData(model)


def mj_step(model: Any, data: Any) -> None:
    """Advance MuJoCo simulation by one timestep."""
    _mj.mj_step(model, data)


def mj_forward(model: Any, data: Any) -> None:
    """Recompute MuJoCo kinematics and derived state without advancing time."""
    _mj.mj_forward(model, data)


def foreground_scene_option() -> Any:
    """Hide the floor display group while retaining it in physics."""
    options = _mj.MjvOption()
    options.geomgroup[5] = 0
    return options


def joint_qpos_adr(model: Any, joint_name: str) -> int | None:
    """Return the starting `qpos` index for a named joint, or None if absent."""
    jnt_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_JOINT, joint_name))
    return int(model.jnt_qposadr[jnt_id]) if jnt_id >= 0 else None


def geom_name_id(model: Any, geom_name: str) -> int | None:
    """Return the geom ID for `geom_name`, or None if absent."""
    gid = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_GEOM, geom_name))
    return gid if gid >= 0 else None


def flex_name_id(model: MjModel, name: str) -> int | None:
    """Return the named flex ID if it exists."""
    flex_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_FLEX, name))
    return flex_id if flex_id >= 0 else None


def eq_name_id(model: MjModel, eq_name: str) -> int | None:
    """Return the named equality ID if it exists."""
    eq_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_EQUALITY, eq_name))
    return eq_id if eq_id >= 0 else None


def body_name_id(model: MjModel, body_name: str) -> int | None:
    """Return the named body ID if it exists."""
    body_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_BODY, body_name))
    return body_id if body_id >= 0 else None


def set_equality_active(model: MjModel, data: MjData, eq_name: str, active: bool) -> bool:
    """Set a declared equality on one simulation instance and report whether it exists."""
    eq_id = eq_name_id(model, eq_name)
    if eq_id is None:
        return False
    data.eq_active[eq_id] = 1 if active else 0
    return True


@dataclass(frozen=True)
class WeldEvent:
    name: str
    active: bool


WeldSchedule = Mapping[int, str | Iterable[str | WeldEvent]]
ResolvedWeldSchedule = dict[int, dict[int, bool]]


def build_coupling_schedule(
    ir: FactorizedSceneIR, steps_per_frame: float, num_steps: int
) -> dict[int, list[WeldEvent]]:
    """Convert bilateral/cohesive coupling changes from IR frames to MuJoCo step boundaries."""
    events: dict[int, list[WeldEvent]] = defaultdict(list)
    releasable_kinds = {
        MechanicsConstraintKind.BILATERAL_COUPLING,
        MechanicsConstraintKind.COHESIVE_INTERFACE,
    }
    for constraint in ir.constraints:
        if constraint.kind not in releasable_kinds:
            continue
        if constraint.active_from_frame > 0 and (
            constraint.release_frame is None
            or constraint.active_from_frame < constraint.release_frame
        ):
            step = min(num_steps - 1, round(constraint.active_from_frame * steps_per_frame))
            events[step].append(WeldEvent(constraint.constraint_id, True))
        if constraint.release_frame is not None and not constraint.persistent:
            step = min(num_steps - 1, round(constraint.release_frame * steps_per_frame))
            events[step].append(WeldEvent(constraint.constraint_id, False))
    return events


def resolve_weld_schedule(
    model: MjModel, schedule: WeldSchedule, num_steps: int
) -> ResolvedWeldSchedule:
    events: ResolvedWeldSchedule = {}
    for step, changes in schedule.items():
        if not 0 <= step < num_steps:
            raise ValueError(f"Weld event step {step} is outside the rollout")
        switches: dict[int, bool] = {}
        for item in (changes,) if isinstance(changes, str) else changes:
            event = WeldEvent(item, False) if isinstance(item, str) else item
            eq_id = eq_name_id(model, event.name)
            if eq_id is None or model.eq_type[eq_id] != _mj.mjtEq.mjEQ_WELD:
                raise ValueError(f"Weld event requires a named weld, got {event.name!r}")
            switches[eq_id] = event.active
        events[step] = switches
    return events


def read_warning_counts(data: MjData) -> dict[str, int]:
    """Return nonzero MuJoCo warning counters keyed by enum name."""
    counts = {}
    for name, index in _mj.mjtWarning.__members__.items():
        if name.startswith("mjWARN_") and (count := int(data.warning[int(index)].number)):
            counts[name] = count
    return counts


class ScopedContactFilter:
    """Mute automatic collision candidates by body pair on individual MjData instances."""

    _lock = Lock()
    _muted: ClassVar[dict[MjData, Counter[frozenset[int]]]] = {}
    _dispatcher: ClassVar[Callable[[MjModel, MjData, int, int], int] | None] = None

    @classmethod
    def _install(cls) -> None:
        previous = _mj.get_mjcb_contactfilter()
        if previous is cls._dispatcher and previous is not None:
            return

        def contact_filter(model: MjModel, data: MjData, geom1: int, geom2: int) -> int:
            with cls._lock:
                pairs = cls._muted.get(data)
            if pairs:
                pair = frozenset((int(model.geom_bodyid[geom1]), int(model.geom_bodyid[geom2])))
                if pair in pairs:
                    return 1
            if previous is not None:
                return int(previous(model, data, geom1, geom2))
            compatible = (model.geom_contype[geom1] & model.geom_conaffinity[geom2]) or (
                model.geom_contype[geom2] & model.geom_conaffinity[geom1]
            )
            return int(not compatible)

        cls._dispatcher = contact_filter
        # Keep the dispatcher installed so registry exits can overlap native collision scans.
        _mj.set_mjcb_contactfilter(contact_filter)

    @classmethod
    @contextmanager
    def mute(cls, data: MjData, pairs: Iterable[tuple[int, int]]) -> Iterator[None]:
        """Mute pairs for the duration of the context, including overlapping scopes."""
        keys = {frozenset(pair) for pair in pairs}
        if not keys:
            yield
            return
        model = data.model
        explicit_pairs = {
            frozenset((int(model.geom_bodyid[a]), int(model.geom_bodyid[b])))
            for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True)
        }
        if keys & explicit_pairs:
            raise ValueError("MuJoCo contact filters only receive automatically generated pairs")
        with cls._lock:
            cls._install()
            cls._muted[data] = cls._muted.get(data, Counter()) + Counter(keys)
        try:
            yield
        finally:
            with cls._lock:
                remaining = cls._muted[data] - Counter(keys)
                if remaining:
                    cls._muted[data] = remaining
                else:
                    del cls._muted[data]


def body_pair_min_distance(
    model: MjModel, data: MjData, body_a_id: int, body_b_id: int, distmax: float = 1.0
) -> float:
    """Return capped signed geom distance at the current poses, independent of contacts."""
    _mj.mj_kinematics(model, data)
    start_a, start_b = (int(model.body_geomadr[i]) for i in (body_a_id, body_b_id))
    stop_a = start_a + int(model.body_geomnum[body_a_id])
    stop_b = start_b + int(model.body_geomnum[body_b_id])
    return min(
        (
            float(_mj.mj_geomDistance(model, data, a, b, distmax, None))
            for a in range(start_a, stop_a)
            for b in range(start_b, stop_b)
        ),
        default=distmax,
    )


_STATE_ARRAYS = (
    "qpos",
    "qvel",
    "act",
    "ctrl",
    "mocap_pos",
    "mocap_quat",
    "eq_active",
    "qacc_warmstart",
)


def snapshot_mj_state(model: MjModel, data: MjData) -> dict[str, Any]:
    """Copy integrated, input, equality and solver warm-start state from MjData."""
    if data.model is not model:
        raise ValueError("Snapshot model must match MjData.model")
    return {
        "time": float(data.time),
        "warning_number": data.warning.number.copy(),
        "warning_lastinfo": data.warning.lastinfo.copy(),
        **{name: getattr(data, name).copy() for name in _STATE_ARRAYS},
    }


def restore_mj_state(model: MjModel, data: MjData, snap: dict[str, Any]) -> None:
    """Restore a snapshot into compatible MjData and recompute derived state."""
    if data.model is not model:
        raise ValueError("Restore model must match MjData.model")
    data.time = snap["time"]
    for name in _STATE_ARRAYS:
        getattr(data, name)[:] = snap[name]
    mj_forward(model, data)
    data.qacc_warmstart[:] = snap["qacc_warmstart"]
    data.warning.number[:] = snap["warning_number"]
    data.warning.lastinfo[:] = snap["warning_lastinfo"]


def _update_mj_kinematics(model: MjModel, data: MjData) -> None:
    """Refresh body and geom poses after integration."""
    _mj.mj_kinematics(model, data)
    _mj.mj_comPos(model, data)


def _body_linear_velocity(model: MjModel, data: MjData, body_id: int) -> np.ndarray:
    """Return world-frame linear velocity at the body frame origin."""
    jacobian = np.empty((3, model.nv))
    _mj.mj_jacBody(model, data, jacobian, None, body_id)
    return jacobian @ data.qvel


def _contact_force_magnitude(model: MjModel, data: MjData, contact_id: int) -> float:
    """Return the magnitude of a contact force in newtons."""
    force = np.empty(6)
    _mj.mj_contactForce(model, data, contact_id, force)
    return float(np.linalg.norm(force[:3]))
