"""Canonical scene lowering and stateful MuJoCo physics sessions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import (
    ActivationMode,
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    HandoverState,
    InterfaceKind,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    ObservabilityKind,
    PartSpec,
    PhysicsDiagnostics,
)
from real2sim_layered.schemas.models import CameraSpec
from real2sim_layered.schemas.pipeline import BackendCapabilitySpec
from real2sim_layered.sim._mujoco import (
    ScopedContactFilter,
    body_name_id,
    eq_name_id,
    load_mjcf_model,
    mj_forward,
    mj_step,
    new_mj_data,
    restore_mj_state,
    snapshot_mj_state,
)
from real2sim_layered.sim.cavity import build_hollow_container_boxes
from real2sim_layered.sim.diagnostics import evaluate_mujoco_rollout
from real2sim_layered.sim.registry import CapabilityMismatchError

_mj = cast(Any, mujoco)
_WELDS = frozenset(
    {MechanicsConstraintKind.BILATERAL_COUPLING, MechanicsConstraintKind.COHESIVE_INTERFACE}
)
_JOINTS = {
    MechanicsConstraintKind.REVOLUTE_JOINT: "hinge",
    MechanicsConstraintKind.PRISMATIC_JOINT: "slide",
}


def _numbers(values: Iterable[float]) -> str:
    return " ".join(str(float(value)) for value in values)


def _pose(entity: EntitySpec, part: PartSpec) -> tuple[np.ndarray, Rotation]:
    keyframe = min(entity.keyframes, key=lambda key: key.frame_idx) if entity.keyframes else None
    rotation = Rotation.from_quat(
        keyframe.quat_wxyz if keyframe else (1, 0, 0, 0), scalar_first=True
    )
    origin = np.asarray(keyframe.position if keyframe else (0, 0, 0), dtype=float)
    return origin + rotation.apply(part.local_offset_m), rotation


def _relative_pose(
    pose: tuple[np.ndarray, Rotation], parent: tuple[np.ndarray, Rotation] | None
) -> dict[str, str]:
    position, rotation = pose
    if parent is not None:
        parent_position, parent_rotation = parent
        position = parent_rotation.inv().apply(position - parent_position)
        rotation = parent_rotation.inv() * rotation
    return {"pos": _numbers(position), "quat": _numbers(rotation.as_quat(scalar_first=True))}


def _validate_ir(ir: FactorizedSceneIR) -> None:
    part_ids = [part.part_id for entity in ir.entities for part in entity.parts]
    entity_ids = [entity.entity_id for entity in ir.entities]
    constraint_ids = [constraint.constraint_id for constraint in ir.constraints]
    for names in (part_ids, entity_ids, constraint_ids):
        if len(set(names)) != len(names) or any(not name.strip() for name in names):
            raise ValueError("Entity, part and constraint IDs must be nonempty and unique")
    parts = ir.part_map()
    for constraint in ir.constraints:
        if constraint.part_a not in parts or constraint.part_b not in parts:
            raise ValueError(f"Unknown constraint endpoint: {constraint.constraint_id}")
        if constraint.part_a == constraint.part_b:
            raise ValueError(f"Constraint endpoints must differ: {constraint.constraint_id}")
        if (
            constraint.kind == MechanicsConstraintKind.HOLLOW_SHELL_COLLIDER
            and parts[constraint.part_a][1].hollow_shell is None
        ):
            raise ValueError("HOLLOW_SHELL_COLLIDER requires part_a.hollow_shell")
    for _, part in parts.values():
        if part.interface == InterfaceKind.HOLLOW_CAVITY and part.hollow_shell is None:
            raise ValueError(f"Hollow cavity requires hollow_shell: {part.part_id}")
        if part.hollow_shell is not None and part.constitutive != ConstitutiveKind.RIGID:
            raise ValueError("Hollow shell colliders require rigid parts")


def _parent_constraints(ir: FactorizedSceneIR) -> dict[str, MechanicsConstraintSpec]:
    parents: dict[str, MechanicsConstraintSpec] = {}
    parts = ir.part_map()
    for constraint in ir.constraints:
        if (
            constraint.kind not in _JOINTS
            and constraint.kind != MechanicsConstraintKind.BOUNDARY_ATTACHMENT
        ):
            continue
        if all(
            parts[identity][0].is_kinematic_carrier
            for identity in (constraint.part_a, constraint.part_b)
        ):
            continue
        if constraint.part_b in parents:
            raise ValueError(f"Multiple structural parents for {constraint.part_b}")
        if parts[constraint.part_a][1].constitutive != ConstitutiveKind.RIGID:
            raise ValueError("Structural parents must be rigid")
        if parts[constraint.part_b][0].is_kinematic_carrier:
            raise ValueError("A kinematic carrier cannot be a structural child")
        if (
            constraint.kind in _JOINTS
            and parts[constraint.part_b][1].constitutive != ConstitutiveKind.RIGID
        ):
            raise ValueError("Articulated joints require rigid children")
        parents[constraint.part_b] = constraint
    return parents


def _visual_mesh_geom(
    body: ET.Element, part: PartSpec, asset: ET.Element, *, visual_only: bool
) -> str:
    if part.mesh_path is None:
        raise ValueError("Mesh geometry requires a visual mesh path")
    visual_name = f"{part.part_id}_vis"
    ET.SubElement(asset, "mesh", name=visual_name, file=str(part.mesh_path.resolve()))
    appearance = {"rgba": _numbers(part.rgba)}
    if part.texture_path is not None:
        ET.SubElement(
            asset,
            "texture",
            name=f"{part.part_id}_tex",
            type="2d",
            file=str(part.texture_path.resolve()),
        )
        ET.SubElement(
            asset,
            "material",
            name=f"{part.part_id}_mat",
            texture=f"{part.part_id}_tex",
            specular="0.2",
            shininess="0.2",
        )
        appearance = {"material": f"{part.part_id}_mat"}
    if visual_only:
        ET.SubElement(
            body,
            "geom",
            {},
            name=visual_name,
            type="mesh",
            mesh=visual_name,
            contype="0",
            conaffinity="0",
            group="1",
            mass="0",
            **appearance,
        )
    else:
        ET.SubElement(
            body,
            "geom",
            {},
            name=part.part_id,
            type="mesh",
            mesh=visual_name,
            mass=str(part.mass_kg),
            friction="0.8 0.005 0.0001",
            **appearance,
        )
    return visual_name


def _mesh_geoms(body: ET.Element, part: PartSpec, asset: ET.Element) -> None:
    if not part.collision_mesh_paths:
        _visual_mesh_geom(body, part, asset, visual_only=False)
        return
    _visual_mesh_geom(body, part, asset, visual_only=True)
    for index, path in enumerate(part.collision_mesh_paths):
        name = f"{part.part_id}_col_{index}"
        ET.SubElement(asset, "mesh", name=name, file=str(path.resolve()))
        ET.SubElement(
            body,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            group="3",
            rgba="0 0 0 0",
            mass=str(part.mass_kg / len(part.collision_mesh_paths)),
            friction="0.8 0.005 0.0001",
        )


def _add_geoms(body: ET.Element, part: PartSpec, asset: ET.Element) -> None:
    common = {"rgba": _numbers(part.rgba), "friction": "0.8 0.005 0.0001"}
    if part.hollow_shell is not None:
        if part.mesh_path is not None:
            _visual_mesh_geom(body, part, asset, visual_only=True)
            wall_attrs = {"group": "3", "rgba": "0 0 0 0", "friction": "0.8 0.005 0.0001"}
        else:
            wall_attrs = common
        for name, position, size in build_hollow_container_boxes(part.hollow_shell):
            ET.SubElement(
                body,
                "geom",
                {},
                name=f"{part.part_id}_{name}",
                type="box",
                pos=_numbers(position),
                size=_numbers(size),
                mass=str(part.mass_kg / 5),
                **wall_attrs,
            )
        return
    if any(not np.isfinite(size) or size <= 0 for size in part.size_m):
        raise ValueError(f"Part dimensions must be positive and finite: {part.part_id}")
    if part.mesh_path is not None:
        _mesh_geoms(body, part, asset)
        return
    else:
        half = np.asarray(part.size_m) / 2
        size = (
            half
            if part.primitive == "box"
            else half[:1]
            if part.primitive == "sphere"
            else half[[0, 2]]
        )
        geometry = {"type": part.primitive, "size": _numbers(size)}
    ET.SubElement(body, "geom", {}, name=part.part_id, mass=str(part.mass_kg), **geometry, **common)


def _continuum(part: PartSpec) -> tuple[ContinuumPartSpec, tuple[int, ...]]:
    spec = part.continuum or ContinuumPartSpec(
        dim=3 if part.constitutive == ConstitutiveKind.ELASTIC_SOLID else 2
    )
    expected = {3} if part.constitutive == ConstitutiveKind.ELASTIC_SOLID else {1, 2}
    if spec.dim not in expected:
        raise ValueError(f"Constitutive/dimension mismatch: {part.part_id}")
    counts = tuple(count if axis < spec.dim else 1 for axis, count in enumerate(spec.grid_counts))
    if any(count < 2 for count in counts[: spec.dim]) or any(
        value <= 0 for value in spec.spacing_m
    ):
        raise ValueError(f"Invalid continuum grid: {part.part_id}")
    return spec, counts


def _add_flex(parent: ET.Element, part: PartSpec, pose: dict[str, str], attached: bool) -> None:
    spec, counts = _continuum(part)
    flex = ET.SubElement(
        parent,
        "flexcomp",
        {},
        name=part.part_id,
        type="grid",
        dim=str(spec.dim),
        count=" ".join(map(str, counts)),
        spacing=_numbers(spec.spacing_m),
        mass=str(part.mass_kg),
        radius=str(spec.radius_m),
        rgba=_numbers(part.rgba),
        **pose,
    )
    ET.SubElement(flex, "contact", selfcollide="none")
    if spec.dim == 3:
        ET.SubElement(
            flex,
            "elasticity",
            young=str(spec.young_modulus_pa),
            poisson=str(spec.poisson_ratio),
            damping=str(spec.damping),
        )
    else:
        ET.SubElement(flex, "edge", equality="true")
    pins = spec.pinned_vertex_ids or ([0] if attached else [])
    if any(vertex < 0 or vertex >= np.prod(counts) for vertex in pins):
        raise ValueError(f"Pin outside continuum grid: {part.part_id}")
    if pins:
        ET.SubElement(flex, "pin", id=" ".join(map(str, pins)))


class _SceneLowering:
    def __init__(self, ir: FactorizedSceneIR) -> None:
        self.parts = ir.part_map()
        self.parents = _parent_constraints(ir)
        self.root = ET.Element("mujoco", model=ir.case_token)
        ET.SubElement(self.root, "compiler", angle="radian", autolimits="true")
        integrator = "discrete" if hasattr(_mj.mjtIntegrator, "mjINT_DISCRETE") else "implicitfast"
        ET.SubElement(self.root, "option", timestep="0.002", integrator=integrator)
        visual = ET.SubElement(self.root, "visual")
        ET.SubElement(
            visual,
            "headlight",
            ambient="0.45 0.45 0.45",
            diffuse="0.55 0.55 0.55",
            specular="0.15 0.15 0.15",
        )
        self.asset = ET.SubElement(self.root, "asset")
        self.world = ET.SubElement(self.root, "worldbody")
        ET.SubElement(
            self.world,
            "geom",
            name="__floor",
            type="plane",
            size="2 2 0.1",
            pos=_numbers((0, 0, ir.floor_z_m)),
            rgba="0.87 0.89 0.92 1",
            group="5",
        )
        ET.SubElement(
            self.world,
            "light",
            pos="0 -2 4",
            dir="0 0 -1",
            diffuse="0.7 0.7 0.7",
        )
        ET.SubElement(
            self.world,
            "light",
            pos="0 2 3",
            dir="0 -1 -1",
            diffuse="0.35 0.35 0.35",
        )
        self.bodies: dict[str, ET.Element] = {}
        self.visiting: set[str] = set()

    def add_part(self, part_id: str) -> ET.Element:
        if part_id in self.bodies:
            return self.bodies[part_id]
        if part_id in self.visiting:
            raise ValueError("Structural constraints contain a cycle")
        self.visiting.add(part_id)
        entity, part = self.parts[part_id]
        relation = self.parents.get(part_id)
        parent = self.add_part(relation.part_a) if relation else self.world
        parent_pose = _pose(*self.parts[relation.part_a]) if relation else None
        pose = _relative_pose(_pose(entity, part), parent_pose)
        if part.constitutive != ConstitutiveKind.RIGID and not entity.is_kinematic_carrier:
            _add_flex(parent, part, pose, relation is not None)
            self.bodies[part_id] = parent
        else:
            body = ET.SubElement(parent, "body", {}, name=part_id, **pose)
            self._add_motion(body, entity, relation)
            _add_geoms(body, part, self.asset)
            self.bodies[part_id] = body
        self.visiting.remove(part_id)
        return self.bodies[part_id]

    @staticmethod
    def _add_motion(
        body: ET.Element, entity: EntitySpec, relation: MechanicsConstraintSpec | None
    ) -> None:
        if relation is not None:
            if relation.kind in _JOINTS:
                ET.SubElement(
                    body,
                    "joint",
                    name=relation.constraint_id,
                    type=_JOINTS[relation.kind],
                    axis=_numbers(relation.axis),
                    pos=_numbers(relation.anchor_local_m),
                    range=_numbers(relation.range_rad_or_m),
                    damping="0.05",
                )
        elif entity.is_kinematic_carrier:
            body.set("mocap", "true")
        else:
            ET.SubElement(body, "freejoint")

    def add_equalities(self, constraints: list[MechanicsConstraintSpec]) -> None:
        equality = ET.SubElement(self.root, "equality")
        for constraint in constraints:
            if constraint.kind not in _WELDS:
                continue
            if all(
                self.parts[identity][0].is_kinematic_carrier
                for identity in (constraint.part_a, constraint.part_b)
            ):
                continue
            if any(
                self.parts[part_id][1].constitutive != ConstitutiveKind.RIGID
                for part_id in (constraint.part_a, constraint.part_b)
            ):
                raise ValueError("Weld endpoints must be rigid parts")
            active = constraint.active_from_frame == 0 and (
                constraint.persistent or constraint.release_frame != 0
            )
            ET.SubElement(
                equality,
                "weld",
                name=constraint.constraint_id,
                body1=constraint.part_a,
                body2=constraint.part_b,
                active=str(active).lower(),
                solref="0.005 1",
                solimp="0.99 0.995 0.001",
            )


class MuJoCoBackend:
    """Fail-closed lowering of rigid, elastic and slender mechanics."""

    @property
    def capability(self) -> BackendCapabilitySpec:
        return BackendCapabilitySpec(
            backend_id="mujoco",
            supported_constitutive=frozenset(
                {
                    ConstitutiveKind.RIGID,
                    ConstitutiveKind.ELASTIC_SOLID,
                    ConstitutiveKind.FLEXIBLE_1D_2D,
                }
            ),
            supported_constraints=frozenset(
                {
                    MechanicsConstraintKind.BILATERAL_COUPLING,
                    MechanicsConstraintKind.COHESIVE_INTERFACE,
                    MechanicsConstraintKind.BOUNDARY_ATTACHMENT,
                    MechanicsConstraintKind.REVOLUTE_JOINT,
                    MechanicsConstraintKind.PRISMATIC_JOINT,
                    MechanicsConstraintKind.PAIRWISE_CONTACT_EXCLUSION,
                    MechanicsConstraintKind.HOLLOW_SHELL_COLLIDER,
                }
            ),
            supports_offscreen_render=True,
        )

    def compile(self, ir: FactorizedSceneIR) -> MuJoCoSession:
        missing_constitutive, missing_constraints = self.capability.missing_for(ir)
        if missing_constitutive or missing_constraints:
            raise CapabilityMismatchError("mujoco", missing_constitutive, missing_constraints)
        _validate_ir(ir)
        lowering = _SceneLowering(ir)
        for part_id in lowering.parts:
            lowering.add_part(part_id)
        lowering.add_equalities(ir.constraints)
        return MuJoCoSession(ET.tostring(lowering.root, encoding="unicode"), ir)


@dataclass(frozen=True)
class _Snapshot:
    model: Any
    state: dict[str, Any]
    muted_pairs: frozenset[tuple[int, int]]
    manual_constraints: frozenset[str] = frozenset()


_ACTIVATION_RGBA: dict[ActivationMode, tuple[float, float, float, float]] = {
    ActivationMode.L3_AUTONOMOUS: (0.00, 0.62, 0.45, 1.0),
    ActivationMode.L2_BRIDGE: (0.34, 0.71, 0.91, 1.0),
    ActivationMode.L1_DRIVEN: (0.90, 0.62, 0.00, 1.0),
    ActivationMode.L0_OOD: (0.84, 0.37, 0.00, 1.0),
    ActivationMode.L0_LOW_GAIN: (0.84, 0.37, 0.00, 1.0),
    ActivationMode.L0_INFEASIBLE: (0.65, 0.22, 0.22, 1.0),
}

_CONSTITUTIVE_RGBA: dict[ConstitutiveKind, tuple[float, float, float, float]] = {
    ConstitutiveKind.RIGID: (0.00, 0.45, 0.70, 1.0),
    ConstitutiveKind.ELASTIC_SOLID: (0.80, 0.47, 0.65, 1.0),
    ConstitutiveKind.FLEXIBLE_1D_2D: (0.94, 0.89, 0.26, 1.0),
    ConstitutiveKind.PLASTIC_OR_FRACTURE: (0.84, 0.37, 0.00, 1.0),
    ConstitutiveKind.FLUID_OR_MULTIPHYSICS: (0.45, 0.45, 0.45, 1.0),
}

_INTERFACE_RGBA: dict[InterfaceKind, tuple[float, float, float, float]] = {
    InterfaceKind.HOLLOW_CAVITY: (0.00, 0.72, 0.85, 0.40),
    InterfaceKind.CONVEX_HULL: (0.18, 0.65, 0.58, 1.0),
    InterfaceKind.BOUNDARY_ATTACHMENT: (0.95, 0.76, 0.12, 1.0),
    InterfaceKind.FRICTION_SUPPORT: (0.50, 0.56, 0.68, 1.0),
}


def _interpolate_entity_pose(
    entity: EntitySpec, frame_f: float
) -> tuple[np.ndarray, Rotation] | None:
    if not entity.keyframes:
        return None
    # Deduplicate frame indices while preserving sorted order for monotonic PCHIP interpolation.
    by_frame = {key.frame_idx: key for key in entity.keyframes}
    ordered = [by_frame[idx] for idx in sorted(by_frame)]
    if len(ordered) == 1 or frame_f <= ordered[0].frame_idx:
        k0 = ordered[0]
        return np.asarray(k0.position, dtype=float), Rotation.from_quat(
            k0.quat_wxyz, scalar_first=True
        )
    if frame_f >= ordered[-1].frame_idx:
        k1 = ordered[-1]
        return np.asarray(k1.position, dtype=float), Rotation.from_quat(
            k1.quat_wxyz, scalar_first=True
        )
    pos: np.ndarray | None = None
    if len(ordered) >= 3:
        xs = np.asarray([float(key.frame_idx) for key in ordered], dtype=float)
        ys = np.asarray([key.position for key in ordered], dtype=float)
        pos = np.asarray(PchipInterpolator(xs, ys, axis=0)(frame_f), dtype=float)
    for left, right in pairwise(ordered):
        if left.frame_idx <= frame_f <= right.frame_idx:
            span = max(1e-9, float(right.frame_idx - left.frame_idx))
            alpha = (frame_f - left.frame_idx) / span
            if pos is None:
                pos = (1.0 - alpha) * np.asarray(left.position, dtype=float) + alpha * np.asarray(
                    right.position, dtype=float
                )
            q_left = np.asarray(left.quat_wxyz, dtype=float)
            q_right = np.asarray(right.quat_wxyz, dtype=float)
            if float(np.dot(q_left, q_right)) < 0.0:
                q_right = -q_right
            q_mix = (1.0 - alpha) * q_left + alpha * q_right
            norm = float(np.linalg.norm(q_mix))
            q_unit = q_mix / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])
            return pos, Rotation.from_quat(q_unit, scalar_first=True)
    return None


class MuJoCoSession:
    """Mutable simulation; diagnostics advance state and rendering restores it."""

    def __init__(self, mjcf_xml: str, ir: FactorizedSceneIR) -> None:
        self.mjcf_xml = mjcf_xml
        self.model = load_mjcf_model(mjcf_xml)
        self.data = new_mj_data(self.model)
        self._ir = ir.model_copy(deep=True)
        self._constraints = {
            constraint.constraint_id: constraint for constraint in self._ir.constraints
        }
        self._muted_pairs: set[tuple[int, int]] = set()
        self._manual_constraints: set[str] = set()
        self._apply_timeline_at_time(0.0)
        self._forward()

    @property
    def backend_id(self) -> str:
        return "mujoco"

    def _body(self, part_id: str) -> int:
        body_id = body_name_id(self.model, part_id)
        if part_id not in self._ir.part_map() or body_id is None:
            raise ValueError(f"Expected a rigid part body: {part_id!r}")
        return body_id

    def _forward(self) -> None:
        with ScopedContactFilter.mute(self.data, self._muted_pairs):
            mj_forward(self.model, self.data)

    def _apply_kinematic_poses(self, frame_f: float) -> None:
        for entity in self._ir.entities:
            if not entity.is_kinematic_carrier or len(entity.keyframes) < 2:
                continue
            pose = _interpolate_entity_pose(entity, frame_f)
            if pose is None:
                continue
            origin, rotation = pose
            quat_wxyz = rotation.as_quat(scalar_first=True)
            for part in entity.parts:
                body_id = body_name_id(self.model, part.part_id)
                if body_id is None:
                    continue
                mocap_id = int(self.model.body_mocapid[body_id])
                if mocap_id >= 0:
                    self.data.mocap_pos[mocap_id] = origin + rotation.apply(part.local_offset_m)
                    self.data.mocap_quat[mocap_id] = quat_wxyz

    def _apply_scheduled_constraints(self, frame_f: float) -> None:
        for constraint in self._ir.constraints:
            cid = constraint.constraint_id
            if cid in self._manual_constraints:
                continue
            active = frame_f >= constraint.active_from_frame and (
                constraint.persistent
                or constraint.release_frame is None
                or frame_f < constraint.release_frame
            )
            if constraint.kind == MechanicsConstraintKind.PAIRWISE_CONTACT_EXCLUSION:
                body_a, body_b = self._body(constraint.part_a), self._body(constraint.part_b)
                pair = (min(body_a, body_b), max(body_a, body_b))
                if active:
                    self._muted_pairs.add(pair)
                else:
                    self._muted_pairs.discard(pair)
            elif constraint.kind in _WELDS:
                eq_id = eq_name_id(self.model, cid)
                if eq_id is not None:
                    self.data.eq_active[eq_id] = active

    def _apply_timeline_at_time(self, sim_time_s: float) -> None:
        frame_f = sim_time_s * self._ir.fps
        self._apply_kinematic_poses(frame_f)
        self._apply_scheduled_constraints(frame_f)

    def step(self, num_steps: int = 1) -> None:
        if num_steps < 0:
            raise ValueError("num_steps must be nonnegative")
        for _ in range(num_steps):
            self._apply_timeline_at_time(float(self.data.time))
            with ScopedContactFilter.mute(self.data, self._muted_pairs):
                mj_step(self.model, self.data)
        self._apply_timeline_at_time(float(self.data.time))
        self._forward()

    def snapshot(self) -> _Snapshot:
        state = snapshot_mj_state(self.model, self.data)
        state["qfrc_applied"] = self.data.qfrc_applied.copy()
        state["xfrc_applied"] = self.data.xfrc_applied.copy()
        return _Snapshot(
            self.model,
            state,
            frozenset(self._muted_pairs),
            frozenset(self._manual_constraints),
        )

    def restore(self, snap: Any) -> None:
        if not isinstance(snap, _Snapshot) or snap.model is not self.model:
            raise ValueError("Snapshot must belong to this session's model")
        self._muted_pairs = set(snap.muted_pairs)
        self._manual_constraints = set(snap.manual_constraints)
        self.data.qfrc_applied[:] = snap.state["qfrc_applied"]
        self.data.xfrc_applied[:] = snap.state["xfrc_applied"]
        with ScopedContactFilter.mute(self.data, self._muted_pairs):
            restore_mj_state(self.model, self.data, snap.state)

    def set_constraint_active(self, constraint_id: str, active: bool) -> None:
        constraint = self._constraints.get(constraint_id)
        if constraint is None:
            raise ValueError(f"Unknown constraint: {constraint_id!r}")
        self._manual_constraints.add(constraint_id)
        if constraint.kind == MechanicsConstraintKind.PAIRWISE_CONTACT_EXCLUSION:
            self.set_pair_collision(constraint.part_a, constraint.part_b, not active)
        elif constraint.kind in _WELDS:
            equality_id = eq_name_id(self.model, constraint_id)
            if equality_id is None:
                raise ValueError(f"Missing compiled equality: {constraint_id!r}")
            self.data.eq_active[equality_id] = active
        else:
            raise ValueError(f"Structural constraint cannot be toggled: {constraint_id!r}")
        self._forward()

    def set_pair_collision(self, part_a: str, part_b: str, enabled: bool) -> None:
        body_a, body_b = self._body(part_a), self._body(part_b)
        pair = (min(body_a, body_b), max(body_a, body_b))
        if pair[0] == pair[1]:
            raise ValueError("Collision pairs require distinct parts")
        if enabled:
            self._muted_pairs.discard(pair)
        else:
            self._muted_pairs.add(pair)
        self._forward()

    def pair_signed_distance(self, part_a: str, part_b: str) -> float:
        _mj.mj_kinematics(self.model, self.data)
        return min(
            (
                float(_mj.mj_geomDistance(self.model, self.data, first, second, float("inf"), None))
                for first in self._collision_geoms(part_a)
                for second in self._collision_geoms(part_b)
            ),
            default=float("inf"),
        )

    def _collision_geoms(self, part_id: str) -> list[int]:
        body_id = self._body(part_id)
        start = int(self.model.body_geomadr[body_id])
        stop = start + int(self.model.body_geomnum[body_id])
        return [
            identity
            for identity in range(start, stop)
            if self.model.geom_contype[identity] or self.model.geom_conaffinity[identity]
        ]

    def inject_state(self, state: HandoverState) -> None:
        """Write the primary freejoint's world pose and MuJoCo tangent velocity."""
        entity = next(
            (entity for entity in self._ir.entities if entity.entity_id == state.entity_id), None
        )
        if entity is None:
            raise ValueError(f"Unknown entity: {state.entity_id!r}")
        for part in entity.parts:
            body_id = body_name_id(self.model, part.part_id)
            if body_id is None or self.model.body_jntnum[body_id] == 0:
                continue
            joint_id = int(self.model.body_jntadr[body_id])
            if self.model.jnt_type[joint_id] == _mj.mjtJoint.mjJNT_FREE:
                self._inject_freejoint(joint_id, state)
                return
        raise ValueError(f"Entity has no primary freejoint: {state.entity_id!r}")

    def _inject_freejoint(self, joint_id: int, state: HandoverState) -> None:
        position = np.asarray(state.position_m)
        quaternion = np.asarray(state.quat_wxyz)
        velocity = np.asarray((*state.linear_vel_mps, *state.angular_vel_rps))
        if (
            not np.isfinite(np.concatenate((position, quaternion, velocity))).all()
            or np.linalg.norm(quaternion) == 0
        ):
            raise ValueError("Handover state must be finite with a nonzero quaternion")
        qpos_address = int(self.model.jnt_qposadr[joint_id])
        dof_address = int(self.model.jnt_dofadr[joint_id])
        self.data.qpos[qpos_address : qpos_address + 7] = np.concatenate(
            (position, quaternion / np.linalg.norm(quaternion))
        )
        self.data.qvel[dof_address : dof_address + 6] = velocity
        self._forward()

    def read_diagnostics(self, num_steps: int) -> PhysicsDiagnostics:
        return evaluate_mujoco_rollout(
            self.model,
            self.data,
            num_steps=num_steps,
            muted_pairs=self._muted_pairs,
            backend_id=self.backend_id,
        )

    def render_views(
        self,
        cameras: list[CameraSpec],
        frame_indices: list[int],
        *,
        scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
    ) -> dict[str, list[np.ndarray]]:
        """Render absolute frame times at IR fps without changing the session state."""
        if len({camera.name for camera in cameras}) != len(cameras):
            raise ValueError("Camera names must be unique")
        if any(
            frame < 0 or frame / self._ir.fps < self.data.time - 1e-9 for frame in frame_indices
        ):
            raise ValueError("Cannot render frames preceding the current simulation time")
        checkpoint = self.snapshot()
        frames: dict[str, dict[int, np.ndarray]] = {camera.name: {} for camera in cameras}
        pending = sorted(scheduled_handovers or [], key=lambda item: item[0])
        handover_idx = 0
        try:
            for frame in sorted(set(frame_indices)):
                while handover_idx < len(pending) and pending[handover_idx][0] <= frame:
                    h_frame, h_state = pending[handover_idx]
                    h_steps = round(
                        (h_frame / self._ir.fps - self.data.time) / self.model.opt.timestep
                    )
                    if h_steps > 0:
                        self.step(h_steps)
                    self.inject_state(h_state)
                    handover_idx += 1
                steps = round((frame / self._ir.fps - self.data.time) / self.model.opt.timestep)
                self.step(max(0, steps))
                for camera in cameras:
                    frames[camera.name][frame] = self._render_camera(camera)
        finally:
            self.restore(checkpoint)
        return {
            camera.name: [frames[camera.name][frame].copy() for frame in frame_indices]
            for camera in cameras
        }

    @staticmethod
    def _camera_basis(camera: CameraSpec) -> tuple[np.ndarray, np.ndarray]:
        direction = np.asarray(camera.target, dtype=float) - np.asarray(
            camera.position, dtype=float
        )
        right = np.cross(direction, camera.up)
        if np.linalg.norm(direction) == 0 or np.linalg.norm(right) < 1e-12:
            raise ValueError("Camera direction and up must form a nondegenerate frame")
        direction /= np.linalg.norm(direction)
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        return direction, up

    @staticmethod
    def _configure_renderer_camera(
        renderer: Any, camera: CameraSpec, direction: np.ndarray, up: np.ndarray
    ) -> None:
        for view in renderer.scene.camera:
            view.pos[:] = camera.position
            view.forward[:] = direction
            view.up[:] = up
            view.frustum_center = 0
            view.frustum_top = view.frustum_near * np.tan(np.deg2rad(camera.fov_deg) / 2)
            view.frustum_bottom = -view.frustum_top

    def _apply_semantic_palette(
        self,
        palette_by_part: Mapping[str, tuple[float, float, float, float]],
        *,
        include_collision_group: bool,
    ) -> None:
        for part_id, rgba in palette_by_part.items():
            body_id = body_name_id(self.model, part_id)
            if body_id is not None:
                start = int(self.model.body_geomadr[body_id])
                stop = start + int(self.model.body_geomnum[body_id])
                for gid in range(start, stop):
                    if not include_collision_group and int(self.model.geom_group[gid]) == 3:
                        continue
                    self.model.geom_matid[gid] = -1
                    self.model.geom_rgba[gid] = rgba
            flex_id = int(_mj.mj_name2id(self.model, _mj.mjtObj.mjOBJ_FLEX, part_id))
            if flex_id >= 0 and self.model.nflex > 0:
                self.model.flex_rgba[flex_id] = rgba

    @staticmethod
    def _interface_obs_rgba(
        entity: EntitySpec, part: PartSpec
    ) -> tuple[float, float, float, float]:
        if part.interface == InterfaceKind.HOLLOW_CAVITY:
            return _INTERFACE_RGBA[InterfaceKind.HOLLOW_CAVITY]
        if entity.observability == ObservabilityKind.ENCLOSED_UNOBSERVED:
            return (0.86, 0.20, 0.62, 1.0)
        if entity.observability == ObservabilityKind.CONTACT_OCCLUDED:
            return (0.92, 0.50, 0.72, 1.0)
        return _INTERFACE_RGBA.get(part.interface, (0.18, 0.65, 0.58, 1.0))

    def _build_orthogonal_palettes(
        self, committed_modes: Mapping[str, ActivationMode]
    ) -> tuple[
        dict[str, tuple[float, float, float, float]],
        dict[str, tuple[float, float, float, float]],
        dict[str, tuple[float, float, float, float]],
    ]:
        activation_palette: dict[str, tuple[float, float, float, float]] = {}
        constitutive_palette: dict[str, tuple[float, float, float, float]] = {}
        interface_palette: dict[str, tuple[float, float, float, float]] = {}
        for entity in self._ir.entities:
            mode = committed_modes.get(entity.entity_id, ActivationMode.L1_DRIVEN)
            act_rgba = _ACTIVATION_RGBA.get(mode, (0.90, 0.62, 0.00, 1.0))
            for part in entity.parts:
                activation_palette[part.part_id] = act_rgba
                constitutive_palette[part.part_id] = _CONSTITUTIVE_RGBA.get(
                    part.constitutive, (0.5, 0.5, 0.5, 1.0)
                )
                interface_palette[part.part_id] = self._interface_obs_rgba(entity, part)
        return activation_palette, constitutive_palette, interface_palette

    def _advance_to_frame(
        self, frame: int, pending: list[tuple[int, HandoverState]], handover_idx: int
    ) -> int:
        while handover_idx < len(pending) and pending[handover_idx][0] <= frame:
            h_frame, h_state = pending[handover_idx]
            h_steps = round((h_frame / self._ir.fps - self.data.time) / self.model.opt.timestep)
            if h_steps > 0:
                self.step(h_steps)
            self.inject_state(h_state)
            handover_idx += 1
        steps = round((frame / self._ir.fps - self.data.time) / self.model.opt.timestep)
        self.step(max(0, steps))
        return handover_idx

    def _frame_contact_telemetry(self, frame: int) -> dict[str, float | int]:
        ncon = int(self.data.ncon)
        max_pen_m = max(
            (
                -float(self.data.contact[i].dist)
                for i in range(ncon)
                if float(self.data.contact[i].dist) < 0.0
            ),
            default=0.0,
        )
        return {"frame_idx": frame, "ncon": ncon, "max_pen_mm": round(max_pen_m * 1000.0, 2)}

    def _render_debug_pass(
        self,
        renderer: Any,
        camera: CameraSpec,
        basis: tuple[np.ndarray, np.ndarray],
        *,
        palette: Mapping[str, tuple[float, float, float, float]] | None,
        show_col_group: bool,
        show_contacts: bool,
    ) -> np.ndarray:
        if palette is not None:
            self._apply_semantic_palette(palette, include_collision_group=show_col_group)
        options = _mj.MjvOption()
        options.geomgroup[3] = 1 if show_col_group else 0
        options.geomgroup[5] = 1
        if show_contacts:
            options.flags[_mj.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
        renderer.update_scene(self.data, scene_option=options)
        self._configure_renderer_camera(renderer, camera, basis[0], basis[1])
        return np.asarray(renderer.render(), dtype=np.uint8)

    def render_debug_orthogonal_views(
        self,
        camera: CameraSpec,
        frame_indices: list[int],
        *,
        committed_modes: Mapping[str, ActivationMode],
        scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
    ) -> tuple[dict[str, list[np.ndarray]], list[dict[str, float | int]]]:
        """Render 4 orthogonal debug passes (textured, activation, constitutive, interface) in one pass."""
        if any(
            frame < 0 or frame / self._ir.fps < self.data.time - 1e-9 for frame in frame_indices
        ):
            raise ValueError("Cannot render frames preceding the current simulation time")
        basis = self._camera_basis(camera)
        act_pal, const_pal, iface_pal = self._build_orthogonal_palettes(committed_modes)
        pass_specs: tuple[
            tuple[str, Mapping[str, tuple[float, float, float, float]] | None, bool, bool], ...
        ] = (
            ("textured", None, False, False),
            ("activation", act_pal, False, False),
            ("constitutive", const_pal, False, False),
            ("interface_contacts", iface_pal, True, True),
        )
        checkpoint = self.snapshot()
        orig_geom_rgba = self.model.geom_rgba.copy()
        orig_geom_matid = self.model.geom_matid.copy()
        orig_flex_rgba = self.model.flex_rgba.copy() if self.model.nflex > 0 else None
        width, height = self.model.vis.global_.offwidth, self.model.vis.global_.offheight
        self.model.vis.global_.offwidth = max(width, camera.width)
        self.model.vis.global_.offheight = max(height, camera.height)
        rendered: dict[str, dict[int, np.ndarray]] = {spec[0]: {} for spec in pass_specs}
        telemetry_by_frame: dict[int, dict[str, float | int]] = {}
        pending = sorted(scheduled_handovers or [], key=lambda item: item[0])
        handover_idx = 0

        def _restore_appearance() -> None:
            self.model.geom_rgba[:] = orig_geom_rgba
            self.model.geom_matid[:] = orig_geom_matid
            if orig_flex_rgba is not None:
                self.model.flex_rgba[:] = orig_flex_rgba

        try:
            with _mj.Renderer(self.model, height=camera.height, width=camera.width) as renderer:
                renderer.disable_segmentation_rendering()
                for frame in sorted(set(frame_indices)):
                    handover_idx = self._advance_to_frame(frame, pending, handover_idx)
                    telemetry_by_frame[frame] = self._frame_contact_telemetry(frame)
                    for name, palette, show_col, show_con in pass_specs:
                        _restore_appearance()
                        rendered[name][frame] = self._render_debug_pass(
                            renderer,
                            camera,
                            basis,
                            palette=palette,
                            show_col_group=show_col,
                            show_contacts=show_con,
                        )
        finally:
            _restore_appearance()
            self.model.vis.global_.offwidth, self.model.vis.global_.offheight = width, height
            self.restore(checkpoint)

        return (
            {spec[0]: [rendered[spec[0]][f].copy() for f in frame_indices] for spec in pass_specs},
            [dict(telemetry_by_frame[frame]) for frame in frame_indices],
        )

    def _render_camera(self, camera: CameraSpec) -> np.ndarray:
        direction, up = self._camera_basis(camera)
        width, height = self.model.vis.global_.offwidth, self.model.vis.global_.offheight
        self.model.vis.global_.offwidth = max(width, camera.width)
        self.model.vis.global_.offheight = max(height, camera.height)
        try:
            with _mj.Renderer(self.model, height=camera.height, width=camera.width) as renderer:
                options = _mj.MjvOption()
                options.geomgroup[3] = 0
                options.geomgroup[5] = 1
                renderer.disable_segmentation_rendering()
                renderer.update_scene(self.data, scene_option=options)
                self._configure_renderer_camera(renderer, camera, direction, up)
                rgb = renderer.render().astype(np.float32) / 255
                renderer.enable_segmentation_rendering()
                try:
                    segmentation = renderer.render()
                finally:
                    renderer.disable_segmentation_rendering()
                floor_id = _mj.mj_name2id(self.model, _mj.mjtObj.mjOBJ_GEOM, "__floor")
                foreground = (segmentation[..., 1] == _mj.mjtObj.mjOBJ_GEOM) & (
                    segmentation[..., 0] != floor_id
                )
                foreground |= segmentation[..., 1] == _mj.mjtObj.mjOBJ_FLEX
                alpha = foreground.astype(np.float32)[..., None]
                return np.concatenate((rgb, alpha), axis=2)
        finally:
            self.model.vis.global_.offwidth, self.model.vis.global_.offheight = width, height
