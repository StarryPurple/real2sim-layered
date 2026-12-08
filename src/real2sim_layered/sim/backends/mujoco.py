"""Canonical scene lowering and stateful MuJoCo physics sessions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import (
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    HandoverState,
    InterfaceKind,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    PartSpec,
    PhysicsDiagnostics,
)
from real2sim_layered.schemas.models import CameraSpec
from real2sim_layered.schemas.pipeline import BackendCapabilitySpec
from real2sim_layered.sim._mujoco import (
    ScopedContactFilter,
    body_name_id,
    body_pair_min_distance,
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


def _add_geoms(body: ET.Element, part: PartSpec, asset: ET.Element) -> None:
    common = {"rgba": _numbers(part.rgba), "friction": "0.8 0.005 0.0001"}
    if part.hollow_shell is not None:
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
                **common,
            )
        return
    if any(not np.isfinite(size) or size <= 0 for size in part.size_m):
        raise ValueError(f"Part dimensions must be positive and finite: {part.part_id}")
    if part.mesh_path is not None:
        ET.SubElement(asset, "mesh", name=part.part_id, file=str(part.mesh_path.resolve()))
        geometry = {"type": "mesh", "mesh": part.part_id}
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
        self.asset = ET.SubElement(self.root, "asset")
        self.world = ET.SubElement(self.root, "worldbody")
        ET.SubElement(
            self.world,
            "geom",
            name="__floor",
            type="plane",
            size="2 2 0.1",
            pos=_numbers((0, 0, ir.floor_z_m)),
            rgba="0.6 0.6 0.6 1",
            group="5",
        )
        ET.SubElement(self.world, "light", pos="0 -2 4", dir="0 0 -1")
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
        if part.constitutive != ConstitutiveKind.RIGID:
            if entity.is_kinematic_carrier:
                raise ValueError("Kinematic carriers require rigid parts")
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
        for constraint in self._ir.constraints:
            if constraint.kind == MechanicsConstraintKind.PAIRWISE_CONTACT_EXCLUSION:
                active = constraint.active_from_frame == 0 and (
                    constraint.persistent or constraint.release_frame != 0
                )
                self.set_pair_collision(constraint.part_a, constraint.part_b, not active)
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

    def step(self, num_steps: int = 1) -> None:
        if num_steps < 0:
            raise ValueError("num_steps must be nonnegative")
        with ScopedContactFilter.mute(self.data, self._muted_pairs):
            for _ in range(num_steps):
                mj_step(self.model, self.data)
            mj_forward(self.model, self.data)

    def snapshot(self) -> _Snapshot:
        state = snapshot_mj_state(self.model, self.data)
        state["qfrc_applied"] = self.data.qfrc_applied.copy()
        state["xfrc_applied"] = self.data.xfrc_applied.copy()
        return _Snapshot(self.model, state, frozenset(self._muted_pairs))

    def restore(self, snap: Any) -> None:
        if not isinstance(snap, _Snapshot) or snap.model is not self.model:
            raise ValueError("Snapshot must belong to this session's model")
        self._muted_pairs = set(snap.muted_pairs)
        self.data.qfrc_applied[:] = snap.state["qfrc_applied"]
        self.data.xfrc_applied[:] = snap.state["xfrc_applied"]
        with ScopedContactFilter.mute(self.data, self._muted_pairs):
            restore_mj_state(self.model, self.data, snap.state)

    def set_constraint_active(self, constraint_id: str, active: bool) -> None:
        constraint = self._constraints.get(constraint_id)
        if constraint is None:
            raise ValueError(f"Unknown constraint: {constraint_id!r}")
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
        return body_pair_min_distance(
            self.model, self.data, self._body(part_a), self._body(part_b), distmax=float("inf")
        )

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
        self, cameras: list[CameraSpec], frame_indices: list[int]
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
        try:
            for frame in sorted(set(frame_indices)):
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

    def _render_camera(self, camera: CameraSpec) -> np.ndarray:
        direction = np.asarray(camera.target) - camera.position
        right = np.cross(direction, camera.up)
        if np.linalg.norm(direction) == 0 or np.linalg.norm(right) < 1e-12:
            raise ValueError("Camera direction and up must form a nondegenerate frame")
        direction /= np.linalg.norm(direction)
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        width, height = self.model.vis.global_.offwidth, self.model.vis.global_.offheight
        self.model.vis.global_.offwidth = max(width, camera.width)
        self.model.vis.global_.offheight = max(height, camera.height)
        try:
            with _mj.Renderer(self.model, height=camera.height, width=camera.width) as renderer:
                renderer.update_scene(self.data)
                for view in renderer.scene.camera:
                    view.pos[:] = camera.position
                    view.forward[:] = direction
                    view.up[:] = up
                    view.frustum_center = 0
                    view.frustum_top = view.frustum_near * np.tan(np.deg2rad(camera.fov_deg) / 2)
                    view.frustum_bottom = -view.frustum_top
                rgb = renderer.render().astype(np.float32) / 255
                return np.concatenate((rgb, np.ones((*rgb.shape[:2], 1), dtype=np.float32)), axis=2)
        finally:
            self.model.vis.global_.offwidth, self.model.vis.global_.offheight = width, height
