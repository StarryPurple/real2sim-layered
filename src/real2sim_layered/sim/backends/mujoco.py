"""Canonical scene lowering and stateful MuJoCo physics sessions."""

from __future__ import annotations

import copy
import hashlib
import math
from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, cast
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import (
    ActivationMode,
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    HandoverState,
    InterfaceKind,
    MechanicalDomainKind,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    PartSpec,
    PhysicsDiagnostics,
)
from real2sim_layered.schemas.models import CameraSpec
from real2sim_layered.schemas.pipeline import (
    AdvanceResult,
    BackendArtifact,
    BackendCapabilitySpec,
    DistanceQuery,
    DistanceResult,
    DistanceStatus,
    RenderPassBundle,
    TimeInterval,
)
from real2sim_layered.sim._mujoco import (
    ScopedContactFilter,
    _body_linear_velocity,
    body_name_id,
    eq_name_id,
    load_mjcf_model,
    mj_forward,
    mj_step,
    new_mj_data,
    restore_mj_state,
    snapshot_mj_state,
)
from real2sim_layered.sim.backends._mujoco_render import (
    frame0_silhouette_renderer as _frame0_silhouette_renderer,
)
from real2sim_layered.sim.backends._mujoco_render import (
    render_debug_orthogonal_views as _render_debug_orthogonal_views,
)
from real2sim_layered.sim.backends._mujoco_render import (
    render_views as _render_views,
)
from real2sim_layered.sim.backends._mujoco_render import (
    render_views_with_passes as _render_views_with_passes,
)
from real2sim_layered.sim.backends._mujoco_skinning import FlexVisualSyncer
from real2sim_layered.sim.cavity import (
    build_hollow_container_boxes,
    carve_container_mesh_walls_bounded,
)
from real2sim_layered.sim.diagnostics import (
    StepDiagnosticSample,
    _contact_metrics,
    build_diagnostics_model_cache,
    capture_mujoco_step_sample,
    summarize_diagnostics,
)
from real2sim_layered.sim.registry import CapabilityMismatchError
from real2sim_layered.sim.trajectory import EntityPoseTrajectory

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
    _attachment_parents(parts, parents)
    return parents


def _attachment_parents(
    parts: dict[str, tuple[EntitySpec, PartSpec]], parents: dict[str, MechanicsConstraintSpec]
) -> None:
    for _, part in parts.values():
        if part.constitutive == ConstitutiveKind.RIGID:
            continue
        targets = {region.target_part_id for region in part.attachments}
        if not targets:
            continue
        if len(targets) != 1 or not targets <= parts.keys() or part.part_id in targets:
            raise ValueError(f"Attachment requires one distinct known target: {part.part_id}")
        target = next(iter(targets))
        if parts[target][1].constitutive != ConstitutiveKind.RIGID:
            raise ValueError("Attachment targets must be rigid")
        if part.part_id in parents and parents[part.part_id].part_a != target:
            raise ValueError(f"Conflicting attachment parent: {part.part_id}")
        parents.setdefault(
            part.part_id,
            MechanicsConstraintSpec(
                constraint_id=f"{part.part_id}__attachment",
                kind=MechanicsConstraintKind.BOUNDARY_ATTACHMENT,
                part_a=target,
                part_b=part.part_id,
            ),
        )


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
            specular="0.10",
            shininess="0.15",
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
            if part.mesh_path.is_file() and _carved_geoms(body, part, asset):
                return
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


_MESH_CACHE: OrderedDict[tuple[str, int, int], tuple[str, trimesh.Trimesh]] = OrderedDict()
_MESH_CACHE_MAX_ENTRIES = 32


def _load_mesh_with_digest(path: Path) -> tuple[trimesh.Trimesh, str]:
    resolved = path.resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    cached = _MESH_CACHE.get(key)
    if cached is not None:
        _MESH_CACHE.move_to_end(key)
        digest, mesh = cached
        return mesh, digest
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    mesh = cast(trimesh.Trimesh, trimesh.load_mesh(resolved, force="mesh"))
    _MESH_CACHE[key] = (digest, mesh)
    _MESH_CACHE.move_to_end(key)
    while len(_MESH_CACHE) > _MESH_CACHE_MAX_ENTRIES:
        _MESH_CACHE.popitem(last=False)
    return mesh, digest


def _carved_geoms(body: ET.Element, part: PartSpec, asset: ET.Element) -> bool:
    assert part.mesh_path is not None
    assert part.hollow_shell is not None
    mesh, mesh_digest = _load_mesh_with_digest(part.mesh_path)
    carved = carve_container_mesh_walls_bounded(
        mesh,
        part.hollow_shell,
        mesh_digest=mesh_digest,
    )
    if not (
        carved.report.within_budget
        and carved.report.opening_preserved
        and carved.walls
        and len(carved.mass_fractions) == len(carved.walls)
        and all(len(np.unique(wall.vertices, axis=0)) >= 4 for wall in carved.walls)
    ):
        return False
    for index, (wall, frac) in enumerate(zip(carved.walls, carved.mass_fractions, strict=True)):
        name = f"{part.part_id}_wall_mesh_{index}"
        ET.SubElement(
            asset,
            "mesh",
            name=name,
            vertex=_numbers(wall.vertices.ravel()),
            face=" ".join(str(int(value)) for value in wall.faces.ravel()),
        )
        ET.SubElement(
            body,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            group="3",
            rgba="0 0 0 0",
            mass=str(part.mass_kg * frac),
            friction="0.8 0.005 0.0001",
        )
    return True


def _domain_continuum(part: PartSpec) -> ContinuumPartSpec:
    domain = part.mechanical_domain
    dimension: Literal[1, 2, 3] = 3 if part.constitutive == ConstitutiveKind.ELASTIC_SOLID else 2
    if domain is not None:
        dimensions: dict[MechanicalDomainKind, Literal[1, 2, 3]] = {
            MechanicalDomainKind.SOLID: 3,
            MechanicalDomainKind.SHELL: 2,
            MechanicalDomainKind.ROD: 1,
        }
        if domain.domain_kind not in dimensions:
            raise ValueError(f"Nonrigid part requires a continuum domain: {part.part_id}")
        dimension = dimensions[domain.domain_kind]
    radius = float(np.clip(0.12 * min(part.size_m), 0.003, 0.012))
    if domain is not None and dimension == 2 and domain.thickness_m is not None:
        radius = 0.5 * domain.thickness_m
    if domain is not None and dimension == 1 and domain.cross_section_radius_m is not None:
        radius = domain.cross_section_radius_m
    counts = {3: (3, 3, 3), 2: (4, 4, 1), 1: (5, 1, 1)}[dimension]
    counts = cast(
        tuple[int, int, int],
        tuple(
            min(count, max(2, math.ceil(extent / (2 * radius)) - 1)) if count > 1 else 1
            for count, extent in zip(counts, part.size_m, strict=True)
        ),
    )
    # Guarantee MuJoCo's strict `spacing > 2 * radius` invariant while preserving exact outer span.
    active_radius_caps = [
        0.44 * extent / count
        for extent, count in zip(part.size_m, counts, strict=True)
        if count > 1
    ]
    if active_radius_caps:
        radius = max(1e-4, min(radius, min(active_radius_caps)))
    spacing = tuple(
        max(2.05 * radius, (extent - 2 * radius) / (count - 1))
        if count > 1
        else max(extent, 2.05 * radius)
        for extent, count in zip(part.size_m, counts, strict=True)
    )
    return ContinuumPartSpec(
        dim=dimension,
        grid_counts=counts,
        spacing_m=cast(tuple[float, float, float], spacing),
        radius_m=radius,
        young_modulus_pa=domain.young_modulus_pa if domain else 1.5e4,
        poisson_ratio=domain.poisson_ratio if domain else 0.3,
        damping=domain.damping if domain else 1.5,
    )


def _continuum(part: PartSpec) -> tuple[ContinuumPartSpec, tuple[int, ...]]:
    spec = part.continuum or _domain_continuum(part)
    expected = {3} if part.constitutive == ConstitutiveKind.ELASTIC_SOLID else {1, 2}
    if spec.dim not in expected:
        raise ValueError(f"Constitutive/dimension mismatch: {part.part_id}")
    counts = tuple(count if axis < spec.dim else 1 for axis, count in enumerate(spec.grid_counts))
    if any(count < 2 for count in counts[: spec.dim]) or any(
        value <= 0 for value in spec.spacing_m
    ):
        raise ValueError(f"Invalid continuum grid: {part.part_id}")
    if part.continuum is not None and (
        "size_m" in part.model_fields_set or "spacing_m" not in spec.model_fields_set
    ):
        radius = min(
            spec.radius_m,
            *(
                0.99 * extent / (2 * count)
                for extent, count in zip(part.size_m, counts, strict=True)
                if count > 1
            ),
        )
        spacing = tuple(
            min(spacing, max(0.004, extent - 2 * radius) / (count - 1))
            if count > 1
            else max(spacing, 2.01 * radius)
            for extent, count, spacing in zip(part.size_m, counts, spec.spacing_m, strict=True)
        )
        spec = spec.model_copy(update={"spacing_m": spacing, "radius_m": radius})
    if part.attachments:
        vertices = (
            np.asarray(list(np.ndindex(counts))) - (np.asarray(counts) - 1) / 2
        ) * spec.spacing_m
        pins = set(spec.pinned_vertex_ids)
        for region in part.attachments:
            selected = np.flatnonzero(
                np.linalg.norm(vertices - region.anchor_local_m, axis=1) <= region.radius_m + 1e-10
            )
            if not len(selected):
                raise ValueError(f"Attachment region contains no flex vertices: {part.part_id}")
            pins.update(int(index) for index in selected)
        spec = spec.model_copy(update={"pinned_vertex_ids": sorted(pins)})
    return spec, counts


def _add_flex(parent: ET.Element, part: PartSpec, pose: dict[str, str], attached: bool) -> None:
    spec, counts = _continuum(part)
    extra_attrs = {"group": "3"} if part.mesh_path is not None else {}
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
        **extra_attrs,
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
        ET.SubElement(self.root, "size", memory="256M")
        ET.SubElement(self.root, "compiler", angle="radian", autolimits="true")
        integrator = "discrete" if hasattr(_mj.mjtIntegrator, "mjINT_DISCRETE") else "implicitfast"
        ET.SubElement(self.root, "option", timestep="0.002", integrator=integrator)
        default = ET.SubElement(self.root, "default")
        ET.SubElement(default, "geom", solref="0.005 1", solimp="0.95 0.99 0.001")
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
            pos="0 -2 3",
            dir="0 1 -1",
            diffuse="0.45 0.45 0.45",
        )
        self.bodies: dict[str, ET.Element] = {}
        self.visiting: set[str] = set()
        self.flex_anchors: dict[str, str] = {}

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
            if (
                relation is not None
                and parent.get("mocap") == "true"
                and _continuum(part)[0].dim == 3
            ):
                parent = self._elastic_anchor(relation.part_a)
            _add_flex(parent, part, pose, relation is not None)
            if part.mesh_path is not None:
                vis_body = ET.SubElement(
                    parent, "body", {}, name=f"{part.part_id}__flexvis", **pose
                )
                _visual_mesh_geom(vis_body, part, self.asset, visual_only=True)
            self.bodies[part_id] = parent
        else:
            body = ET.SubElement(parent, "body", {}, name=part_id, **pose)
            self._add_motion(body, entity, relation)
            _add_geoms(body, part, self.asset)
            self.bodies[part_id] = body
        self.visiting.remove(part_id)
        return self.bodies[part_id]

    def _elastic_anchor(self, target: str) -> ET.Element:
        name = f"{target}__elastic_anchor"
        if name in self.bodies:
            return self.bodies[name]
        self.flex_anchors[name] = target
        body = ET.SubElement(
            self.world, "body", {}, name=name, **_relative_pose(_pose(*self.parts[target]), None)
        )
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "inertial", pos="0 0 0", mass="0.001", diaginertia="1e-6 1e-6 1e-6")
        self.bodies[name] = body
        return body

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
                    damping=str(relation.joint_damping),
                    stiffness=str(relation.joint_stiffness),
                )
        elif entity.is_kinematic_carrier:
            body.set("mocap", "true")
        else:
            ET.SubElement(body, "freejoint")

    def add_equalities(self, constraints: list[MechanicsConstraintSpec]) -> None:
        equality = ET.SubElement(self.root, "equality")
        for anchor, target in self.flex_anchors.items():
            ET.SubElement(
                equality,
                "weld",
                body1=target,
                body2=anchor,
                solref="0.004 1",
                solimp="0.999 0.9999 0.001",
            )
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
            supports_distance_query_rigid=True,
            supports_distance_query_continuum=False,
            supports_offscreen_render=True,
            supports_shadow_pass=True,
            supports_debug_passes=True,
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
    telemetry: tuple[StepDiagnosticSample, ...] = ()


def _continuum_grid(part: PartSpec) -> tuple[int, tuple[int, int, int]]:
    spec, counts = _continuum(part)
    return spec.dim, (int(counts[0]), int(counts[1]), int(counts[2]))


class MuJoCoSession:
    """Timeline-synchronized simulation with read-only interval telemetry."""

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
        self._telemetry: deque[StepDiagnosticSample] = deque(maxlen=100000)
        self._owners = {
            part.part_id: (entity.entity_id, max(float(np.linalg.norm(part.size_m)), 1e-6))
            for entity in self._ir.entities
            for part in entity.parts
        }
        self._entity_support_states = {
            entity.entity_id: entity.support_state for entity in self._ir.entities
        }
        self._diag_cache = build_diagnostics_model_cache(self.model, self._owners)
        self._scheduled_constraints = self._build_scheduled_constraints()
        self._weld_eq_bodies = self._build_weld_eq_bodies()
        self._kinematic_trajectories = self._build_kinematic_trajectories()
        self._apply_timeline_at_time(0.0)
        self._initialize_velocities()
        self._forward()
        self._entity_obs_trajectories, self._all_obs_times = self._build_entity_obs_trajectories()
        self._verify_flex_clearance()
        initial_sample = capture_mujoco_step_sample(
            self.model,
            self.data,
            self._diag_cache,
            floor_z_m=self._ir.floor_z_m,
        )
        self._attach_traj_errors(initial_sample)
        self._telemetry.append(initial_sample)
        self._flex_syncer = FlexVisualSyncer(self.model, self.data, self._ir, _continuum_grid)
        self._initial_snapshot = self.snapshot()

    def _build_scheduled_constraints(
        self,
    ) -> tuple[
        tuple[str, int, bool, int | None, tuple[int, int] | None, int | None],
        ...,
    ]:
        resolved: list[tuple[str, int, bool, int | None, tuple[int, int] | None, int | None]] = []
        for constraint in self._ir.constraints:
            cid = constraint.constraint_id
            if constraint.kind == MechanicsConstraintKind.PAIRWISE_CONTACT_EXCLUSION:
                body_a, body_b = self._body(constraint.part_a), self._body(constraint.part_b)
                pair = (min(body_a, body_b), max(body_a, body_b))
                resolved.append(
                    (
                        cid,
                        constraint.active_from_frame,
                        constraint.persistent,
                        constraint.release_frame,
                        pair,
                        None,
                    )
                )
            elif constraint.kind in _WELDS:
                eq_id = eq_name_id(self.model, cid)
                if eq_id is not None:
                    resolved.append(
                        (
                            cid,
                            constraint.active_from_frame,
                            constraint.persistent,
                            constraint.release_frame,
                            None,
                            eq_id,
                        )
                    )
        return tuple(resolved)

    def _build_weld_eq_bodies(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        welds: list[tuple[int, tuple[int, ...]]] = []
        for constraint in self._constraints.values():
            if constraint.kind not in _WELDS:
                continue
            eq = eq_name_id(self.model, constraint.constraint_id)
            if eq is None:
                continue
            bodies = tuple(
                int(body)
                for body in (self.model.eq_obj1id[eq], self.model.eq_obj2id[eq])
                if body > 0
            )
            welds.append((eq, bodies))
        return tuple(welds)

    def _collect_flex_vertices(self, flex_ids: list[int]) -> np.ndarray | None:
        verts = [
            self.data.flexvert_xpos[
                int(self.model.flex_vertadr[fid]) : int(self.model.flex_vertadr[fid])
                + int(self.model.flex_vertnum[fid])
            ]
            for fid in flex_ids
            if int(self.model.flex_vertnum[fid]) > 0
        ]
        if not verts:
            return None
        return np.asarray(np.concatenate(verts, axis=0), dtype=np.float64)

    @staticmethod
    def _kabsch_so3_rotation(ref_centered: np.ndarray, cur_centered: np.ndarray) -> Rotation | None:
        """Compute exact Procrustes/Kabsch SO(3) rotation mapping centered ref -> cur vertices."""
        if ref_centered.shape != cur_centered.shape or ref_centered.shape[0] < 3:
            return None
        cov = ref_centered.T @ cur_centered
        if not np.isfinite(cov).all():
            return None
        u_mat, singular_vals, vt_mat = np.linalg.svd(cov)
        # Require at least 2 non-degenerate axes (supports both 3D solids and 2D shells).
        if float(singular_vals[0]) <= 1e-9 or float(singular_vals[1]) <= 1e-9:
            return None
        det_sign = -1.0 if float(np.linalg.det(vt_mat.T @ u_mat.T)) < 0.0 else 1.0
        rot_mat = vt_mat.T @ np.diag([1.0, 1.0, det_sign]) @ u_mat.T
        return Rotation.from_matrix(rot_mat)

    def _build_entity_obs_trajectories(
        self,
    ) -> tuple[
        dict[
            str,
            tuple[
                int | None,
                list[int],
                float,
                tuple[float, ...],
                list[tuple[np.ndarray, Rotation]],
                tuple[np.ndarray, Rotation] | None,
            ],
        ],
        tuple[float, ...],
    ]:
        tracked: dict[
            str,
            tuple[
                int | None,
                list[int],
                float,
                tuple[float, ...],
                list[tuple[np.ndarray, Rotation]],
                tuple[np.ndarray, Rotation] | None,
            ],
        ] = {}
        all_times: set[float] = set()
        for entity in self._ir.entities:
            if len(entity.keyframes) < 2 or not entity.parts:
                continue
            keys = sorted(entity.keyframes, key=lambda key: key.frame_idx)
            ref_rot = Rotation.from_quat(keys[0].quat_wxyz, scalar_first=True)
            raw_obs = [
                (
                    key.frame_idx / self._ir.fps,
                    np.asarray(key.position, dtype=float),
                    Rotation.from_quat(key.quat_wxyz, scalar_first=True),
                )
                for key in keys[1:]
                if key.frame_idx > keys[0].frame_idx
            ]
            if not raw_obs:
                continue
            primary_body: int | None = None
            primary_offset = np.zeros(3, dtype=float)
            flex_ids: list[int] = []
            scale_m = max(
                (float(np.linalg.norm(part.size_m)) for part in entity.parts),
                default=0.08,
            )
            for part in entity.parts:
                bid = body_name_id(self.model, part.part_id)
                if bid is not None and primary_body is None:
                    primary_body = bid
                    primary_offset = np.asarray(part.local_offset_m, dtype=float)
                fid = int(_mj.mj_name2id(self.model, _mj.mjtObj.mjOBJ_FLEX, part.part_id))
                if fid >= 0:
                    flex_ids.append(fid)
            if primary_body is not None or flex_ids:
                flex_ref: tuple[np.ndarray, Rotation] | None = None
                if primary_body is None and flex_ids:
                    init_verts = self._collect_flex_vertices(flex_ids)
                    if init_verts is not None and init_verts.shape[0] >= 3:
                        flex_ref = (init_verts - np.mean(init_verts, axis=0), ref_rot)
                obs_times = tuple(kf_t for kf_t, _, _ in raw_obs)
                obs_samples = [
                    (
                        obs_origin + obs_rot.apply(primary_offset)
                        if primary_body is not None
                        else obs_origin,
                        obs_rot,
                    )
                    for _, obs_origin, obs_rot in raw_obs
                ]
                tracked[entity.entity_id] = (
                    primary_body,
                    flex_ids,
                    max(scale_m, 0.08),
                    obs_times,
                    obs_samples,
                    flex_ref,
                )
                all_times.update(obs_times)
        return tracked, tuple(sorted(all_times))

    def _entity_pose_and_rot_err(
        self,
        primary_body: int | None,
        flex_ids: list[int],
        obs_rot: Rotation,
        flex_ref: tuple[np.ndarray, Rotation] | None,
    ) -> tuple[np.ndarray, float | None] | None:
        if primary_body is not None:
            sim_pos = np.asarray(self.data.xpos[primary_body], dtype=float)
            sim_quat = np.asarray(self.data.xquat[primary_body], dtype=float)
            rot_err_rad: float | None = None
            if np.isfinite(sim_quat).all() and float(np.linalg.norm(sim_quat)) > 1e-12:
                sim_rot = Rotation.from_quat(sim_quat, scalar_first=True)
                rot_err = float((sim_rot.inv() * obs_rot).magnitude())
                if math.isfinite(rot_err):
                    rot_err_rad = rot_err
            return sim_pos, rot_err_rad
        cur_verts = self._collect_flex_vertices(flex_ids)
        if cur_verts is None:
            return None
        sim_pos = np.mean(cur_verts, axis=0)
        rot_err_rad = None
        if flex_ref is not None:
            ref_centered, ref_rot = flex_ref
            delta_rot = self._kabsch_so3_rotation(ref_centered, cur_verts - sim_pos)
            if delta_rot is not None:
                sim_rot = delta_rot * ref_rot
                rot_err = float((sim_rot.inv() * obs_rot).magnitude())
                if math.isfinite(rot_err):
                    rot_err_rad = rot_err
        return sim_pos, rot_err_rad

    def _attach_traj_errors(self, sample: StepDiagnosticSample) -> None:
        if not self._all_obs_times:
            return
        sim_t = sample.time_s
        tol_s = max(float(self.model.opt.timestep) * 0.55, 1e-4)
        lo_t = sim_t - tol_s
        hi_t = sim_t + tol_s
        global_idx = bisect_left(self._all_obs_times, lo_t)
        if global_idx >= len(self._all_obs_times) or self._all_obs_times[global_idx] > hi_t:
            return
        for entity_id, (
            primary_body,
            flex_ids,
            scale_m,
            obs_times,
            obs_samples,
            flex_ref,
        ) in self._entity_obs_trajectories.items():
            idx = bisect_left(obs_times, lo_t)
            if idx >= len(obs_times) or obs_times[idx] > hi_t:
                continue
            obs_pos, obs_rot = obs_samples[idx]
            measured = self._entity_pose_and_rot_err(primary_body, flex_ids, obs_rot, flex_ref)
            if measured is None:
                continue
            sim_pos, rot_err_rad = measured
            pos_err = float(np.linalg.norm(sim_pos - obs_pos) / scale_m)
            if not math.isfinite(pos_err):
                continue
            sample.per_entity_traj_err[entity_id] = pos_err
            if rot_err_rad is not None:
                sample.per_entity_rot_err[entity_id] = rot_err_rad
            sample.per_entity_obs_samples[entity_id] = 1

    def _verify_flex_clearance(self) -> None:
        for entity, part in self._ir.part_map().values():
            if (
                part.mechanical_domain is None
                or part.constitutive == ConstitutiveKind.RIGID
                or entity.is_kinematic_carrier
            ):
                continue
            position, rotation = _pose(entity, part)
            projected_half = float(np.abs(rotation.as_matrix()[2]) @ np.asarray(part.size_m) / 2)
            if position[2] - projected_half < self._ir.floor_z_m - 1e-10:
                continue
            flex = int(_mj.mj_name2id(self.model, _mj.mjtObj.mjOBJ_FLEX, part.part_id))
            start, count = int(self.model.flex_vertadr[flex]), int(self.model.flex_vertnum[flex])
            bottom = float(self.data.flexvert_xpos[start : start + count, 2].min()) - float(
                self.model.flex_radius[flex]
            )
            if bottom < self._ir.floor_z_m - 1e-4:
                raise ValueError(f"Flex collision envelope extends below floor: {part.part_id}")

    def _initialize_velocities(self) -> None:
        held = {
            endpoint
            for constraint in self._ir.constraints
            if constraint.kind == MechanicsConstraintKind.BILATERAL_COUPLING
            and constraint.active_from_frame == 0
            and (constraint.persistent or constraint.release_frame != 0)
            for endpoint in (constraint.part_a, constraint.part_b)
        }
        for entity in self._ir.entities:
            keys = sorted(entity.keyframes, key=lambda key: key.frame_idx)[:6]
            if entity.is_kinematic_carrier or len(keys) < 2 or keys[0].frame_idx > 1:
                continue
            velocities, spins = [], []
            for first, second in pairwise(keys):
                duration = (second.frame_idx - first.frame_idx) / self._ir.fps
                if duration <= 0:
                    continue
                velocities.append((np.asarray(second.position) - first.position) / duration)
                before = Rotation.from_quat(first.quat_wxyz, scalar_first=True)
                after = Rotation.from_quat(second.quat_wxyz, scalar_first=True)
                spins.append((after * before.inv()).as_rotvec() / duration)
            if velocities:
                self._set_initial_velocity(
                    entity, held, np.median(velocities, axis=0), np.median(spins, axis=0)
                )

    def _set_initial_velocity(
        self, entity: EntitySpec, held: set[str], linear: np.ndarray, angular: np.ndarray
    ) -> None:
        linear = linear * min(1.0, 2.0 / max(float(np.linalg.norm(linear)), 1e-12))
        angular = angular * min(1.0, 20.0 / max(float(np.linalg.norm(angular)), 1e-12))
        for part in entity.parts:
            identity = body_name_id(self.model, part.part_id)
            if part.part_id in held or identity is None or not self.model.body_jntnum[identity]:
                continue
            joint = int(self.model.body_jntadr[identity])
            if self.model.jnt_type[joint] != _mj.mjtJoint.mjJNT_FREE:
                continue
            _, rotation = _pose(entity, part)
            velocity = linear + np.cross(angular, rotation.apply(part.local_offset_m))
            velocity *= min(1.0, 2.0 / max(float(np.linalg.norm(velocity)), 1e-12))
            address = int(self.model.jnt_dofadr[joint])
            self.data.qvel[address : address + 6] = np.concatenate(
                (velocity, rotation.inv().apply(angular))
            )

    @property
    def backend_id(self) -> str:
        return "mujoco"

    @property
    def time_s(self) -> float:
        return float(self.data.time)

    @property
    def scene_ir(self) -> FactorizedSceneIR:
        return self._ir

    @property
    def flex_syncer(self) -> FlexVisualSyncer:
        return self._flex_syncer

    def _body(self, part_id: str) -> int:
        body_id = body_name_id(self.model, part_id)
        if part_id not in self._ir.part_map() or body_id is None:
            raise ValueError(f"Expected a rigid part body: {part_id!r}")
        return body_id

    def _forward(self) -> None:
        if self._muted_pairs:
            with ScopedContactFilter.mute(self.data, self._muted_pairs):
                mj_forward(self.model, self.data)
        else:
            mj_forward(self.model, self.data)

    def _build_kinematic_trajectories(
        self,
    ) -> list[tuple[EntityPoseTrajectory, list[tuple[int, np.ndarray]]]]:
        trajectories: list[tuple[EntityPoseTrajectory, list[tuple[int, np.ndarray]]]] = []
        for entity in self._ir.entities:
            if not entity.is_kinematic_carrier or len(entity.keyframes) < 2:
                continue
            mocap_parts: list[tuple[int, np.ndarray]] = []
            for part in entity.parts:
                body_id = body_name_id(self.model, part.part_id)
                if body_id is None:
                    continue
                mocap_id = int(self.model.body_mocapid[body_id])
                if mocap_id >= 0:
                    mocap_parts.append((mocap_id, np.asarray(part.local_offset_m, dtype=float)))
            if mocap_parts:
                trajectories.append((EntityPoseTrajectory.from_entity(entity), mocap_parts))
        return trajectories

    def _apply_kinematic_poses(self, frame_f: float) -> None:
        for trajectory, mocap_parts in self._kinematic_trajectories:
            pose = trajectory.evaluate(frame_f)
            if pose is None:
                continue
            origin, rotation = pose
            quat_wxyz = rotation.as_quat(scalar_first=True)
            for mocap_id, local_offset in mocap_parts:
                self.data.mocap_pos[mocap_id] = origin + rotation.apply(local_offset)
                self.data.mocap_quat[mocap_id] = quat_wxyz

    def _apply_scheduled_constraints(self, frame_f: float) -> None:
        if not self._scheduled_constraints:
            return
        for (
            cid,
            active_from,
            persistent,
            release_frame,
            pair,
            eq_id,
        ) in self._scheduled_constraints:
            if cid in self._manual_constraints:
                continue
            active = frame_f >= active_from and (
                persistent or release_frame is None or frame_f < release_frame
            )
            if pair is not None:
                if active:
                    self._muted_pairs.add(pair)
                else:
                    self._muted_pairs.discard(pair)
            elif eq_id is not None:
                self.data.eq_active[eq_id] = active

    def _apply_timeline_at_time(self, sim_time_s: float) -> None:
        if not self._kinematic_trajectories and not self._scheduled_constraints:
            return
        frame_f = sim_time_s * self._ir.fps
        if self._kinematic_trajectories:
            self._apply_kinematic_poses(frame_f)
        if self._scheduled_constraints:
            self._apply_scheduled_constraints(frame_f)

    def advance_to(self, time_s: float) -> AdvanceResult:
        """Advance simulation forward to `time_s` using timeline-synced stepping."""
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError("Target time must be finite and nonnegative")
        if time_s < self.time_s - 1e-9:
            raise ValueError(
                f"Cannot advance backwards: requested {time_s:.6f}s < current {self.time_s:.6f}s"
            )
        timestep = float(self.model.opt.timestep)
        steps = max(0, math.floor((time_s - self.time_s + 1e-12) / timestep))
        self.step(steps)
        remainder = time_s - self.time_s
        if remainder > 1e-12:
            try:
                self.model.opt.timestep = remainder
                self.step()
                steps += 1
            finally:
                self.model.opt.timestep = timestep
        stable = bool(
            np.isfinite(self.data.qpos).all()
            and np.isfinite(self.data.qvel).all()
            and np.isfinite(self.data.qacc).all()
        )
        return AdvanceResult(
            requested_time_s=time_s,
            reached_time_s=self.time_s,
            steps_taken=steps,
            stable=stable,
        )

    def step(self, num_steps: int = 1) -> None:
        if num_steps < 0:
            raise ValueError("num_steps must be nonnegative")
        floor_z = self._ir.floor_z_m
        diag_cache = self._diag_cache
        has_timeline = bool(self._kinematic_trajectories or self._scheduled_constraints)
        has_welds = bool(self._weld_eq_bodies)
        for _ in range(num_steps):
            before = self._active_weld_velocities() if has_welds else {}
            if has_timeline:
                self._apply_timeline_at_time(float(self.data.time))
            if self._muted_pairs:
                with ScopedContactFilter.mute(self.data, self._muted_pairs):
                    mj_step(self.model, self.data)
            else:
                mj_step(self.model, self.data)
            if has_timeline:
                self._apply_timeline_at_time(float(self.data.time))
            released = (
                {
                    body: velocity
                    for eq, velocities in before.items()
                    if not self.data.eq_active[eq]
                    for body, velocity in velocities.items()
                }
                if before
                else {}
            )
            impulse = _contact_metrics(self.model, self.data, set(released))[1] if released else 0.0
            self._forward()
            sample = capture_mujoco_step_sample(
                self.model,
                self.data,
                diag_cache,
                floor_z_m=floor_z,
            )
            self._attach_traj_errors(sample)
            if released:
                sample.handover_impulse_ns = impulse
                sample.handover_max_vel_jump_mps = max(
                    (
                        float(
                            np.linalg.norm(
                                _body_linear_velocity(self.model, self.data, body) - velocity
                            )
                        )
                        for body, velocity in released.items()
                    ),
                    default=0.0,
                )
            self._telemetry.append(sample)
        if self._scheduled_constraints:
            self._apply_scheduled_constraints(self.time_s * self._ir.fps)

    def _active_weld_velocities(self) -> dict[int, dict[int, np.ndarray]]:
        if not self._weld_eq_bodies:
            return {}
        eq_active = self.data.eq_active
        velocities: dict[int, dict[int, np.ndarray]] = {}
        for eq, bodies in self._weld_eq_bodies:
            if eq_active[eq]:
                velocities[eq] = {
                    body: _body_linear_velocity(self.model, self.data, body) for body in bodies
                }
        return velocities

    def snapshot(self) -> _Snapshot:
        state = snapshot_mj_state(self.model, self.data)
        state["qfrc_applied"] = self.data.qfrc_applied.copy()
        state["xfrc_applied"] = self.data.xfrc_applied.copy()
        return _Snapshot(
            self.model,
            state,
            frozenset(self._muted_pairs),
            frozenset(self._manual_constraints),
            tuple(self._telemetry),
        )

    def restore(self, snap: Any) -> None:
        if not isinstance(snap, _Snapshot) or snap.model is not self.model:
            raise ValueError("Snapshot must belong to this session's model")
        self._muted_pairs = set(snap.muted_pairs)
        self._manual_constraints = set(snap.manual_constraints)
        self._telemetry = deque(snap.telemetry, maxlen=100000)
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

    def probe_distance(self, query: DistanceQuery) -> DistanceResult:
        """Engine-agnostic signed-distance probe distinguishing missing geometry from exact."""
        if (
            body_name_id(self.model, query.part_a) is None
            or body_name_id(self.model, query.part_b) is None
        ):
            return DistanceResult(
                status=DistanceStatus.UNSUPPORTED,
                distance_m=None,
                note=f"No rigid body for pair ({query.part_a}, {query.part_b})",
            )
        geoms_a = self._collision_geoms(query.part_a)
        geoms_b = self._collision_geoms(query.part_b)
        if not geoms_a or not geoms_b:
            return DistanceResult(
                status=DistanceStatus.UNSUPPORTED,
                distance_m=None,
                note=f"Missing collision geometry for pair ({query.part_a}, {query.part_b})",
            )
        original = self.data
        checkpoint = self.snapshot()
        try:
            self.data = copy.copy(original)
            if int(self.model.nv) == 0 and int(self.model.nflex) == 0:
                self.data.time = float(query.time_s)
                self._apply_timeline_at_time(float(query.time_s))
            else:
                if query.time_s < self.time_s - 1e-6:
                    self.restore(self._initial_snapshot)
                if abs(query.time_s - self.time_s) > 1e-6:
                    self.advance_to(query.time_s)
            _mj.mj_kinematics(self.model, self.data)
            self._candidate_geometry(query, geoms_a)
            dist = min(
                float(_mj.mj_geomDistance(self.model, self.data, first, second, float("inf"), None))
                for first in geoms_a
                for second in geoms_b
            )
        finally:
            self.data = original
            self._muted_pairs = set(checkpoint.muted_pairs)
            self._manual_constraints = set(checkpoint.manual_constraints)
            self._telemetry = deque(checkpoint.telemetry, maxlen=100000)
        return DistanceResult(status=DistanceStatus.EXACT, distance_m=dist, tolerance_m=1e-4)

    def _candidate_geometry(self, query: DistanceQuery, geoms: list[int]) -> None:
        body = self._body(query.part_a)
        origin = self.data.xpos[body].copy()
        rotation = Rotation.from_quat(self.data.xquat[body], scalar_first=True)
        position = (
            np.asarray(query.candidate_pos_a) if query.candidate_pos_a is not None else origin
        )
        candidate = (
            Rotation.from_quat(query.candidate_quat_a, scalar_first=True)
            if query.candidate_quat_a is not None
            else rotation
        )
        delta = candidate * rotation.inv()
        for geom in geoms:
            self.data.geom_xpos[geom] = position + delta.apply(self.data.geom_xpos[geom] - origin)
            self.data.geom_xmat[geom] = (
                delta.as_matrix() @ self.data.geom_xmat[geom].reshape(3, 3)
            ).ravel()

    def export_artifacts(self) -> tuple[BackendArtifact, ...]:
        """Export serialized MuJoCo scene artifact without exposing backend internals."""
        return (
            BackendArtifact(
                name="scene.mjcf.xml",
                media_type="application/xml",
                content=self.mjcf_xml,
            ),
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

    def read_diagnostics(self, num_steps: int | TimeInterval) -> PhysicsDiagnostics:
        if isinstance(num_steps, TimeInterval):
            return self.read_diagnostics_interval(num_steps)
        if num_steps < 1:
            raise ValueError("A rollout requires at least one step")
        start = self.time_s
        self.step(num_steps)
        samples = [sample for sample in self._telemetry if sample.time_s > start]
        return summarize_diagnostics(
            samples,
            start,
            self.time_s,
            entity_support_states=self._entity_support_states,
        )

    def read_diagnostics_interval(self, interval: TimeInterval) -> PhysicsDiagnostics:
        if (
            not (math.isfinite(interval.start_s) and math.isfinite(interval.end_s))
            or interval.end_s < interval.start_s
        ):
            raise ValueError("Diagnostics interval must be finite and ordered")
        if (
            interval.end_s > self.time_s + 1e-9
            or interval.start_s < self._telemetry[0].time_s - 1e-9
        ):
            raise ValueError("Diagnostics interval lies outside recorded history")
        return summarize_diagnostics(
            (
                sample
                for sample in self._telemetry
                if interval.start_s - 1e-12 <= sample.time_s <= interval.end_s + 1e-12
            ),
            interval.start_s,
            interval.end_s,
            entity_support_states=self._entity_support_states,
        )

    def render_views(
        self,
        cameras: list[CameraSpec],
        frame_indices: list[int],
        *,
        scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
    ) -> dict[str, list[np.ndarray]]:
        """Render absolute frame times at IR fps without changing the session state."""
        return _render_views(
            self,
            cameras,
            frame_indices,
            scheduled_handovers=scheduled_handovers,
        )

    def open_frame0_renderer(
        self,
        width: int,
        height: int,
        *,
        scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
    ) -> AbstractContextManager[Callable[[CameraSpec], np.ndarray]]:
        """Open a single reusable segmentation-only renderer at frame 0."""
        return _frame0_silhouette_renderer(
            self,
            width,
            height,
            scheduled_handovers=scheduled_handovers,
        )

    def render_views_with_passes(
        self,
        cameras: list[CameraSpec],
        frame_indices: list[int],
        *,
        scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
        include_shadows: bool = True,
    ) -> RenderPassBundle:
        """Render foreground RGBA and optional physical shadow transmittance without state drift."""
        return _render_views_with_passes(
            self,
            cameras,
            frame_indices,
            scheduled_handovers=scheduled_handovers,
            include_shadows=include_shadows,
        )

    def _current_world_surface_points(self, max_points: int) -> np.ndarray:
        """Collect world-frame surface points across all non-floor visual meshes/geoms/flexes."""
        self._flex_syncer.sync()
        _mj.mj_kinematics(self.model, self.data)
        chunks: list[np.ndarray] = []
        floor_id = int(_mj.mj_name2id(self.model, _mj.mjtObj.mjOBJ_GEOM, "__floor"))
        for gid in range(int(self.model.ngeom)):
            if gid == floor_id or int(self.model.geom_group[gid]) == 3:
                continue
            pos = np.asarray(self.data.geom_xpos[gid], dtype=np.float64)
            rot = np.asarray(self.data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
            gtype = int(self.model.geom_type[gid])
            if gtype == int(_mj.mjtGeom.mjGEOM_MESH):
                mid = int(self.model.geom_dataid[gid])
                if mid >= 0:
                    v_adr = int(self.model.mesh_vertadr[mid])
                    v_num = int(self.model.mesh_vertnum[mid])
                    local_v = np.asarray(
                        self.model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float64
                    )
                    if len(local_v) > 0:
                        chunks.append(pos + local_v @ rot.T)
            else:
                size = np.asarray(self.model.geom_size[gid], dtype=np.float64)
                hx, hy, hz = float(size[0]), float(size[1] or size[0]), float(size[2] or size[0])
                corners = np.array(
                    [
                        [sx * hx, sy * hy, sz * hz]
                        for sx in (-1.0, 0.0, 1.0)
                        for sy in (-1.0, 0.0, 1.0)
                        for sz in (-1.0, 0.0, 1.0)
                    ],
                    dtype=np.float64,
                )
                chunks.append(pos + corners @ rot.T)
        if int(self.model.nflex) > 0:
            for fid in range(int(self.model.nflex)):
                f_adr = int(self.model.flex_vertadr[fid])
                f_num = int(self.model.flex_vertnum[fid])
                flex_v = np.asarray(
                    self.data.flexvert_xpos[f_adr : f_adr + f_num], dtype=np.float64
                )
                if len(flex_v) > 0:
                    chunks.append(flex_v)
        if not chunks:
            return np.zeros((0, 3), dtype=np.float64)
        pts = np.vstack(chunks)
        if len(pts) > max_points:
            stride = max(1, len(pts) // max_points)
            pts = pts[::stride][:max_points]
        return pts

    def sample_world_points(
        self,
        frame_indices: list[int],
        *,
        scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
        max_points: int = 2048,
    ) -> list[np.ndarray]:
        """Sample world-frame 3D surface point clouds at `frame_indices` without mutating state."""
        checkpoint = self.snapshot()
        pending = sorted(scheduled_handovers or [], key=lambda item: item[0])
        handover_idx = 0
        sampled: dict[int, np.ndarray] = {}
        try:
            for frame in sorted(set(frame_indices)):
                while handover_idx < len(pending) and pending[handover_idx][0] <= frame:
                    h_frame, h_state = pending[handover_idx]
                    h_time = h_frame / self._ir.fps
                    if h_time > self.time_s + 1e-9:
                        self.advance_to(h_time)
                    self.inject_state(h_state)
                    handover_idx += 1
                target_time = frame / self._ir.fps
                if target_time > self.time_s + 1e-9:
                    self.advance_to(target_time)
                sampled[frame] = self._current_world_surface_points(max_points)
        finally:
            self._flex_syncer.restore()
            self.restore(checkpoint)
        return [sampled[frame].copy() for frame in frame_indices]

    def render_debug_orthogonal_views(
        self,
        camera: CameraSpec,
        frame_indices: list[int],
        *,
        committed_modes: Mapping[str, ActivationMode],
        scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
    ) -> tuple[dict[str, list[np.ndarray]], list[dict[str, float | int]]]:
        """Render 4 orthogonal debug passes (textured, activation, constitutive, interface) in one pass."""
        return _render_debug_orthogonal_views(
            self,
            camera,
            frame_indices,
            committed_modes=committed_modes,
            scheduled_handovers=scheduled_handovers,
        )
