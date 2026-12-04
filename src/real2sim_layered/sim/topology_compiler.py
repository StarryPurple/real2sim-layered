"""Compile persistent body lineages and coarse elastic cages into MuJoCo MJCF."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from trimesh.transformations import quaternion_matrix, quaternion_multiply

from real2sim_layered.schemas import (
    CavitySpec,
    CompiledTopologyPlan,
    ConstraintKind,
    ConstraintSpec,
    FlexCageSpec,
    HandoverWindow,
    KeyframePose,
    LayeredMode,
    PhysicsWorthinessVerdict,
    SceneObjectSpec,
    Vec3,
)
from real2sim_layered.sim.cavity import build_hollow_container_boxes
from real2sim_layered.sim.mujoco_builder import _euler_to_quat_wxyz


def _numbers(values: Iterable[float]) -> str:
    return " ".join(f"{value:.15g}" for value in values)


def _initial_pose(obj: SceneObjectSpec) -> tuple[np.ndarray, np.ndarray]:
    keyframe = min(obj.keyframes, key=lambda frame: frame.frame_idx)
    return np.asarray(keyframe.position), np.asarray(_euler_to_quat_wxyz(keyframe.euler_xyz))


def _mesh_geoms(
    body: ET.Element, assets: ET.Element, obj: SceneObjectSpec, attributes: dict[str, str]
) -> None:
    for index, file in enumerate(obj.collision_mesh_paths):
        name = f"{body.attrib['name']}_hull_{index}"
        ET.SubElement(assets, "mesh", name=name, file=str(Path(file).resolve()))
        hull_attributes = {**attributes, "mass": str(obj.mass_kg / len(obj.collision_mesh_paths))}
        ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, attrib=hull_attributes)


def _add_geoms(
    body: ET.Element,
    assets: ET.Element,
    obj: SceneObjectSpec,
    cavity: CavitySpec | None,
    compliant: bool,
) -> None:
    attributes = {
        "rgba": _numbers(obj.color_rgba),
        "friction": f"{obj.friction} 0.01 0.001",
        "mass": str(obj.mass_kg),
    }
    if compliant:
        attributes |= {"solref": "0.025 0.6", "solimp": "0.25 0.85 0.035", "priority": "1"}
    body_name = body.attrib["name"]
    if cavity is not None:
        walls = build_hollow_container_boxes(cavity)
        total_volume = sum(math.prod(size) for _, _, size in walls)
        for name, center, size in walls:
            wall_attributes = {
                **attributes,
                "mass": str(obj.mass_kg * math.prod(size) / total_volume),
                "solref": "0.006 1",
                "priority": "1",
            }
            ET.SubElement(
                body,
                "geom",
                name=f"{body_name}_{name}",
                type="box",
                pos=_numbers(center),
                size=_numbers(size),
                attrib=wall_attributes,
            )
        return
    if obj.collision_mesh_paths:
        _mesh_geoms(body, assets, obj, attributes)
        return
    hx, hy, hz = obj.size_m
    size: tuple[float, ...] = (hx, hy, hz)
    if obj.primitive == "sphere":
        size = ((hx + hy + hz) / 3,)
    elif obj.primitive in ("capsule", "cylinder"):
        size = ((hx + hy) / 2, hz)
    ET.SubElement(
        body,
        "geom",
        name=f"{body_name}_geom",
        type=obj.primitive,
        size=_numbers(size),
        attrib=attributes,
    )


def _add_flex(world: ET.Element, obj: SceneObjectSpec, cage: FlexCageSpec) -> None:
    pos, quat = _initial_pose(obj)
    flex_type = "grid" if cage.dim == 2 and cage.grid_counts[2] == 1 else "box"
    flex = ET.SubElement(
        world,
        "flexcomp",
        name=f"{obj.object_id}_flex",
        type=flex_type,
        count=_numbers(cage.grid_counts),
        spacing=_numbers(cage.spacing_m),
        pos=_numbers(pos),
        quat=_numbers(quat),
        dim=str(cage.dim),
        mass=str(cage.mass_kg),
        radius=str(cage.radius_m),
        rgba=_numbers(obj.color_rgba),
    )
    ET.SubElement(
        flex,
        "elasticity",
        young=str(cage.young_modulus),
        poisson=str(cage.poisson_ratio),
        damping=str(cage.damping),
        thickness=str(2 * cage.radius_m),
    )
    ET.SubElement(flex, "contact", condim="3", selfcollide="none")


def _carrier_name(name: str) -> str:
    return name if name.endswith("_carrier") else f"{name}_carrier"


def _carrier_objects(
    plan: CompiledTopologyPlan,
) -> tuple[dict[str, SceneObjectSpec], dict[str, str]]:
    carriers = {_carrier_name(obj.object_id): obj for obj in plan.carriers}
    payloads = {obj.object_id: obj for obj in plan.objects}
    weld_carriers = {}
    for constraint in plan.constraints:
        if constraint.is_carrier_weld:
            carrier = _carrier_name(constraint.body_a)
            payload = payloads[constraint.body_b]
            carriers.setdefault(carrier, payload)
            weld_carriers[constraint.constraint_id] = carrier
    return carriers, weld_carriers


def _add_articulation(body: ET.Element, constraint: ConstraintSpec, actuators: ET.Element) -> None:
    name = constraint.constraint_id
    ET.SubElement(
        body,
        "joint",
        name=name,
        type=constraint.kind.value,
        axis=_numbers(constraint.axis),
        pos=_numbers(constraint.anchor_local),
        range=_numbers(constraint.range_rad_or_m),
        limited="true",
        damping="0.15",
    )
    force = constraint.max_force_n
    ET.SubElement(
        actuators,
        "position",
        name=f"{name}_position",
        joint=name,
        kp="100",
        kv="2",
        ctrllimited="true",
        ctrlrange=_numbers(constraint.range_rad_or_m),
        forcelimited="true",
        forcerange=_numbers((-force, force)),
    )


def _attach_body(
    world: ET.Element,
    body: ET.Element,
    bodies: dict[str, ET.Element],
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    joint: ConstraintSpec | None,
) -> None:
    pos, quat = poses[body.attrib["name"]]
    parent = world
    if joint is not None and joint.body_a != "world":
        parent = bodies[joint.body_a]
        parent_pos, parent_quat = poses[joint.body_a]
        rotation = quaternion_matrix(parent_quat)[:3, :3]
        pos = rotation.T @ (pos - parent_pos)
        quat = quaternion_multiply(parent_quat * np.array([1, -1, -1, -1]), quat)
    body.attrib.update(pos=_numbers(pos), quat=_numbers(quat))
    parent.append(body)


def _articulations(
    constraints: list[ConstraintSpec], body_names: set[str]
) -> dict[str, ConstraintSpec]:
    joints: dict[str, ConstraintSpec] = {}
    for constraint in constraints:
        if constraint.kind == ConstraintKind.WELD:
            continue
        parent, child = constraint.body_a, constraint.body_b
        if child not in body_names or parent not in body_names | {"world"}:
            raise ValueError(f"Joint {constraint.constraint_id!r} requires rigid endpoints")
        if child in joints:
            raise ValueError(f"Body {child!r} has multiple articulated parents")
        joints[child] = constraint
    for child in joints:
        visited = set()
        while child in joints:
            if child in visited:
                raise ValueError(f"Articulated topology contains a cycle through {child!r}")
            visited.add(child)
            child = joints[child].body_a
    return joints


def _add_rigid_bodies(
    root: ET.Element,
    world: ET.Element,
    objects: list[SceneObjectSpec],
    plan: CompiledTopologyPlan,
    cages: dict[str, FlexCageSpec],
) -> None:
    assets = ET.SubElement(root, "asset")
    equalities = ET.SubElement(root, "equality")
    actuators = ET.SubElement(root, "actuator")
    carriers, weld_carriers = _carrier_objects(plan)
    cavities = {cavity.container_id: cavity for cavity in plan.cavities}
    bodies = {obj.object_id: ET.Element("body", name=obj.object_id) for obj in objects}
    joints = _articulations(plan.constraints, set(bodies))
    poses = {obj.object_id: _initial_pose(obj) for obj in objects}
    for name, obj in carriers.items():
        pos, quat = _initial_pose(obj)
        carrier = ET.SubElement(
            world, "body", name=name, pos=_numbers(pos), quat=_numbers(quat), mocap="true"
        )
        if name not in weld_carriers.values():
            _add_geoms(carrier, assets, obj, cavities.get(obj.object_id), False)
    for obj in objects:
        name = obj.object_id
        body = bodies[name]
        joint = joints.get(name)
        _attach_body(world, body, bodies, poses, joint)
        if joint is not None:
            _add_articulation(body, joint, actuators)
        elif obj.is_dynamic or any(
            weld.is_carrier_weld and weld.body_b == name for weld in plan.constraints
        ):
            ET.SubElement(body, "freejoint", name=f"{name}_free")
        _add_geoms(body, assets, obj, cavities.get(name), name in cages)
    for constraint in plan.constraints:
        if constraint.kind != ConstraintKind.WELD:
            continue
        name = constraint.constraint_id
        active = constraint.active_from_frame == 0 and constraint.release_frame != 0
        ET.SubElement(
            equalities,
            "weld",
            name=name,
            body1=weld_carriers.get(name, constraint.body_a),
            body2=constraint.body_b,
            active=str(active).lower(),
            solref="0.006 1",
            solimp="0.95 0.99 0.001",
        )


def compile_unified_topology_mjcf(
    plan: CompiledTopologyPlan,
    *,
    timestep: float = 0.002,
    use_compliant_rigid_fallback: bool = False,
) -> str:
    """Compile initial poses and predeclared constraints for a single MuJoCo rollout."""
    if not math.isfinite(timestep) or timestep <= 0:
        raise ValueError("MuJoCo timestep must be positive and finite")
    root = ET.Element("mujoco", model=plan.case_token)
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    use_flex = bool(plan.flex_cages) and not (plan.abstained_ood or use_compliant_rigid_fallback)
    integrator = "discrete" if use_flex else "implicitfast"
    ET.SubElement(
        root,
        "option",
        timestep=str(timestep),
        integrator=integrator,
        cone="elliptic",
        iterations="100",
    )
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        pos=_numbers((0, 0, plan.floor_z)),
        size="0 0 0.1",
        friction="0.7 0.01 0.001",
    )
    if not plan.abstained_ood:
        cages = {cage.object_id: cage for cage in plan.flex_cages}
        rigid = []
        for obj in plan.objects:
            if obj.object_id in cages and not use_compliant_rigid_fallback:
                _add_flex(world, obj, cages[obj.object_id])
            else:
                rigid.append(obj)
        _add_rigid_bodies(root, world, rigid, plan, cages)
    return ET.tostring(root, encoding="unicode")


def skin_render_vertices_barycentric(
    rest_cage_pts: np.ndarray, curr_cage_pts: np.ndarray, rest_mesh_verts: np.ndarray
) -> np.ndarray:
    """Interpolate cage displacements with inverse squared distance and exact node matches."""
    rest, current, vertices = (
        np.asarray(points, dtype=float)
        for points in (rest_cage_pts, curr_cage_pts, rest_mesh_verts)
    )
    if any(points.ndim != 2 or points.shape[1] != 3 for points in (rest, current, vertices)):
        raise ValueError("Cage skinning requires each point array to have shape (N, 3)")
    if not len(rest) or rest.shape != current.shape:
        raise ValueError("Rest and current cages must have the same nonzero node count")

    offsets = current - rest
    result = np.empty_like(vertices)
    batch_size = max(1, 262_144 // len(rest))
    for start in range(0, len(vertices), batch_size):
        batch = vertices[start : start + batch_size]
        delta = batch[:, None, :] - rest
        distance_sq = np.einsum("ijk,ijk->ij", delta, delta)
        nearest = distance_sq.min(axis=1, keepdims=True)
        near = nearest == 0
        weights = np.divide(nearest, distance_sq, out=np.zeros_like(distance_sq), where=~near)
        weights += near & (distance_sq == 0)
        weights /= weights.sum(axis=1, keepdims=True)
        result[start : start + len(batch)] = batch + weights @ offsets
    return result


def _fixture_object(
    name: str, position: Vec3, half_extents: Vec3, **attributes: object
) -> SceneObjectSpec:
    return SceneObjectSpec.model_validate(
        {
            "object_id": name,
            "label": name,
            "size_m": half_extents,
            "keyframes": [KeyframePose(frame_idx=0, position=position)],
            **attributes,
        }
    )


def _cup_plan() -> CompiledTopologyPlan:
    cup = _fixture_object("cup", (0, 0, 0.066), (0.055, 0.055, 0.065), friction=0.15)
    occupant = _fixture_object("occupant", (0, 0, 0.021), (0.02, 0.02, 0.02), mass_kg=0.08)
    return CompiledTopologyPlan(
        case_token="0029_cup_containment",
        num_frames=24,
        objects=[cup, occupant],
        cavities=[CavitySpec(container_id="cup", occupant_id="occupant")],
        constraints=[
            ConstraintSpec(
                constraint_id="cup_carry",
                kind=ConstraintKind.WELD,
                body_a="cup_carrier",
                body_b="cup",
                is_carrier_weld=True,
            )
        ],
    )


def _release_plan(*, cut: bool) -> CompiledTopologyPlan:
    if cut:
        name, token = "apple_cut", "0000_cut_apple_1"
        left = _fixture_object("apple_left", (-0.0201, 0, 0.24), (0.02, 0.04, 0.04))
        right = _fixture_object("apple_right", (0.0201, 0, 0.24), (0.02, 0.04, 0.04))
        objects = [left, right]
        carrier, payload = left.object_id, right.object_id
    else:
        name, token = "bag_carry", "bag_detach"
        bag = _fixture_object("bag", (0, 0, 0.35), (0.035, 0.045, 0.05))
        objects = [bag]
        carrier, payload = "bag_carrier", bag.object_id
    release = 8
    return CompiledTopologyPlan(
        case_token=token,
        num_frames=24,
        objects=objects,
        constraints=[
            ConstraintSpec(
                constraint_id=name,
                kind=ConstraintKind.WELD,
                body_a=carrier,
                body_b=payload,
                release_frame=release,
                is_carrier_weld=not cut,
            )
        ],
        handover_windows=[
            HandoverWindow(
                window_id=name,
                object_ids=[obj.object_id for obj in objects],
                carrier_id=None if cut else carrier,
                start_frame=release,
                end_frame=release,
                source_mode=LayeredMode.L3_RIGID if cut else LayeredMode.L1_CARRY,
                constraint_to_release=name,
            )
        ],
    )


def _press_plan() -> CompiledTopologyPlan:
    ball = _fixture_object(
        "ball", (0, 0, 0.037), (0.036, 0.036, 0.036), primitive="sphere", mass_kg=0.08
    )
    press = _fixture_object("press", (0, 0, 0.105), (0.07, 0.07, 0.01))
    return CompiledTopologyPlan(
        case_token="0014_press_ball_1",
        num_frames=24,
        objects=[ball],
        carriers=[press],
        flex_cages=[
            FlexCageSpec(
                object_id="ball",
                grid_counts=(3, 3, 3),
                spacing_m=(0.03, 0.03, 0.03),
                radius_m=0.006,
                mass_kg=ball.mass_kg,
                young_modulus=2e4,
                damping=0.015,
            )
        ],
    )


def build_archetype_plan(archetype: str) -> CompiledTopologyPlan:
    """Build one deterministic conformance fixture by name."""
    match archetype:
        case "brick_fall":
            brick = _fixture_object("brick", (0, 0, 0.4), (0.06, 0.04, 0.025))
            return CompiledTopologyPlan(
                case_token="0004_brick_fall_1", num_frames=24, objects=[brick]
            )
        case "cup_containment":
            return _cup_plan()
        case "cut_apple" | "bag_detach":
            return _release_plan(cut=archetype == "cut_apple")
        case "press_ball":
            return _press_plan()
        case "syringe_ood":
            return CompiledTopologyPlan(
                case_token="0039_syringe_draw_eject_cola",
                num_frames=24,
                abstained_ood=True,
                objects=[_fixture_object("syringe", (0, 0, 0.15), (0.02, 0.02, 0.08))],
                verdicts=[
                    PhysicsWorthinessVerdict(
                        object_id="syringe",
                        start_frame=0,
                        end_frame=23,
                        n1_reachable=False,
                        n2_active_dof=False,
                        n3_physical_trigger=False,
                        committed_mode=LayeredMode.L0_OOD,
                        reason="Fluid transfer",
                    )
                ],
            )
        case _:
            raise ValueError(f"Unknown topology archetype {archetype!r}")
