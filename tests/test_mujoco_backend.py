"""Real MuJoCo L1 mechanics, state transfer and rendering regressions."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Literal
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from real2sim_layered.schemas.ir import (
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    HandoverState,
    HollowShellSpec,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    PartSpec,
)
from real2sim_layered.schemas.models import CameraSpec, KeyframePose, PrimitiveKind
from real2sim_layered.schemas.pipeline import PhysicsBackendProtocol, PhysicsSessionProtocol
from real2sim_layered.sim._mujoco import read_warning_counts
from real2sim_layered.sim.backends import MuJoCoBackend, MuJoCoSession
from real2sim_layered.sim.registry import CapabilityMismatchError


def _entity(
    name: str,
    position: tuple[float, float, float],
    *,
    kinematic: bool = False,
    parts: list[PartSpec] | None = None,
) -> EntitySpec:
    return EntitySpec(
        entity_id=name,
        label=name,
        is_kinematic_carrier=kinematic,
        parts=parts or [PartSpec(part_id=name, label=name)],
        keyframes=[KeyframePose(frame_idx=0, position=position)],
    )


def _constraint(
    name: str, kind: MechanicsConstraintKind, parent: str, child: str
) -> MechanicsConstraintSpec:
    return MechanicsConstraintSpec(constraint_id=name, kind=kind, part_a=parent, part_b=child)


def _scene(
    entities: list[EntitySpec], constraints: list[MechanicsConstraintSpec] | None = None
) -> FactorizedSceneIR:
    return FactorizedSceneIR(
        case_token="mechanics", num_frames=48, entities=entities, constraints=constraints or []
    )


def _compile(
    entities: list[EntitySpec], constraints: list[MechanicsConstraintSpec] | None = None
) -> MuJoCoSession:
    return MuJoCoBackend().compile(_scene(entities, constraints))


def test_backend_protocol_and_exact_capabilities() -> None:
    backend: PhysicsBackendProtocol = MuJoCoBackend()
    capability = backend.capability
    assert capability.backend_id == "mujoco"
    assert capability.supported_constitutive == frozenset(
        {ConstitutiveKind.RIGID, ConstitutiveKind.ELASTIC_SOLID, ConstitutiveKind.FLEXIBLE_1D_2D}
    )
    assert capability.supported_constraints == frozenset(MechanicsConstraintKind)
    assert capability.supports_snapshot_restore
    assert capability.supports_runtime_constraint_toggle
    assert capability.supports_contact_exclusion
    assert capability.supports_state_injection
    assert capability.supports_offscreen_render
    assert not capability.differentiable
    session: PhysicsSessionProtocol = backend.compile(_scene([_entity("body", (0, 0, 1))]))
    assert session.backend_id == "mujoco"


@pytest.mark.parametrize("pins", [[], [0, 1]])
def test_bag_detach_keeps_deforming_strap_attached_without_warnings(pins: list[int]) -> None:
    shell = PartSpec(part_id="shell", label="shell", size_m=(0.12, 0.12, 0.12), mass_kg=0.5)
    strap = PartSpec(
        part_id="strap",
        label="strap",
        constitutive=ConstitutiveKind.FLEXIBLE_1D_2D,
        local_offset_m=(0.12, 0, 0.08),
        mass_kg=0.02,
        continuum=ContinuumPartSpec(
            dim=1,
            grid_counts=(7, 1, 1),
            spacing_m=(0.03, 0.03, 0.03),
            radius_m=0.004,
            pinned_vertex_ids=pins,
        ),
    )
    session = _compile(
        [
            _entity("carrier", (0, 0, 1), kinematic=True),
            _entity("bag", (0.2, 0, 1), parts=[shell, strap]),
        ],
        [
            _constraint("couple", MechanicsConstraintKind.BILATERAL_COUPLING, "carrier", "shell"),
            _constraint("attach", MechanicsConstraintKind.BOUNDARY_ATTACHMENT, "shell", "strap"),
        ],
    )
    tree = ET.fromstring(session.mjcf_xml)
    flex = tree.find(".//body[@name='shell']/flexcomp[@name='strap']")
    assert flex is not None
    assert flex.find("pin") is not None
    shell_id = session.model.body("shell").id
    initial_relative = session.data.flexvert_xpos.copy() - session.data.xpos[shell_id]
    session.step(100)
    attached_height = session.data.xpos[shell_id, 2]
    assert abs(attached_height - 1) < 0.015
    deformed = session.data.flexvert_xpos.copy() - session.data.xpos[shell_id]
    assert np.max(np.linalg.norm(deformed - initial_relative, axis=1)) > 0.01
    session.set_constraint_active("couple", False)
    session.step(150)
    assert session.data.xpos[shell_id, 2] < attached_height - 0.25
    relative = session.data.flexvert_xpos - session.data.xpos[shell_id]
    assert np.max(np.linalg.norm(relative, axis=1)) < 0.35
    rotation = session.data.xmat[shell_id].reshape(3, 3)
    assert np.max(np.linalg.norm(relative @ rotation - deformed, axis=1)) > 0.001
    for vertex in pins or [0]:
        np.testing.assert_allclose(relative[vertex] @ rotation, initial_relative[vertex], atol=1e-9)
    assert not read_warning_counts(session.data)


def test_hollow_shell_collider_occupant_fits_and_follows_lift_and_push() -> None:
    shell = PartSpec(
        part_id="container",
        label="container",
        hollow_shell=HollowShellSpec(
            container_part_id="container",
            occupant_entity_id="occupant",
            open_face="+z",
            outer_half_extents_m=(0.1, 0.1, 0.1),
            wall_thickness_m=0.008,
        ),
    )
    session = _compile(
        [
            _entity("container", (0, 0, 0.3), kinematic=True, parts=[shell]),
            _entity("occupant", (0, 0, 0.27)),
        ],
        [
            _constraint(
                "cavity", MechanicsConstraintKind.HOLLOW_SHELL_COLLIDER, "container", "occupant"
            )
        ],
    )
    assert session.model.body_geomnum[session.model.body("container").id] == 5
    assert session.pair_signed_distance("container", "occupant") > 0
    session.step(200)
    occupant_id = session.model.body("occupant").id
    start = session.data.xpos[occupant_id].copy()
    for _ in range(150):
        session.data.mocap_pos[0] += (0.001, 0, 0.0005)
        session.step()
    final = session.data.xpos[occupant_id]
    assert final[0] > start[0] + 0.06
    assert final[2] > start[2] + 0.04
    assert np.linalg.norm(session.data.qvel) < 5
    assert not read_warning_counts(session.data)


def test_cohesive_release_collision_exclusion_and_signed_distance() -> None:
    session = _compile(
        [_entity("parent", (0, 0, 1), kinematic=True), _entity("child", (0.02, 0, 1))],
        [
            _constraint("adhesion", MechanicsConstraintKind.COHESIVE_INTERFACE, "parent", "child"),
            _constraint(
                "exclude", MechanicsConstraintKind.PAIRWISE_CONTACT_EXCLUSION, "parent", "child"
            ),
        ],
    )
    assert session.pair_signed_distance("parent", "child") < -0.03
    assert session.data.ncon == 0
    session.step(30)
    assert abs(session.data.xpos[session.model.body("child").id, 2] - 1) < 0.01
    session.set_constraint_active("adhesion", False)
    session.step(100)
    assert session.pair_signed_distance("parent", "child") > 0.1
    session.inject_state(HandoverState(entity_id="child", position_m=(0.02, 0, 1)))
    assert session.data.ncon == 0
    session.set_constraint_active("exclude", False)
    assert session.data.ncon > 0
    session.set_pair_collision("child", "parent", False)
    assert session.data.ncon == 0


def test_contact_filter_is_scoped_to_individual_sessions() -> None:
    entities = [_entity("parent", (0, 0, 1), kinematic=True), _entity("child", (0.02, 0, 1))]
    muted, normal = _compile(entities), _compile(entities)
    muted.set_pair_collision("parent", "child", False)
    muted.step()
    normal.step()
    assert muted.data.ncon == 0
    assert normal.data.ncon > 0


def test_state_injection_changes_position_velocity_and_subsequent_trajectory() -> None:
    session = _compile([_entity("object", (0, 0, 1))])
    initial = session.snapshot()
    session.step(50)
    baseline = session.data.qpos.copy()
    session.restore(initial)
    session.inject_state(
        HandoverState(
            entity_id="object",
            position_m=(0.3, 0, 1.5),
            quat_wxyz=(0.5, 0.5, 0.5, 0.5),
            linear_vel_mps=(1, 0, 0),
            angular_vel_rps=(0, 0, 0.5),
        )
    )
    np.testing.assert_allclose(session.data.qpos, [0.3, 0, 1.5, 0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(session.data.qvel, [1, 0, 0, 0, 0, 0.5])
    np.testing.assert_allclose(session.data.xpos[session.model.body("object").id], [0.3, 0, 1.5])
    session.step(50)
    assert session.data.qpos[0] == pytest.approx(0.4, abs=1e-6)
    assert session.data.qpos[2] > baseline[2] + 0.49
    assert session.data.qvel[0] == pytest.approx(1)


def test_snapshot_restore_replays_bit_identical_state_and_muted_pairs() -> None:
    session = _compile(
        [_entity("parent", (0, 0, 1), kinematic=True), _entity("child", (0.02, 0, 1))],
        [_constraint("weld", MechanicsConstraintKind.BILATERAL_COUPLING, "parent", "child")],
    )
    session.set_pair_collision("parent", "child", False)
    session.step(10)
    checkpoint = session.snapshot()
    session.set_constraint_active("weld", False)
    session.step(60)
    positions, velocities = session.data.qpos.copy(), session.data.qvel.copy()
    session.set_pair_collision("parent", "child", True)
    session.restore(checkpoint)
    np.testing.assert_array_equal(session.data.qpos, checkpoint.state["qpos"])
    np.testing.assert_array_equal(session.data.qvel, checkpoint.state["qvel"])
    assert session.data.eq_active[0]
    assert session.data.ncon == 0
    session.set_constraint_active("weld", False)
    session.step(60)
    np.testing.assert_array_equal(session.data.qpos, positions)
    np.testing.assert_array_equal(session.data.qvel, velocities)


@pytest.mark.parametrize(
    "kind", [ConstitutiveKind.FLUID_OR_MULTIPHYSICS, ConstitutiveKind.PLASTIC_OR_FRACTURE]
)
def test_unsupported_constitutive_fails_closed(kind: ConstitutiveKind) -> None:
    with pytest.raises(CapabilityMismatchError) as error:
        _compile(
            [
                _entity(
                    "unsupported",
                    (0, 0, 1),
                    parts=[PartSpec(part_id="part", label="part", constitutive=kind)],
                )
            ]
        )
    assert error.value.missing_constitutive == frozenset({kind})


@pytest.mark.parametrize(
    ("kind", "dimension"),
    [(ConstitutiveKind.ELASTIC_SOLID, 3), (ConstitutiveKind.FLEXIBLE_1D_2D, 2)],
)
def test_continuum_grid_lowers_and_deforms_stably(
    kind: ConstitutiveKind, dimension: Literal[1, 2, 3]
) -> None:
    part = PartSpec(
        part_id="flex",
        label="flex",
        constitutive=kind,
        continuum=ContinuumPartSpec(dim=dimension, pinned_vertex_ids=[0], damping=0.1),
    )
    session = _compile([_entity("flex", (0, 0, 0.5), parts=[part])])
    initial = session.data.flexvert_xpos.copy()
    diagnostics = session.read_diagnostics(100)
    assert session.model.nflex == 1
    assert diagnostics.backend_id == "mujoco"
    assert diagnostics.stable
    assert not diagnostics.warning_flags
    assert np.max(np.abs(session.data.flexvert_xpos - initial)) > 0.005


@pytest.mark.parametrize(
    ("kind", "joint_type"),
    [
        (MechanicsConstraintKind.REVOLUTE_JOINT, "hinge"),
        (MechanicsConstraintKind.PRISMATIC_JOINT, "slide"),
    ],
)
def test_joint_child_is_nested_with_axis_and_limits(
    kind: MechanicsConstraintKind, joint_type: str
) -> None:
    constraint = _constraint("joint", kind, "parent", "child")
    constraint.axis = (0, 0, 1)
    constraint.range_rad_or_m = (-0.1, 0.1)
    session = _compile(
        [_entity("parent", (0, 0, 1), kinematic=True), _entity("child", (0.2, 0, 1))], [constraint]
    )
    tree = ET.fromstring(session.mjcf_xml)
    joint = tree.find(".//body[@name='parent']/body[@name='child']/joint")
    assert joint is not None
    assert joint.get("type") == joint_type
    np.testing.assert_allclose(session.model.jnt_axis[0], [0, 0, 1])
    np.testing.assert_allclose(session.model.jnt_range[0], [-0.1, 0.1])
    session.step(200)
    assert abs(session.data.qpos[0]) < 0.12
    assert not read_warning_counts(session.data)


def test_rotated_part_offsets_and_joint_relative_pose() -> None:
    entity = _entity(
        "rotated",
        (1, 2, 3),
        parts=[PartSpec(part_id="part", label="part", local_offset_m=(0.2, 0, 0))],
    )
    entity.keyframes[0].quat_wxyz = (np.sqrt(0.5), 0, 0, np.sqrt(0.5))
    session = _compile([entity])
    np.testing.assert_allclose(session.data.xpos[session.model.body("part").id], [1, 2.2, 3])


@pytest.mark.parametrize("primitive", ["box", "sphere", "cylinder", "capsule"])
def test_rigid_primitives_preserve_mass_and_roll_out(primitive: PrimitiveKind) -> None:
    part = PartSpec(part_id="body", label="body", primitive=primitive, mass_kg=0.7)
    session = _compile([_entity("body", (0, 0, 0.4), parts=[part])])
    assert session.model.body_mass[session.model.body("body").id] == pytest.approx(0.7)
    diagnostics = session.read_diagnostics(300)
    assert diagnostics.stable
    assert not diagnostics.warning_flags
    assert session.data.xpos[session.model.body("body").id, 2] < 0.1


def test_signed_distance_is_not_capped_at_one_meter() -> None:
    session = _compile([_entity("near", (0, 0, 1)), _entity("far", (3, 0, 1))])
    assert session.pair_signed_distance("near", "far") == pytest.approx(2.94)


def test_mixed_elastic_solid_and_flexible_sheet_share_a_stable_solver() -> None:
    elastic = PartSpec(
        part_id="solid",
        label="solid",
        constitutive=ConstitutiveKind.ELASTIC_SOLID,
        continuum=ContinuumPartSpec(dim=3, pinned_vertex_ids=[0]),
    )
    sheet = PartSpec(
        part_id="sheet",
        label="sheet",
        constitutive=ConstitutiveKind.FLEXIBLE_1D_2D,
        continuum=ContinuumPartSpec(dim=2, pinned_vertex_ids=[0]),
    )
    session = _compile(
        [
            _entity("solid", (0, 0, 0.6), parts=[elastic]),
            _entity("sheet", (0.5, 0, 0.6), parts=[sheet]),
        ]
    )
    session.step(50)
    checkpoint = session.snapshot()
    session.step(50)
    position, velocity = session.data.qpos.copy(), session.data.qvel.copy()
    assert not read_warning_counts(session.data)
    session.restore(checkpoint)
    session.step(50)
    np.testing.assert_array_equal(session.data.qpos, position)
    np.testing.assert_array_equal(session.data.qvel, velocity)


def test_injection_finds_entity_primary_freejoint_not_first_scene_joint() -> None:
    session = _compile([_entity("other", (-1, 0, 1)), _entity("target", (1, 0, 1))])
    other_before = session.data.qpos[:7].copy()
    session.inject_state(
        HandoverState(entity_id="target", position_m=(2, 3, 4), linear_vel_mps=(2, 0, 0))
    )
    np.testing.assert_array_equal(session.data.qpos[:7], other_before)
    np.testing.assert_allclose(session.data.qpos[7:10], [2, 3, 4])
    np.testing.assert_allclose(session.data.qvel[6:9], [2, 0, 0])


def test_handover_pose_is_written_at_the_primary_freejoint_origin() -> None:
    part = PartSpec(part_id="offset", label="offset", local_offset_m=(0.2, 0, 0))
    session = _compile([_entity("entity", (0, 0, 1), parts=[part])])
    np.testing.assert_allclose(session.data.qpos[:3], [0.2, 0, 1])
    session.inject_state(HandoverState(entity_id="entity", position_m=(1, 2, 3)))
    np.testing.assert_allclose(session.data.qpos[:3], [1, 2, 3])


def test_compiled_session_owns_its_constraint_configuration() -> None:
    constraint = _constraint(
        "coupling", MechanicsConstraintKind.BILATERAL_COUPLING, "parent", "child"
    )
    ir = _scene(
        [_entity("parent", (0, 0, 1), kinematic=True), _entity("child", (0.2, 0, 1))], [constraint]
    )
    session = MuJoCoBackend().compile(ir)
    ir.constraints[0].kind = MechanicsConstraintKind.PRISMATIC_JOINT
    ir.entities[1].entity_id = "renamed"
    session.set_constraint_active("coupling", False)
    assert not session.data.eq_active[0]
    session.inject_state(HandoverState(entity_id="child", position_m=(0.2, 0, 1)))


def test_snapshot_restores_external_force_inputs_before_replaying() -> None:
    session = _compile([_entity("body", (0, 0, 1))])
    body_id = session.model.body("body").id
    session.data.xfrc_applied[body_id, 0] = 0.5
    session.data.qfrc_applied[1] = 0.2
    checkpoint = session.snapshot()
    session.step(20)
    position, velocity = session.data.qpos.copy(), session.data.qvel.copy()
    session.data.xfrc_applied[body_id, 0] = 10
    session.data.qfrc_applied[1] = -5
    session.step(20)
    session.restore(checkpoint)
    assert session.data.xfrc_applied[body_id, 0] == 0.5
    assert session.data.qfrc_applied[1] == 0.2
    session.step(20)
    np.testing.assert_array_equal(session.data.qpos, position)
    np.testing.assert_array_equal(session.data.qvel, velocity)


def test_render_failure_restores_simulation_state() -> None:
    session = _compile([_entity("body", (0, 0, 1))])
    checkpoint = session.snapshot()
    camera = CameraSpec(name="degenerate", position=(1, 1, 1), target=(1, 1, 1))
    with pytest.raises(ValueError, match="nondegenerate"):
        session.render_views([camera], [4])
    np.testing.assert_array_equal(session.data.qpos, checkpoint.state["qpos"])
    np.testing.assert_array_equal(session.data.qvel, checkpoint.state["qvel"])
    assert session.data.time == 0


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_continuum_pin_indices_are_validated(dimension: Literal[1, 2, 3]) -> None:
    kind = ConstitutiveKind.ELASTIC_SOLID if dimension == 3 else ConstitutiveKind.FLEXIBLE_1D_2D
    part = PartSpec(
        part_id="bad",
        label="bad",
        constitutive=kind,
        continuum=ContinuumPartSpec(dim=dimension, pinned_vertex_ids=[1000]),
    )
    with pytest.raises(ValueError, match="Pin outside"):
        _compile([_entity("bad", (0, 0, 1), parts=[part])])


def test_invalid_runtime_requests_fail_explicitly() -> None:
    session = _compile([_entity("parent", (0, 0, 1), kinematic=True), _entity("child", (1, 0, 1))])
    with pytest.raises(ValueError, match="Unknown constraint"):
        session.set_constraint_active("missing", False)
    with pytest.raises(ValueError, match="rigid part"):
        session.pair_signed_distance("missing", "child")
    with pytest.raises(ValueError, match="no primary freejoint"):
        session.inject_state(HandoverState(entity_id="parent", position_m=(0, 0, 1)))
    with pytest.raises(ValueError, match="Unknown entity"):
        session.inject_state(HandoverState(entity_id="missing", position_m=(0, 0, 1)))
    with pytest.raises(ValueError, match="nonnegative"):
        session.step(-1)
    with pytest.raises(ValueError, match="this session"):
        session.restore(_compile([_entity("other", (0, 0, 1))]).snapshot())


def test_duplicate_unknown_and_cyclic_part_graphs_fail_closed() -> None:
    with pytest.raises(ValueError, match="unique"):
        _compile([_entity("part", (0, 0, 1)), _entity("part", (1, 0, 1))])
    with pytest.raises(ValueError, match="Unknown constraint endpoint"):
        _compile(
            [_entity("part", (0, 0, 1))],
            [_constraint("bad", MechanicsConstraintKind.BILATERAL_COUPLING, "part", "missing")],
        )
    with pytest.raises(ValueError, match="cycle"):
        _compile(
            [_entity("first", (0, 0, 1)), _entity("second", (1, 0, 1))],
            [
                _constraint("forward", MechanicsConstraintKind.REVOLUTE_JOINT, "first", "second"),
                _constraint("backward", MechanicsConstraintKind.REVOLUTE_JOINT, "second", "first"),
            ],
        )


def test_render_rejects_past_frames_and_duplicate_camera_names() -> None:
    session = _compile([_entity("body", (0, 0, 1))])
    camera = CameraSpec(name="view", position=(1, 1, 1))
    with pytest.raises(ValueError, match="unique"):
        session.render_views([camera, camera], [0])
    session.step()
    with pytest.raises(ValueError, match="preceding"):
        session.render_views([camera], [0])


def test_offscreen_render_real_rgba_views_and_restores_state() -> None:
    program = """
import numpy as np
from real2sim_layered.schemas.ir import EntitySpec, FactorizedSceneIR, PartSpec
from real2sim_layered.schemas.models import CameraSpec, KeyframePose
from real2sim_layered.sim.backends import MuJoCoBackend
ir = FactorizedSceneIR(case_token="render", num_frames=10, entities=[
    EntitySpec(entity_id="body", label="body", parts=[PartSpec(part_id="body", label="body", size_m=(0.3, 0.3, 0.3))],
        keyframes=[KeyframePose(frame_idx=0, position=(0, 0, 0.5))])])
session = MuJoCoBackend().compile(ir)
checkpoint = session.snapshot()
cameras = [CameraSpec(name="front", position=(1, 0, 0.7), target=(0, 0, 0.4), width=64, height=48),
           CameraSpec(name="side", position=(0, 1, 0.7), target=(0, 0, 0.4), width=80, height=64)]
frames = session.render_views(cameras, [2, 0, 2])
for camera in cameras:
    assert len(frames[camera.name]) == 3
    image = frames[camera.name][0]
    assert image.shape == (camera.height, camera.width, 4)
    assert image.dtype == np.float32
    assert np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1
    assert image[:, :, :3].std() > 0.01
    assert not np.array_equal(image, frames[camera.name][1])
    np.testing.assert_array_equal(image, frames[camera.name][2])
np.testing.assert_array_equal(session.data.qpos, checkpoint.state["qpos"])
np.testing.assert_array_equal(session.data.qvel, checkpoint.state["qvel"])
assert session.data.time == checkpoint.state["time"]
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "MUJOCO_GL": "egl"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
