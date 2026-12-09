"""Regression coverage for private MuJoCo lowering and transactional queries."""

from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import trimesh

from real2sim_layered.schemas.ir import (
    AttachmentRegionSpec,
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    HollowShellSpec,
    InterfaceKind,
    MechanicalDomainKind,
    MechanicalDomainSpec,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    PartSpec,
)
from real2sim_layered.schemas.models import KeyframePose
from real2sim_layered.schemas.pipeline import DistanceQuery, DistanceStatus, TimeInterval
from real2sim_layered.sim.backends.mujoco import MuJoCoBackend, MuJoCoSession
from real2sim_layered.sim.cavity import carve_container_mesh_walls
from real2sim_layered.sim.diagnostics import evaluate_mujoco_rollout


def _entity(
    part: PartSpec, position: tuple[float, float, float], *, carrier: bool = False
) -> EntitySpec:
    return EntitySpec(
        entity_id=f"entity_{part.part_id}",
        label=part.label,
        parts=[part],
        is_kinematic_carrier=carrier,
        keyframes=[KeyframePose(frame_idx=0, position=position)],
    )


def _rigid(name: str, position: tuple[float, float, float], *, carrier: bool = False) -> EntitySpec:
    return _entity(
        PartSpec(part_id=name, label=name, size_m=(0.08, 0.08, 0.08)), position, carrier=carrier
    )


def _soft(kind: MechanicalDomainKind = MechanicalDomainKind.SOLID) -> PartSpec:
    return PartSpec(
        part_id="soft",
        label="soft",
        size_m=(0.08, 0.08, 0.08),
        constitutive=ConstitutiveKind.ELASTIC_SOLID
        if kind == MechanicalDomainKind.SOLID
        else ConstitutiveKind.FLEXIBLE_1D_2D,
        mechanical_domain=MechanicalDomainSpec(domain_kind=kind),
    )


def _compile(
    entities: list[EntitySpec], constraints: list[MechanicsConstraintSpec] | None = None
) -> MuJoCoSession:
    return MuJoCoBackend().compile(
        FactorizedSceneIR(
            case_token="repairs",
            num_frames=100,
            fps=100,
            entities=entities,
            constraints=constraints or [],
        )
    )


@pytest.mark.parametrize(
    "kind", [MechanicalDomainKind.SOLID, MechanicalDomainKind.SHELL, MechanicalDomainKind.ROD]
)
def test_mechanical_domain_outer_envelope_and_floor_clearance(kind: MechanicalDomainKind) -> None:
    part = _soft(kind)
    original = part.model_dump()
    session = _compile([_entity(part, (0, 0, 0.04))])
    radius = float(session.model.flex_radius[0])
    assert session.data.flexvert_xpos[:, 2].min() - radius >= -1e-4
    assert np.ptp(session.data.flexvert_xpos[:, 0]) + 2 * radius == pytest.approx(0.08)
    initial = session.read_diagnostics(TimeInterval())
    assert initial.flex_scale_normalized_max_pen < 1e-4
    assert part.model_dump() == original
    assert session.read_diagnostics(20).stable


def test_legacy_extent_sized_grid_compensates_radius() -> None:
    part = _soft()
    part.continuum = ContinuumPartSpec(
        dim=3, grid_counts=(3, 3, 3), spacing_m=(0.04, 0.04, 0.04), radius_m=0.008
    )
    session = _compile([_entity(part, (0, 0, 0.04))])
    assert session.data.flexvert_xpos[:, 2].min() - session.model.flex_radius[0] >= -1e-4


def test_attachment_region_pins_local_vertices_to_target() -> None:
    part = _soft()
    part.attachments = [
        AttachmentRegionSpec(
            anchor_local_m=(-0.0304, -0.0304, -0.0304), radius_m=0.005, target_part_id="carrier"
        )
    ]
    carrier = _rigid("carrier", (-0.2, 0, 0.4), carrier=True)
    carrier.keyframes.append(KeyframePose(frame_idx=20, position=(-0.1, 0, 0.4)))
    session = _compile([carrier, _entity(part, (0, 0, 0.4))])
    flex = ET.fromstring(session.mjcf_xml).find(".//body[@name='carrier__elastic_anchor']/flexcomp")
    assert flex is not None
    pin = flex.find("pin")
    assert pin is not None
    assert pin.attrib["id"] == "0"
    initial = session.data.flexvert_xpos[0].copy()
    anchor = session.model.body("carrier__elastic_anchor").id
    local = initial - session.data.xpos[anchor]
    session.advance_to(0.1)
    assert session.data.flexvert_xpos[0, 0] - initial[0] > 0.04
    np.testing.assert_allclose(
        session.data.flexvert_xpos[0],
        session.data.xpos[anchor] + session.data.xmat[anchor].reshape(3, 3) @ local,
        atol=1e-10,
    )


@pytest.mark.parametrize("open_face", ["+z", "-z"])
def test_tapered_mesh_carves_convex_walls_without_roof(
    tmp_path: Path, open_face: Literal["+z", "-z"]
) -> None:
    mesh = trimesh.creation.revolve(
        np.array([[0, -0.06], [0.04, -0.06], [0.08, 0.06], [0, 0.06]]), sections=16
    )
    if open_face == "-z":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    shell = HollowShellSpec(
        container_part_id="cup",
        occupant_entity_id="entity_ball",
        open_face=open_face,
        outer_half_extents_m=(0.08, 0.08, 0.06),
        wall_thickness_m=0.006,
    )
    walls = carve_container_mesh_walls(mesh, shell)
    assert walls
    assert all(wall.is_convex and wall.is_volume for wall in walls)
    mesh_path = tmp_path / "cup.obj"
    mesh.export(mesh_path)
    cup = PartSpec(
        part_id="cup",
        label="cup",
        mesh_path=mesh_path,
        hollow_shell=shell,
        size_m=(0.16, 0.16, 0.12),
    )
    ball = PartSpec(part_id="ball", label="ball", primitive="sphere", size_m=(0.03, 0.03, 0.03))
    session = _compile([_entity(cup, (0, 0, 0.1), carrier=True), _entity(ball, (0, 0, 0.1))])
    assert session.pair_signed_distance("cup", "ball") > 0.01
    collision = ET.fromstring(session.mjcf_xml).findall(".//body[@name='cup']/geom[@group='3']")
    assert len(collision) == len(walls)
    assert all(geom.attrib["type"] == "mesh" for geom in collision)
    session.advance_to(0.1)
    assert session.data.xpos[session.model.body("ball").id, 2] <= 0.101
    assert session.read_diagnostics(TimeInterval(end_s=0.1)).stable


def test_thin_open_mesh_and_degenerate_mesh_carving() -> None:
    mesh = trimesh.creation.cylinder(radius=0.08, height=0.12, sections=16)
    mesh.update_faces(np.abs(mesh.face_normals[:, 2]) < 0.5)
    shell = HollowShellSpec(
        container_part_id="cup",
        occupant_entity_id="ball",
        open_face="+z",
        outer_half_extents_m=(0.08, 0.08, 0.06),
    )
    assert carve_container_mesh_walls(mesh, shell)
    assert carve_container_mesh_walls(trimesh.Trimesh(), shell) == []


def test_out_of_envelope_surface_has_no_valid_walls() -> None:
    mesh = trimesh.creation.annulus(r_min=0.05625, r_max=0.125, height=0.12, sections=12)
    shell = HollowShellSpec(
        container_part_id="cup",
        occupant_entity_id="ball",
        outer_half_extents_m=(0.06, 0.06, 0.06),
        open_face="-z",
    )
    assert carve_container_mesh_walls(mesh, shell) == []


def test_flex_only_penetration_does_not_contaminate_rigid_channel() -> None:
    session = _compile([_entity(_soft(), (0, 0, 0.035))])
    sample = session.read_diagnostics(TimeInterval())
    assert sample.scale_normalized_max_pen == 0
    assert sample.flex_scale_normalized_max_pen > 0
    diagnostics = evaluate_mujoco_rollout(session.model, session.data, num_steps=1)
    assert diagnostics.scale_normalized_max_pen == 0
    assert diagnostics.flex_scale_normalized_max_pen > 0


def test_candidate_rotation_and_failed_probe_are_transactional() -> None:
    part = PartSpec(part_id="long", label="long", size_m=(0.2, 0.04, 0.04))
    session = _compile([_entity(part, (0, 0, 0.5)), _rigid("other", (0.4, 0, 0.5))])
    snapshot = session.snapshot()
    result = session.probe_distance(
        DistanceQuery(part_a="long", part_b="other", candidate_quat_a=(2**-0.5, 0, 0, 2**-0.5))
    )
    assert result.distance_m == pytest.approx(0.34)
    with pytest.raises(ValueError, match="zero norm"):
        session.probe_distance(
            DistanceQuery(part_a="long", part_b="other", time_s=0.02, candidate_quat_a=(0, 0, 0, 0))
        )
    assert session.time_s == 0
    for name in ("qpos", "qvel", "qacc_warmstart", "warning_number"):
        np.testing.assert_array_equal(session.snapshot().state[name], snapshot.state[name])
    assert session.read_diagnostics(TimeInterval()).num_steps == 1


def test_release_telemetry_and_warning_history_restore() -> None:
    weld = MechanicsConstraintSpec(
        constraint_id="release",
        kind=MechanicsConstraintKind.BILATERAL_COUPLING,
        part_a="carrier",
        part_b="held",
        release_frame=2,
    )
    session = _compile(
        [_rigid("carrier", (0, 0, 0.5), carrier=True), _rigid("held", (0.2, 0, 0.5))], [weld]
    )
    initial = session.snapshot()
    session.advance_to(0.025)
    assert not session.data.eq_active[0]
    diagnostics = session.read_diagnostics(TimeInterval(end_s=0.025))
    assert diagnostics.handover_max_vel_jump_mps > 0
    session.data.warning.number[0] = 3
    session.restore(initial)
    assert session.data.warning.number[0] == 0
    assert session.read_diagnostics(TimeInterval()).handover_max_vel_jump_mps == 0


def test_advance_and_interval_diagnostics_are_timeline_aware_and_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    carrier = _rigid("carrier", (0, 0, 0.5), carrier=True)
    carrier.keyframes.append(KeyframePose(frame_idx=20, position=(0.2, 0, 0.5)))
    session = _compile([carrier])
    result = session.advance_to(0.013)
    assert result.reached_time_s == pytest.approx(0.013, abs=1e-12)
    assert result.steps_taken == 7
    np.testing.assert_allclose(session.data.mocap_pos[0], [0.013, 0, 0.5], atol=1e-8)
    snapshot = session.snapshot()
    state = session.data.qpos.copy(), session.data.qvel.copy(), session.time_s

    def unexpected_step(*_args: object) -> None:
        pytest.fail("Interval diagnostics must not call mj_step")

    with monkeypatch.context() as context:
        context.setattr("real2sim_layered.sim.backends.mujoco.mj_step", unexpected_step)
        diagnostics = session.read_diagnostics(TimeInterval(start_s=0, end_s=0.013))
    np.testing.assert_array_equal(session.data.qpos, state[0])
    np.testing.assert_array_equal(session.data.qvel, state[1])
    assert session.time_s == state[2]
    assert diagnostics.interval_end_s == 0.013
    assert diagnostics.scale_normalized_max_pen == 0
    assert diagnostics.flex_scale_normalized_max_pen == 0
    assert diagnostics.per_entity_max_pen == {"entity_carrier": 0.0}
    assert diagnostics.worst_contact_pair is None
    session.read_diagnostics(5)
    np.testing.assert_allclose(session.data.mocap_pos[0, 0], 0.023, atol=1e-8)
    session.restore(snapshot)
    assert session.read_diagnostics(TimeInterval(end_s=0.013)) == diagnostics
    with pytest.raises(ValueError, match="outside recorded"):
        session.read_diagnostics(TimeInterval(end_s=0.023))


def test_rigid_flex_and_entity_penetration_are_separate() -> None:
    session = _compile([_rigid("rigid", (-0.2, 0, 0.035)), _entity(_soft(), (0.2, 0, 0.035))])
    diagnostics = session.read_diagnostics(TimeInterval())
    assert diagnostics.scale_normalized_max_pen > 0
    assert diagnostics.flex_scale_normalized_max_pen > 0
    assert diagnostics.raw_max_penetration_m == pytest.approx(0.005)
    assert diagnostics.per_entity_max_pen["entity_soft"] > 0
    assert diagnostics.per_entity_max_pen["entity_rigid"] > 0
    assert diagnostics.worst_contact_pair is not None
    standalone = evaluate_mujoco_rollout(session.model, session.data, num_steps=1)
    assert standalone.flex_scale_normalized_max_pen > 0
    assert standalone.per_entity_max_pen["soft"] > 0
    assert standalone.worst_contact_pair is not None


def test_candidate_distance_and_temporal_probe_restore_state() -> None:
    first = _rigid("first", (0, 0, 0.5), carrier=True)
    first.keyframes.append(KeyframePose(frame_idx=20, position=(0.2, 0, 0.5)))
    session = _compile([first, _rigid("second", (0.4, 0, 0.5), carrier=True)])
    original = session.snapshot()
    candidate = session.probe_distance(
        DistanceQuery(part_a="first", part_b="second", candidate_pos_a=(0.1, 0, 0.5))
    )
    assert candidate.status == DistanceStatus.EXACT
    assert candidate.distance_m == pytest.approx(0.22)
    future = session.probe_distance(DistanceQuery(part_a="first", part_b="second", time_s=0.1))
    assert future.distance_m == pytest.approx(0.22)
    assert session.time_s == 0
    for name in ("qpos", "qvel", "mocap_pos", "mocap_quat"):
        np.testing.assert_array_equal(getattr(session.data, name), original.state[name])
    session.advance_to(0.1)
    past = session.probe_distance(DistanceQuery(part_a="first", part_b="second", time_s=0))
    assert past.distance_m == pytest.approx(0.32)
    assert session.time_s == pytest.approx(0.1)


@pytest.mark.parametrize("part_a", ["soft", "missing"])
def test_flex_and_missing_distance_are_unsupported(part_a: str) -> None:
    session = _compile([_entity(_soft(), (0, 0, 0.5)), _rigid("rigid", (0.3, 0, 0.5))])
    result = session.probe_distance(DistanceQuery(part_a=part_a, part_b="rigid"))
    assert result.status == DistanceStatus.UNSUPPORTED
    assert result.distance_m is None


def test_deferred_weld_and_initial_linear_angular_velocity() -> None:
    moving = _rigid("moving", (0, 0, 0.5))
    moving.keyframes = [
        KeyframePose(
            frame_idx=index,
            position=(position, 0, 0.5),
            quat_wxyz=(float(np.cos(index * 0.005)), 0, 0, float(np.sin(index * 0.005))),
        )
        for index, position in enumerate((0, 0.005, 0.505, 0.015, 0.02))
    ]
    weld = MechanicsConstraintSpec(
        constraint_id="deferred",
        kind=MechanicsConstraintKind.BILATERAL_COUPLING,
        part_a="carrier",
        part_b="moving",
        active_from_frame=10,
    )
    session = _compile([_rigid("carrier", (0.3, 0, 0.5), carrier=True), moving], [weld])
    assert not session.data.eq_active[0]
    np.testing.assert_allclose(session.data.qvel[:3], [0.5, 0, 0], atol=1e-10)
    np.testing.assert_allclose(session.data.qvel[3:], [0, 0, 1], atol=1e-10)
    session.advance_to(0.1)
    assert session.data.eq_active[0]
    weld.active_from_frame = 0
    held = _compile([_rigid("carrier", (0.3, 0, 0.5), carrier=True), moving], [weld])
    np.testing.assert_array_equal(held.data.qvel, np.zeros(6))


@pytest.mark.parametrize(
    "kind", [MechanicsConstraintKind.REVOLUTE_JOINT, MechanicsConstraintKind.PRISMATIC_JOINT]
)
def test_joint_material_parameters_survive_lowering(kind: MechanicsConstraintKind) -> None:
    constraint = MechanicsConstraintSpec(
        constraint_id="joint",
        kind=kind,
        part_a="base",
        part_b="child",
        joint_damping=0.7,
        joint_stiffness=2.5,
    )
    session = _compile(
        [_rigid("base", (0, 0, 0.5), carrier=True), _rigid("child", (0.2, 0, 0.5))], [constraint]
    )
    assert session.model.dof_damping[0] == pytest.approx(0.7)
    assert session.model.jnt_stiffness[0] == pytest.approx(2.5)


def test_thin_peel_flexcomp_satisfies_spacing_gt_diameter_and_nullable_hollow_occupant() -> None:
    """Thin 8mm deformable strips compile without MuJoCo spacing errors, and empty cups accept occupant=None."""
    thin_part = PartSpec(
        part_id="peel",
        label="pear peel",
        constitutive=ConstitutiveKind.FLEXIBLE_1D_2D,
        size_m=(0.08, 0.008, 0.006),
        mechanical_domain=MechanicalDomainSpec(
            domain_kind=MechanicalDomainKind.SHELL,
            thickness_m=0.004,
            young_modulus_pa=1.5e4,
        ),
    )
    empty_cup = PartSpec(
        part_id="cup",
        label="empty cup",
        constitutive=ConstitutiveKind.RIGID,
        interface=InterfaceKind.HOLLOW_CAVITY,
        size_m=(0.08, 0.08, 0.10),
        hollow_shell=HollowShellSpec(
            container_part_id="cup",
            occupant_entity_id=None,
            outer_half_extents_m=(0.04, 0.04, 0.05),
            wall_thickness_m=0.006,
            open_face="-z",
        ),
    )
    ir = FactorizedSceneIR(
        case_token="clip_thin_and_empty_cup",
        num_frames=8,
        fps=10.0,
        floor_z_m=0.0,
        entities=[
            EntitySpec(
                entity_id="peel_ent",
                label="peel",
                parts=[thin_part],
                keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.05))],
            ),
            EntitySpec(
                entity_id="cup_ent",
                label="cup",
                parts=[empty_cup],
                keyframes=[KeyframePose(frame_idx=0, position=(0.2, 0.0, 0.05))],
            ),
        ],
    )
    session = MuJoCoBackend().compile(ir)
    assert '<size memory="256M"' in session.mjcf_xml
    res = session.advance_to(0.02)
    assert res.stable
