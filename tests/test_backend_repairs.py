"""Regression coverage for private MuJoCo lowering and transactional queries."""

import time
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
from real2sim_layered.schemas.models import KeyframePose, SupportState
from real2sim_layered.schemas.pipeline import DistanceQuery, DistanceStatus, TimeInterval
from real2sim_layered.sim.backends.mujoco import MuJoCoBackend, MuJoCoSession
from real2sim_layered.sim.cavity import carve_container_mesh_walls, clear_cavity_cache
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


def _make_high_poly_cup_mesh() -> trimesh.Trimesh:
    height = 0.12
    thickness = 0.008
    z_bot, z_top = -0.5 * height, 0.5 * height
    z_inner_bot = z_bot + thickness
    r_base_out, r_open_out = 0.045, 0.070
    r_base_in, r_open_in = r_base_out - thickness, r_open_out - thickness

    def _lerp(p0: tuple[float, float], p1: tuple[float, float], n: int) -> np.ndarray:
        t = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)[1:]
        return np.column_stack((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))

    profile = np.vstack(
        (
            np.array([[0.0, z_bot]], dtype=np.float64),
            _lerp((0.0, z_bot), (r_base_out, z_bot), 4),
            _lerp((r_base_out, z_bot), (r_open_out, z_top), 40),
            _lerp((r_open_out, z_top), (r_open_in, z_top), 2),
            _lerp((r_open_in, z_top), (r_base_in, z_inner_bot), 40),
            _lerp((r_base_in, z_inner_bot), (0.0, z_inner_bot), 4),
        )
    )
    return trimesh.creation.revolve(profile, sections=115)


def test_high_poly_hollow_cup_bounded_walls_volume_mass_and_fast_recompile(tmp_path: Path) -> None:
    clear_cavity_cache()
    cup_mesh = _make_high_poly_cup_mesh()
    assert 18_000 <= len(cup_mesh.faces) <= 25_000
    cup_path = tmp_path / "high_poly_cup.obj"
    cup_mesh.export(cup_path)

    shell = HollowShellSpec(
        container_part_id="cup",
        occupant_entity_id="entity_ball",
        open_face="+z",
        outer_half_extents_m=(0.075, 0.075, 0.065),
        wall_thickness_m=0.008,
    )
    cup = PartSpec(
        part_id="cup",
        label="cup",
        mesh_path=cup_path,
        hollow_shell=shell,
        mass_kg=0.6,
        size_m=(0.15, 0.15, 0.13),
    )
    ball = PartSpec(part_id="ball", label="ball", primitive="sphere", size_m=(0.03, 0.03, 0.03))
    entities = [_entity(cup, (0.0, 0.0, 0.15)), _entity(ball, (0.0, 0.0, 0.15))]

    t0 = time.perf_counter()
    session_first = _compile(entities)
    first_s = time.perf_counter() - t0

    collision = ET.fromstring(session_first.mjcf_xml).findall(
        ".//body[@name='cup']/geom[@group='3']"
    )
    assert 4 <= len(collision) <= 48
    assert all(geom.attrib["type"] == "mesh" for geom in collision)
    wall_masses = [float(geom.attrib["mass"]) for geom in collision]
    assert sum(wall_masses) == pytest.approx(cup.mass_kg, rel=1e-6)
    assert max(wall_masses) > min(wall_masses)

    cup_body_id = session_first.model.body("cup").id
    assert float(session_first.model.body_mass[cup_body_id]) == pytest.approx(cup.mass_kg, rel=1e-5)
    local_com = np.asarray(session_first.model.body_ipos[cup_body_id], dtype=float)
    assert abs(float(local_com[0])) < 2e-3
    assert abs(float(local_com[1])) < 2e-3
    assert session_first.pair_signed_distance("cup", "ball") > 0.01

    t1 = time.perf_counter()
    session_second = _compile(entities)
    second_s = time.perf_counter() - t1
    assert second_s < first_s
    assert second_s < 0.25
    assert session_second.mjcf_xml == session_first.mjcf_xml

    # Out-of-envelope mesh must fall back cleanly to the 5 open box walls (never solid/unbounded).
    bad_mesh = trimesh.creation.annulus(r_min=0.05625, r_max=0.125, height=0.12, sections=12)
    bad_path = tmp_path / "out_of_envelope_cup.obj"
    bad_mesh.export(bad_path)
    bad_shell = HollowShellSpec(
        container_part_id="bad_cup",
        occupant_entity_id=None,
        open_face="-z",
        outer_half_extents_m=(0.06, 0.06, 0.06),
        wall_thickness_m=0.008,
    )
    bad_cup = PartSpec(
        part_id="bad_cup",
        label="bad_cup",
        mesh_path=bad_path,
        hollow_shell=bad_shell,
        mass_kg=0.5,
        size_m=(0.12, 0.12, 0.12),
    )
    fallback_session = _compile([_entity(bad_cup, (0.0, 0.0, 0.1))])
    fallback_geoms = ET.fromstring(fallback_session.mjcf_xml).findall(
        ".//body[@name='bad_cup']/geom[@group='3']"
    )
    assert len(fallback_geoms) == 5
    assert all(geom.attrib["type"] == "box" for geom in fallback_geoms)


def test_per_entity_diagnostics_isolate_floating_and_penetration_across_entities() -> None:
    grounded = EntitySpec(
        entity_id="entity_a",
        label="grounded_box",
        support_state=SupportState.OBSERVED,
        parts=[PartSpec(part_id="box_a", label="box_a", size_m=(0.08, 0.08, 0.08))],
        keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.04))],
    )
    floating = EntitySpec(
        entity_id="entity_b",
        label="floating_box",
        support_state=SupportState.DISPROVED,
        parts=[PartSpec(part_id="box_b", label="box_b", size_m=(0.08, 0.08, 0.08))],
        keyframes=[KeyframePose(frame_idx=0, position=(0.4, 0.0, 0.50))],
    )
    penetrating = EntitySpec(
        entity_id="entity_c",
        label="penetrating_box",
        support_state=SupportState.UNKNOWN,
        parts=[PartSpec(part_id="box_c", label="box_c", size_m=(0.08, 0.08, 0.08))],
        keyframes=[KeyframePose(frame_idx=0, position=(-0.4, 0.0, 0.02))],
    )
    session = _compile([grounded, floating, penetrating])
    initial = session.read_diagnostics(TimeInterval())
    assert initial.execution_stage == "candidate_rollout"
    assert initial.fatal_error is False
    assert initial.per_entity_diagnostics["entity_a"].floating_ratio == 0.0
    assert initial.per_entity_diagnostics["entity_a"].max_pen_norm == 0.0
    assert initial.per_entity_diagnostics["entity_a"].support_state == SupportState.OBSERVED
    assert initial.per_entity_diagnostics["entity_b"].floating_ratio == 1.0
    assert initial.per_entity_diagnostics["entity_b"].max_pen_norm == 0.0
    assert initial.per_entity_diagnostics["entity_b"].support_state == SupportState.DISPROVED
    assert initial.per_entity_diagnostics["entity_c"].max_pen_norm > 0.1
    assert initial.per_entity_diagnostics["entity_c"].support_state == SupportState.UNKNOWN

    session.advance_to(0.04)
    rollout = session.read_diagnostics(TimeInterval(start_s=0.0, end_s=0.04))
    assert rollout.floating_ratio == 0.0
    assert rollout.per_entity_floating_ratio["entity_a"] == 0.0
    # Once gravity accelerates entity_b past 0.05 m/s, ballistic free-fall is no longer hovering.
    assert 0.0 < rollout.per_entity_floating_ratio["entity_b"] < 0.35
    assert rollout.per_entity_diagnostics["entity_a"].floating_ratio == 0.0
    assert rollout.per_entity_diagnostics["entity_b"].floating_ratio == pytest.approx(
        rollout.per_entity_floating_ratio["entity_b"]
    )
    assert rollout.per_entity_diagnostics["entity_a"].max_pen_norm < 1e-3
    assert rollout.per_entity_diagnostics["entity_c"].max_pen_norm > 0.1

    # Rigid and flex penetration stay separated in EntityLocalDiagnostics.
    mixed = _compile([_rigid("rigid", (-0.2, 0, 0.035)), _entity(_soft(), (0.2, 0, 0.035))])
    mixed_diag = mixed.read_diagnostics(TimeInterval())
    assert mixed_diag.per_entity_diagnostics["entity_soft"].max_pen_norm == 0.0
    assert mixed_diag.per_entity_diagnostics["entity_soft"].flex_max_pen_norm > 0.0
    assert mixed_diag.per_entity_diagnostics["entity_rigid"].max_pen_norm > 0.0
    assert mixed_diag.per_entity_diagnostics["entity_rigid"].flex_max_pen_norm == 0.0


def test_unobserved_entity_reports_none_errors_never_zero() -> None:
    unobserved = EntitySpec(
        entity_id="entity_no_obs",
        label="no_obs",
        parts=[PartSpec(part_id="no_obs", label="no_obs", size_m=(0.08, 0.08, 0.08))],
        keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.04))],
    )
    session = _compile([unobserved])
    session.advance_to(0.05)
    diag = session.read_diagnostics(TimeInterval(start_s=0.0, end_s=0.05))
    local = diag.per_entity_diagnostics["entity_no_obs"]
    assert local.observed_samples == 0
    assert local.pos_err_norm is None
    assert local.rot_err_rad is None
    assert diag.per_entity_obs_samples["entity_no_obs"] == 0
    assert "entity_no_obs" not in diag.per_entity_traj_err_norm
    assert "entity_no_obs" not in diag.per_entity_rot_err_rad


def test_rotation_error_reports_geodesic_rad_at_same_position() -> None:
    half_sqrt2 = float(np.sqrt(0.5))
    rotated_obs = EntitySpec(
        entity_id="entity_rot",
        label="rotated_cube",
        parts=[PartSpec(part_id="rot_cube", label="rot_cube", size_m=(0.08, 0.08, 0.08))],
        keyframes=[
            KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.04), quat_wxyz=(1.0, 0.0, 0.0, 0.0)),
            KeyframePose(frame_idx=1, position=(0.0, 0.0, 0.04), quat_wxyz=(1.0, 0.0, 0.0, 0.0)),
            KeyframePose(frame_idx=2, position=(0.0, 0.0, 0.04), quat_wxyz=(1.0, 0.0, 0.0, 0.0)),
            KeyframePose(
                frame_idx=10,
                position=(0.0, 0.0, 0.04),
                quat_wxyz=(half_sqrt2, 0.0, 0.0, half_sqrt2),
            ),
        ],
    )
    session = _compile([rotated_obs])
    session.advance_to(0.12)

    # Window around frame 10 (t = 0.10 s) isolates the 90-degree Z rotation discrepancy.
    at_rot = session.read_diagnostics(TimeInterval(start_s=0.09, end_s=0.11))
    local_at_rot = at_rot.per_entity_diagnostics["entity_rot"]
    assert local_at_rot.observed_samples == 1
    assert local_at_rot.pos_err_norm is not None
    assert local_at_rot.pos_err_norm < 0.05
    assert at_rot.per_entity_rot_err_rad["entity_rot"] > 0.5
    assert at_rot.per_entity_rot_err_rad["entity_rot"] == pytest.approx(np.pi / 2, abs=0.05)
    assert local_at_rot.rot_err_rad is not None
    assert local_at_rot.rot_err_rad > 0.5
    assert local_at_rot.rot_err_rad == pytest.approx(np.pi / 2, abs=0.05)

    # Full interval aggregates all 3 observed keyframes (frames 1, 2, 10).
    full = session.read_diagnostics(TimeInterval(start_s=0.0, end_s=0.12))
    local_full = full.per_entity_diagnostics["entity_rot"]
    assert local_full.observed_samples == 3
    assert full.per_entity_obs_samples["entity_rot"] == 3
    assert full.per_entity_rot_err_rad["entity_rot"] > 0.5
    assert local_full.rot_err_rad == pytest.approx(np.pi / 6, abs=0.05)


def test_kinematic_probe_distance_long_horizon_is_exact_and_fast() -> None:
    """Purely kinematic probe_distance at t=12s must evaluate directly without stepping 6000 steps."""
    import time

    from real2sim_layered.schemas import DistanceQuery, DistanceStatus

    a = EntitySpec(
        entity_id="kin_a",
        label="kin_a",
        is_kinematic_carrier=True,
        parts=[PartSpec(part_id="part_a", label="part_a", size_m=(0.08, 0.08, 0.08))],
        keyframes=[
            KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.2)),
            KeyframePose(frame_idx=120, position=(0.20, 0.0, 0.2)),
        ],
    )
    b = EntitySpec(
        entity_id="kin_b",
        label="kin_b",
        is_kinematic_carrier=True,
        parts=[PartSpec(part_id="part_b", label="part_b", size_m=(0.08, 0.08, 0.08))],
        keyframes=[
            KeyframePose(frame_idx=0, position=(0.50, 0.0, 0.2)),
            KeyframePose(frame_idx=120, position=(0.50, 0.0, 0.2)),
        ],
    )
    ir = FactorizedSceneIR(case_token="kin_probe", num_frames=121, fps=10.0, entities=[a, b])
    session = MuJoCoBackend().compile(ir)
    t0 = time.perf_counter()
    res = session.probe_distance(DistanceQuery(part_a="part_a", part_b="part_b", time_s=12.0))
    dt = time.perf_counter() - t0
    assert res.status == DistanceStatus.EXACT
    assert res.distance_m == pytest.approx(0.22, abs=1e-3)
    assert dt < 0.05
    assert session.time_s == pytest.approx(0.0)


def test_long_horizon_rollout_telemetry_is_fast() -> None:
    """5,000-step rollout (10.0s) across 6 rigid entities must stay fast with complete telemetry."""
    entities = [
        EntitySpec(
            entity_id=f"entity_rigid_{idx}",
            label=f"rigid_{idx}",
            support_state=SupportState.OBSERVED if idx % 2 == 0 else SupportState.UNKNOWN,
            parts=[
                PartSpec(
                    part_id=f"part_rigid_{idx}",
                    label=f"rigid_{idx}",
                    size_m=(0.08, 0.08, 0.08),
                )
            ],
            keyframes=[
                KeyframePose(frame_idx=0, position=(idx * 0.25, 0.0, 0.04 + 0.02 * (idx % 2))),
                KeyframePose(frame_idx=50, position=(idx * 0.25, 0.0, 0.04)),
                KeyframePose(frame_idx=100, position=(idx * 0.25, 0.0, 0.04)),
            ],
        )
        for idx in range(6)
    ]
    ir = FactorizedSceneIR(
        case_token="long_horizon_perf",
        num_frames=101,
        fps=10.0,
        entities=entities,
    )
    session = MuJoCoBackend().compile(ir)
    t0 = time.perf_counter()
    result = session.advance_to(10.0)
    diagnostics = session.read_diagnostics(TimeInterval(start_s=0.0, end_s=10.0))
    elapsed_s = time.perf_counter() - t0

    assert result.stable
    assert result.steps_taken >= 5000
    assert elapsed_s < 5.0, f"5,000-step rollout + diagnostics took {elapsed_s:.3f}s (>= 5.0s)"
    assert diagnostics.stable
    assert not diagnostics.fatal_error
    assert diagnostics.num_steps >= 5000
    assert len(diagnostics.per_entity_diagnostics) == 6
    for idx, entity in enumerate(entities):
        eid = entity.entity_id
        assert eid in diagnostics.per_entity_max_pen
        assert eid in diagnostics.per_entity_floating_ratio
        local = diagnostics.per_entity_diagnostics[eid]
        assert local.max_pen_norm >= 0.0
        assert local.flex_max_pen_norm == 0.0
        assert 0.0 <= local.floating_ratio <= 1.0
        assert local.observed_samples == 2
        assert local.pos_err_norm is not None
        assert local.pos_err_norm >= 0.0
        assert local.rot_err_rad is not None
        assert local.rot_err_rad >= 0.0
        expected_support = SupportState.OBSERVED if idx % 2 == 0 else SupportState.UNKNOWN
        assert local.support_state == expected_support


def test_mesh_bottom_z_pruning_matches_exact_matmul_at_ulp_threshold() -> None:
    """Mesh 6-extremum pruning must never flip floating classification near exact ULP boundaries."""
    from typing import Any

    import mujoco

    from real2sim_layered.sim.diagnostics import capture_mujoco_diagnostics

    mj: Any = mujoco
    rng = np.random.default_rng(42)
    vertices = rng.uniform(-0.07, 0.07, (40, 3))
    vertex_text = " ".join(str(value) for value in vertices.ravel())
    model = mj.MjModel.from_xml_string(
        f'<mujoco><asset><mesh name="m" vertex="{vertex_text}"/></asset>'
        f'<worldbody><body name="b" pos="0 0 1"><freejoint/>'
        f'<geom type="mesh" mesh="m"/></body></worldbody></mujoco>'
    )
    data = mj.MjData(model)
    mesh_id = int(model.geom_dataid[0])
    v_adr = int(model.mesh_vertadr[mesh_id])
    v_num = int(model.mesh_vertnum[mesh_id])
    mesh_verts = np.asarray(model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float64)
    for _ in range(200):
        q = rng.normal(size=4)
        q /= float(np.linalg.norm(q))
        data.qpos[3:7] = q
        mj.mj_forward(model, data)
        geom_id = 0
        exact_bottom = float(data.geom_xpos[geom_id][2]) + float(
            np.min(mesh_verts @ data.geom_xmat[geom_id][6:9])
        )
        for threshold in (
            float(np.nextafter(exact_bottom, -np.inf)),
            exact_bottom,
            float(np.nextafter(exact_bottom, np.inf)),
        ):
            floor = float(threshold - 0.028)
            expected_float = 1.0 if exact_bottom > floor + 0.028 else 0.0
            diag = capture_mujoco_diagnostics(model, data, {"b": ("e", 0.1)}, floor_z_m=floor)
            assert diag.per_entity_floating_ratio["e"] == expected_float


def test_flexcomp_kabsch_rotation_error_detects_sideways_tipping() -> None:
    """Flexcomp entities must compute exact Kabsch SO(3) rotation residuals instead of returning None."""
    from scipy.spatial.transform import Rotation

    from real2sim_layered.schemas import (
        ConstitutiveKind,
        MechanicalDomainKind,
        MechanicalDomainSpec,
    )
    from real2sim_layered.sim.backends.mujoco import MuJoCoSession

    # 1. Pure math sanity: vertical squish yields ~0 rad; 90-deg tip yields ~pi/2 rad.
    grid = np.array(
        [[x, y, z] for x in (-0.04, 0.04) for y in (-0.03, 0.03) for z in (-0.05, 0.05)],
        dtype=np.float64,
    )
    squished = grid * np.array([1.1, 1.1, 0.7])
    rot_squish = MuJoCoSession._kabsch_so3_rotation(grid, squished)
    assert rot_squish is not None
    assert rot_squish.magnitude() == pytest.approx(0.0, abs=1e-6)

    tip_90 = Rotation.from_euler("x", 90.0, degrees=True)
    tipped = tip_90.apply(grid)
    rot_tip = MuJoCoSession._kabsch_so3_rotation(grid, tipped)
    assert rot_tip is not None
    assert rot_tip.magnitude() == pytest.approx(np.pi / 2, abs=1e-6)

    # 2. Live MuJoCo flexcomp rollout must populate non-None rot_err_rad on observed keyframes.
    ir = FactorizedSceneIR(
        case_token="flex_kabsch_rot",
        num_frames=6,
        fps=10.0,
        entities=[
            EntitySpec(
                entity_id="entity_flex",
                label="soft_toy",
                support_state=SupportState.OBSERVED,
                parts=[
                    PartSpec(
                        part_id="part_flex",
                        label="soft_toy",
                        constitutive=ConstitutiveKind.ELASTIC_SOLID,
                        size_m=(0.08, 0.06, 0.10),
                        mechanical_domain=MechanicalDomainSpec(
                            domain_kind=MechanicalDomainKind.SOLID,
                            young_modulus_pa=4e4,
                        ),
                    )
                ],
                keyframes=[
                    KeyframePose(
                        frame_idx=0, position=(0.0, 0.0, 0.055), quat_wxyz=(1.0, 0.0, 0.0, 0.0)
                    ),
                    KeyframePose(
                        frame_idx=4,
                        position=(0.0, 0.0, 0.055),
                        quat_wxyz=tuple(tip_90.as_quat(scalar_first=True).tolist()),
                    ),
                ],
            )
        ],
    )
    session = MuJoCoBackend().compile(ir)
    session.advance_to(0.5)
    diag = session.read_diagnostics(TimeInterval(start_s=0.0, end_s=0.5))
    local = diag.per_entity_diagnostics["entity_flex"]
    assert local.observed_samples >= 1
    assert local.rot_err_rad is not None
    assert local.rot_err_rad > 1.0  # upright flex vs 90-deg observed target exceeds 0.90 rad limit
