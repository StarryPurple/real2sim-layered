"""Conformance checks against compiled MuJoCo models."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Literal

import numpy as np
import pytest
import trimesh

from real2sim_layered.schemas import (
    CavitySpec,
    CompiledTopologyPlan,
    ConstraintKind,
    ConstraintSpec,
    KeyframePose,
    LayeredMode,
    SceneObjectSpec,
)
from real2sim_layered.sim import (
    PerturbationSpec,
    ScopedContactFilter,
    bisect_mesh_by_plane,
    body_name_id,
    body_pair_min_distance,
    build_archetype_plan,
    build_hollow_container_boxes,
    carve_container_mesh_walls,
    compile_unified_topology_mjcf,
    decompose_mesh_convex,
    eq_name_id,
    evaluate_unified_rollout,
    read_warning_counts,
    restore_mj_state,
    set_equality_active,
    skin_render_vertices_barycentric,
    snapshot_mj_state,
)
from real2sim_layered.sim._mujoco import (
    MjData,
    MjModel,
    _mj,
    joint_qpos_adr,
    load_mjcf_model,
    mj_forward,
    mj_step,
    new_mj_data,
)

_CONTACT_SCENE = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="a" pos="0 0 0.04">
      <freejoint/>
      <geom type="sphere" size="0.05"/>
    </body>
    <body name="b" pos="0.08 0 0.04">
      <freejoint/>
      <geom type="sphere" size="0.05"/>
    </body>
    <body name="masked" pos="0 0.06 0.04">
      <geom type="sphere" size="0.05" contype="0" conaffinity="2"/>
    </body>
  </worldbody>
</mujoco>
"""


def _fixture(
    name: str, *, timestep: float = 0.002, use_compliant_rigid_fallback: bool = False
) -> tuple[MjModel, MjData]:
    model = load_mjcf_model(
        compile_unified_topology_mjcf(
            build_archetype_plan(name),
            timestep=timestep,
            use_compliant_rigid_fallback=use_compliant_rigid_fallback,
        )
    )
    return model, new_mj_data(model)


def _advance(model: MjModel, data: MjData, seconds: float) -> None:
    for _ in range(round(seconds / model.opt.timestep)):
        mj_step(model, data)


def _contacts(model: MjModel, data: MjData) -> set[frozenset[int]]:
    return {
        frozenset(int(model.geom_bodyid[geom]) for geom in contact.geom)
        for contact in data.contact
        if all(geom >= 0 for geom in contact.geom)
    }


def test_gravity_fall_and_ood_abstention() -> None:
    model, data = _fixture("brick_fall")
    qadr = joint_qpos_adr(model, "brick_free")
    assert qadr is not None
    z = data.qpos[qadr + 2]
    _advance(model, data, 0.1)
    assert data.qpos[qadr + 2] == pytest.approx(z - 0.5 * 9.81 * 0.1**2, abs=0.002)
    assert read_warning_counts(data) == {}

    plan = build_archetype_plan("syringe_ood")
    assert plan.abstained_ood
    assert plan.verdicts[0].committed_mode == LayeredMode.L0_OOD
    model, data = _fixture("syringe_ood")
    assert model.nv == 0
    assert body_name_id(model, "syringe") is None
    stats = evaluate_unified_rollout(
        model, data, num_steps=1, perturbation_spec=PerturbationSpec(time_s=0)
    )
    assert stats.perturbation.abstained_count == 1


def test_bag_weld_release_preserves_persistent_payload_and_snapshot() -> None:
    model, data = _fixture("bag_detach")
    carrier = model.body("bag_carrier")
    assert carrier.mocapid[0] >= 0
    assert model.body("bag").mocapid[0] < 0
    assert model.joint("bag_free").type[0] == _mj.mjtJoint.mjJNT_FREE
    eq_id = eq_name_id(model, "bag_carry")
    assert eq_id is not None
    assert data.eq_active[eq_id] == 1
    assert not set_equality_active(model, data, "missing", False)

    data.mocap_pos[carrier.mocapid[0], 2] += 0.1
    _advance(model, data, 0.12)
    assert data.body("bag").xpos[2] == pytest.approx(0.45, abs=0.002)
    data.qacc_warmstart[:] = 1.25
    before = snapshot_mj_state(model, data)
    assert set_equality_active(model, data, "bag_carry", False)
    _advance(model, data, 0.1)
    assert data.eq_active[eq_id] == 0
    assert data.body("bag").xpos[2] < 0.42
    assert data.body("bag_carrier").xpos[2] == pytest.approx(0.45)
    assert new_mj_data(model).eq_active[eq_id] == 1

    restore_mj_state(model, data, before)
    for field, value in before.items():
        np.testing.assert_array_equal(getattr(data, field), value)
    assert data.body("bag").xpos[2] == pytest.approx(0.45, abs=0.002)


def test_cut_weld_releases_two_predeclared_dynamic_halves() -> None:
    model, data = _fixture("cut_apple")
    assert model.njnt == 2
    eq_id = eq_name_id(model, "apple_cut")
    assert eq_id is not None
    assert data.eq_active[eq_id] == 1
    axis = model.joint("apple_right_free").dofadr[0]
    data.xfrc_applied[model.body("apple_right").id, 0] = 5.0
    _advance(model, data, 0.05)
    assert abs(data.body("apple_right").xpos[0] - data.body("apple_left").xpos[0] - 0.0402) < 0.001
    before = data.qvel[axis]
    stats = evaluate_unified_rollout(model, data, num_steps=35, release_schedule={0: "apple_cut"})
    assert stats.stable
    assert stats.handover_max_vel_jump_mps > 0.01
    assert data.eq_active[eq_id] == 0
    assert data.qvel[axis] > before + 0.2
    assert data.body("apple_right").xpos[0] - data.body("apple_left").xpos[0] > 0.06


def test_contact_filter_parallel_siblings_floor_and_masks() -> None:
    model = load_mjcf_model(_CONTACT_SCENE)
    data1, data2 = new_mj_data(model), new_mj_data(model)
    a, b, masked = (model.body(name).id for name in ("a", "b", "masked"))
    target = frozenset((a, b))
    ready = Barrier(2, timeout=10)

    def collect(data: MjData) -> set[frozenset[int]]:
        ready.wait()
        mj_forward(model, data)
        return _contacts(model, data)

    with ScopedContactFilter.mute(data1, [(a, b)]):
        with ScopedContactFilter.mute(data1, [(b, a)]):
            mj_forward(model, data1)
            assert target not in _contacts(model, data1)
        with ThreadPoolExecutor(max_workers=2) as executor:
            first, second = (executor.submit(collect, data) for data in (data1, data2))
            muted, sibling = first.result(), second.result()
        assert target not in muted
        assert target in sibling
        assert frozenset((0, a)) in muted
        assert frozenset((0, b)) in muted
        assert all(masked not in pair for pair in muted | sibling)
        assert body_pair_min_distance(model, data1, a, b) == pytest.approx(-0.02)

    mj_forward(model, data1)
    assert target in _contacts(model, data1)


@pytest.mark.parametrize("kind", [ConstraintKind.HINGE, ConstraintKind.SLIDE])
def test_articulation_actuates_within_joint_and_force_limits(kind: ConstraintKind) -> None:
    parent = SceneObjectSpec(
        object_id="base",
        label="base",
        is_dynamic=False,
        size_m=(0.03, 0.03, 0.03),
        keyframes=[KeyframePose(frame_idx=0, position=(0, 0, 0.3), euler_xyz=(0, 0, 0.4))],
    )
    child = SceneObjectSpec(
        object_id="arm",
        label="arm",
        size_m=(0.055, 0.02, 0.02),
        keyframes=[KeyframePose(frame_idx=0, position=(0.11, 0, 0.3))],
    )
    travel = 0.5 if kind == ConstraintKind.HINGE else 0.05
    joint = ConstraintSpec(
        constraint_id="pivot",
        kind=kind,
        body_a="base",
        body_b="arm",
        axis=(0, 0, 1) if kind == ConstraintKind.HINGE else (1, 0, 0),
        anchor_local=(-0.06, 0, 0) if kind == ConstraintKind.HINGE else (0, 0, 0),
        range_rad_or_m=(-travel, travel),
        max_force_n=3.0,
    )
    plan = CompiledTopologyPlan(
        case_token="articulated", num_frames=12, objects=[child, parent], constraints=[joint]
    )
    model = load_mjcf_model(compile_unified_topology_mjcf(plan))
    data = new_mj_data(model)
    mj_forward(model, data)
    np.testing.assert_allclose(data.body("arm").xpos, (0.11, 0, 0.3), atol=1e-9)
    assert model.body("arm").parentid[0] == model.body("base").id
    assert model.joint("pivot").limited[0]
    data.ctrl[0] = 20
    for _ in range(400):
        mj_step(model, data)
        assert abs(data.actuator_force[0]) <= 3.0 + 1e-9
    assert data.qpos[0] == pytest.approx(travel, abs=0.02 * travel)
    assert read_warning_counts(data) == {}


@pytest.mark.parametrize(("axis", "target"), [(2, 0.225), (0, 0.13)])
def test_cup_lift_and_lateral_wall_push(axis: int, target: float) -> None:
    model, data = _fixture("cup_containment")
    cup, occupant = (model.body(name).id for name in ("cup", "occupant"))
    mocap = model.body("cup_carrier").mocapid[0]
    assert model.body_geomnum[cup] == 5
    assert model.neq == 1
    _advance(model, data, 0.2)
    initial = data.body("occupant").xpos.copy()
    assert body_pair_min_distance(model, data, cup, occupant) > 0.015
    touched = False
    penetration = 0.0
    for position in np.linspace(data.mocap_pos[mocap, axis], target, 180):
        data.mocap_pos[mocap, axis] = position
        mj_step(model, data)
        touched |= frozenset((cup, occupant)) in _contacts(model, data)
        penetration = max(penetration, -body_pair_min_distance(model, data, cup, occupant))
    displacement = data.body("occupant").xpos - initial
    assert abs(displacement[2]) < 0.002
    assert penetration < 0.002
    if axis == 2:
        assert data.body("cup").xpos[2] > 0.2
        assert not touched
        np.testing.assert_allclose(displacement, 0.0, atol=0.001)
    else:
        assert touched
        assert displacement[0] > 0.08
    assert read_warning_counts(data) == {}


def test_flex_press_rebounds_at_both_timesteps() -> None:
    traces = []
    for timestep in (0.002, 0.001):
        model, data = _fixture("press_ball", timestep=timestep)
        assert model.nflex == 1
        assert model.flex_dim[0] == 3
        assert model.nflexvert == 27
        mocap = model.body("press_carrier").mocapid[0]
        _advance(model, data, 0.12)
        rest = np.ptp(data.flexvert_xpos[:, 2])
        for z in np.linspace(0.105, 0.057, round(0.16 / timestep)):
            data.mocap_pos[mocap, 2] = z
            mj_step(model, data)
            assert read_warning_counts(data) == {}
        _advance(model, data, 0.06)
        compressed = np.ptp(data.flexvert_xpos[:, 2])
        assert compressed < 0.87 * rest
        data.mocap_pos[mocap, 2] = 0.15
        _advance(model, data, 0.1)
        rebound = np.ptp(data.flexvert_xpos[:, 2])
        assert rebound - compressed > 0.007
        assert rebound == pytest.approx(rest, abs=0.001)
        assert read_warning_counts(data) == {}
        traces.append([rest, compressed, rebound])
    np.testing.assert_allclose(traces[0], traces[1], atol=0.0015)

    rigid, _ = _fixture("press_ball", use_compliant_rigid_fallback=True)
    assert rigid.nflex == 0
    assert rigid.geom("ball_geom").solref[0] > rigid.geom("press_carrier_geom").solref[0]


def test_skinning_matches_nodes_and_interpolates_continuous_displacement() -> None:
    rest = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    current = rest + np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 1.2]])
    mesh = np.zeros((201, 3))
    mesh[:, 0] = np.linspace(0, 2, len(mesh))
    skinned = skin_render_vertices_barycentric(rest, current, mesh)
    np.testing.assert_allclose(skinned[[0, -1]], current)
    np.testing.assert_allclose(skinned[100], [1.0, 0.0, 0.7])
    assert np.all(np.diff(skinned[:, 2]) > 0)
    assert np.max(np.diff(skinned[:, 2])) < 0.011


@pytest.mark.parametrize("open_face", ["-z", "+z"])
def test_wall_meshes_and_bisected_meshes_are_watertight(open_face: Literal["-z", "+z"]) -> None:
    spec = CavitySpec(container_id="cup", occupant_id="occupant", open_face=open_face)
    extents = np.asarray(spec.outer_half_extents_m)
    mesh = trimesh.creation.box(2 * extents)
    pos, neg = bisect_mesh_by_plane(mesh, (0, 0, 0), (1, 1, 0))
    assert pos.is_watertight
    assert neg.is_watertight
    assert pos.volume + neg.volume == pytest.approx(mesh.volume)
    walls = carve_container_mesh_walls(mesh, spec)
    assert len(walls) == 5
    for wall, (_, center, size) in zip(walls, build_hollow_container_boxes(spec), strict=True):
        assert wall.is_watertight
        assert wall.is_convex
        np.testing.assert_allclose(wall.bounds, [np.subtract(center, size), np.add(center, size)])
        assert np.all(np.abs(wall.vertices) <= extents + 1e-9)
    assert sum(wall.volume for wall in walls) < 0.5 * mesh.volume
    assert len(decompose_mesh_convex(mesh)) == 1


def test_rollout_detects_muted_penetration_and_branches_external_impulse() -> None:
    model = load_mjcf_model(_CONTACT_SCENE)
    data = new_mj_data(model)
    stats = evaluate_unified_rollout(
        model,
        data,
        num_steps=6,
        muted_pairs=[("a", "b")],
        required_pairs=[("b", "a")],
        perturbation_spec=PerturbationSpec(time_s=0.004, duration_s=0.03, body_ids=("a", "masked")),
    )
    assert stats.stable
    assert not stats.warning_flags
    assert stats.raw_max_penetration_m == pytest.approx(0.02, abs=1e-7)
    assert stats.scale_normalized_max_pen == pytest.approx(0.2)
    assert stats.perturbation.survival_rate == 1
    assert stats.perturbation.eligible_bodies == 1
    assert stats.perturbation.abstained_count == 1
    assert stats.perturbation.warning_count == 0
    assert data.time == pytest.approx(0.012)
    assert np.all(data.xfrc_applied == 0)
    assert data.qvel[0] == pytest.approx(0.0)
    failed = evaluate_unified_rollout(
        model,
        data,
        num_steps=1,
        perturbation_spec=PerturbationSpec(
            time_s=0,
            body_ids=("a",),
            min_velocity_response_mps=100.0,
        ),
    )
    assert failed.perturbation.failed_bodies == ["a"]
    assert failed.perturbation.survival_rate == 0


def test_rollout_reports_contact_impulse_around_weld_release() -> None:
    model, data = _fixture("bag_detach")
    assert set_equality_active(model, data, "bag_carry", False)
    _advance(model, data, 0.6)
    assert set_equality_active(model, data, "bag_carry", True)
    data.mocap_pos[0] = data.qpos[:3]
    stats = evaluate_unified_rollout(model, data, num_steps=4, release_schedule={1: "bag_carry"})
    assert stats.stable
    assert stats.handover_impulse_ns > 0


def test_rollout_detects_mujoco_auto_reset() -> None:
    model, data = _fixture("brick_fall")
    data.qvel[0] = np.nan
    stats = evaluate_unified_rollout(model, data, num_steps=5)
    assert np.isfinite(data.qvel).all()
    assert not stats.stable
    assert stats.warning_flags["mjWARN_BADQVEL"] == 1


@pytest.mark.parametrize("counts", [(3, 3, 3), (3, 3, 1)])
def test_two_dimensional_flex_shell_and_grid(counts: tuple[int, int, int]) -> None:
    plan = build_archetype_plan("press_ball")
    cage = plan.flex_cages[0]
    cage.dim = 2
    cage.grid_counts = counts
    model = load_mjcf_model(compile_unified_topology_mjcf(plan))
    data = new_mj_data(model)
    _advance(model, data, 0.05)
    assert model.flex_dim[0] == 2
    assert read_warning_counts(data) == {}


def test_rollout_samples_initial_muted_and_final_contact_penetration() -> None:
    model = load_mjcf_model(_CONTACT_SCENE)
    data = new_mj_data(model)
    data.qpos[2] = data.qpos[9] = 0.15
    data.qvel[0] = -20.0
    stats = evaluate_unified_rollout(
        model, data, num_steps=1, muted_pairs=[("a", "b")], required_pairs=[("a", "b")]
    )
    assert stats.raw_max_penetration_m == pytest.approx(0.02)

    data = new_mj_data(model)
    data.qpos[2] = data.qpos[9] = 0.15
    data.qpos[7] = 0.11
    data.qvel[0] = 10.0
    stats = evaluate_unified_rollout(model, data, num_steps=1)
    assert stats.raw_max_penetration_m == pytest.approx(0.01)


def test_site_weld_release_resolves_site_bodies() -> None:
    xml = """
    <mujoco>
      <worldbody>
        <site name="unused1"/><site name="unused2"/><site name="unused3"/>
        <body name="carrier" mocap="true" pos="0 0 .3"><site name="target"/></body>
        <body name="payload" pos="0 0 .3">
          <freejoint/><geom size=".03"/><site name="payload_site"/>
        </body>
      </worldbody>
      <equality><weld name="coupling" site1="target" site2="payload_site"/></equality>
    </mujoco>
    """
    model = load_mjcf_model(xml)
    data = new_mj_data(model)
    stats = evaluate_unified_rollout(model, data, num_steps=2, release_schedule={0: "coupling"})
    assert stats.stable
    assert stats.handover_max_vel_jump_mps > 0.01
    assert data.eq_active[0] == 0


def test_bisection_keeps_disconnected_mesh_components_separate() -> None:
    left = trimesh.creation.box()
    right = left.copy()
    right.apply_translation((0, 3, 0))
    mesh = trimesh.util.concatenate((left, right))
    assert isinstance(mesh, trimesh.Trimesh)
    pos, neg = bisect_mesh_by_plane(mesh, (0, 0, 0), (1, 0, 0))
    assert pos.is_watertight
    assert neg.is_watertight
    assert pos.volume == pytest.approx(1.0)
    assert neg.volume == pytest.approx(1.0)


def test_contact_filter_rejects_explicit_pairs_that_bypass_mujoco_callback() -> None:
    xml = _CONTACT_SCENE.replace(
        '<geom type="sphere" size="0.05"/>', '<geom name="ball_a" size="0.05"/>', 1
    )
    start = xml.index('<body name="b"')
    xml = xml[:start] + xml[start:].replace(
        '<geom type="sphere" size="0.05"/>', '<geom name="ball_b" size="0.05"/>', 1
    )
    xml = xml.replace(
        "</mujoco>", '<contact><pair geom1="ball_a" geom2="ball_b"/></contact></mujoco>'
    )
    model = load_mjcf_model(xml)
    data = new_mj_data(model)
    with (
        pytest.raises(ValueError, match="automatically generated pairs"),
        ScopedContactFilter.mute(data, [(model.body("a").id, model.body("b").id)]),
    ):
        pytest.fail("An explicit MJCF contact pair bypasses the MuJoCo filter")
