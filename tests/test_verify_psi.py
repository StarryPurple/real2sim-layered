"""Unit tests for solver-independent SDF, Psi diagnostics, and blocked held-out CV."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import (
    EntitySpec,
    FactorizedSceneIR,
    HandoverWindow,
    HollowShellSpec,
    InterfaceKind,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    PartSpec,
)
from real2sim_layered.verify import (
    ConvexHalfSpace,
    compute_blocked_delta_phys,
    compute_psi_diagnostics,
    entity_pair_penetration_m,
    entity_signed_distance,
    sample_entity_surface_points,
    sdf_box,
    sdf_capsule,
    sdf_cylinder,
    sdf_sphere,
)

_ID_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _make_box_entity(
    entity_id: str,
    size_m: tuple[float, float, float] = (0.2, 0.2, 0.2),
    *,
    mass_kg: float = 0.5,
) -> EntitySpec:
    return EntitySpec(
        entity_id=entity_id,
        label=entity_id,
        parts=[
            PartSpec(
                part_id=f"{entity_id}_p0",
                label=entity_id,
                primitive="box",
                size_m=size_m,
                mass_kg=mass_kg,
            )
        ],
    )


def test_analytic_primitive_sdfs() -> None:
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.5, 1.5, 0.0],
        ],
        dtype=np.float64,
    )
    sphere = sdf_sphere(pts, radius=0.5)
    np.testing.assert_allclose(
        sphere,
        [-0.5, 0.0, 1.0, 0.5, math.hypot(1.5, 1.5) - 0.5],
        atol=1e-12,
    )

    box = sdf_box(pts, np.array([0.5, 0.5, 0.5]))
    np.testing.assert_allclose(
        box,
        [-0.5, 0.0, 1.0, 0.5, math.hypot(1.0, 1.0)],
        atol=1e-12,
    )

    cyl = sdf_cylinder(
        np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.3], [1.5, 0.0, 1.3]]),
        radius=0.5,
        half_height=0.3,
    )
    np.testing.assert_allclose(cyl, [-0.3, 0.0, 0.0, math.hypot(1.0, 1.0)], atol=1e-12)

    cap = sdf_capsule(
        np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.2], [0.0, 0.0, 0.8], [0.0, 0.0, 1.3]]),
        radius=0.5,
        half_length=0.3,
    )
    np.testing.assert_allclose(cap, [-0.5, 0.0, 0.0, 0.5], atol=1e-12)


def test_convex_mesh_halfspace_and_union_sdf(tmp_path: Path) -> None:
    mesh_a = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    hs = ConvexHalfSpace.from_mesh(mesh_a)
    pts = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.5, 0.0, 0.0], [0.9, 0.0, 0.0]])
    np.testing.assert_allclose(hs.signed_distance(pts), [-0.5, -0.3, 0.0, 0.4], atol=1e-10)

    piece_1_path = tmp_path / "piece_1.obj"
    piece_2_path = tmp_path / "piece_2.obj"
    mesh_a.export(piece_1_path)
    mesh_b = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    mesh_b.apply_translation([2.0, 0.0, 0.0])
    mesh_b.export(piece_2_path)

    entity = EntitySpec(
        entity_id="decomp",
        label="decomp",
        parts=[
            PartSpec(
                part_id="decomp_p0",
                label="decomp",
                collision_mesh_paths=[piece_1_path, piece_2_path],
            )
        ],
    )
    query = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    phi = entity_signed_distance(entity, (np.zeros(3), _ID_QUAT), query)
    np.testing.assert_allclose(phi, [-0.5, 0.5, -0.5, 0.5], atol=1e-10)
    surf = sample_entity_surface_points(entity, (np.zeros(3), _ID_QUAT), n_points=64)
    assert surf.shape == (64, 3)


def test_hollow_shell_sdf_keeps_interior_clear() -> None:
    container = EntitySpec(
        entity_id="cup",
        label="cup",
        parts=[
            PartSpec(
                part_id="cup_p0",
                label="cup",
                interface=InterfaceKind.HOLLOW_CAVITY,
                hollow_shell=HollowShellSpec(
                    container_part_id="cup_p0",
                    outer_half_extents_m=(0.06, 0.06, 0.06),
                    wall_thickness_m=0.01,
                    open_face="+z",
                ),
            )
        ],
    )
    query = np.array(
        [
            [0.0, 0.0, 0.0],  # hollow interior
            [-0.055, 0.0, 0.0],  # inside -x wall
            [0.0, 0.0, -0.055],  # inside bottom cap
        ]
    )
    phi = entity_signed_distance(container, (np.zeros(3), _ID_QUAT), query)
    assert phi[0] > 0.04
    assert phi[1] < 0.0
    assert phi[2] < 0.0


def test_entity_pair_penetration_separated_vs_penetrating() -> None:
    box_a = _make_box_entity("a", size_m=(1.0, 1.0, 1.0))
    box_b = _make_box_entity("b", size_m=(1.0, 1.0, 1.0))

    sep = entity_pair_penetration_m(
        box_a,
        (np.array([0.0, 0.0, 0.0]), _ID_QUAT),
        box_b,
        (np.array([1.2, 0.0, 0.0]), _ID_QUAT),
    )
    assert sep == pytest.approx(0.0, abs=1e-12)

    pen_ab = entity_pair_penetration_m(
        box_a,
        (np.array([0.0, 0.0, 0.0]), _ID_QUAT),
        box_b,
        (np.array([0.8, 0.0, 0.0]), _ID_QUAT),
    )
    pen_ba = entity_pair_penetration_m(
        box_b,
        (np.array([0.8, 0.0, 0.0]), _ID_QUAT),
        box_a,
        (np.array([0.0, 0.0, 0.0]), _ID_QUAT),
    )
    assert pen_ab == pytest.approx(0.2, abs=1e-6)
    assert pen_ba == pytest.approx(pen_ab, abs=1e-12)

    # Small box completely embedded inside large box: symmetry still detects deep overlap.
    small = _make_box_entity("small", size_m=(0.2, 0.2, 0.2))
    large = _make_box_entity("large", size_m=(1.0, 1.0, 1.0))
    pen_sl = entity_pair_penetration_m(
        small, (np.zeros(3), _ID_QUAT), large, (np.zeros(3), _ID_QUAT)
    )
    pen_ls = entity_pair_penetration_m(
        large, (np.zeros(3), _ID_QUAT), small, (np.zeros(3), _ID_QUAT)
    )
    assert pen_sl == pytest.approx(0.4, abs=1e-6)
    assert pen_ls == pytest.approx(pen_sl, abs=1e-12)


def test_psi_diagnostics_penetration_jump_and_mass_invariance() -> None:
    ent_a = _make_box_entity("a", size_m=(0.2, 0.2, 0.2), mass_kg=0.2)
    ent_b = _make_box_entity("b", size_m=(0.2, 0.2, 0.2), mass_kg=0.2)
    ir = FactorizedSceneIR(
        case_token="psi_basic",
        num_frames=6,
        fps=10.0,
        entities=[ent_a, ent_b],
        handover_windows=[
            HandoverWindow(window_id="w0", entity_ids=["a"], start_frame=2, end_frame=3)
        ],
    )
    # Smooth constant-velocity trajectories, separated -> zero Psi.
    smooth_trajs = {
        "a": [(f, np.array([0.1 * f, 0.0, 0.1]), _ID_QUAT) for f in range(6)],
        "b": [(f, np.array([1.0, 0.0, 0.1]), _ID_QUAT) for f in range(6)],
    }
    clean = compute_psi_diagnostics(ir, smooth_trajs)
    assert clean.e_pen == pytest.approx(0.0, abs=1e-12)
    assert clean.e_jump == pytest.approx(0.0, abs=1e-12)
    assert clean.e_float is None
    assert clean.psi_total == pytest.approx(0.0, abs=1e-12)

    # Penetrating + handover velocity jump + mass scaling invariance.
    rot_q = Rotation.from_euler("z", 0.4).as_quat(scalar_first=True)
    jumpy_trajs = {
        "a": [
            (0, np.array([0.0, 0.0, 0.1]), _ID_QUAT),
            (1, np.array([0.0, 0.0, 0.1]), _ID_QUAT),
            (2, np.array([0.0, 0.0, 0.1]), _ID_QUAT),
            (3, np.array([0.0, 0.0, 0.1]), _ID_QUAT),
            (4, np.array([0.2, 0.0, 0.1]), rot_q),
            (5, np.array([0.4, 0.0, 0.1]), rot_q),
        ],
        "b": [(f, np.array([0.15, 0.0, 0.1]), _ID_QUAT) for f in range(6)],
    }
    diag_light = compute_psi_diagnostics(ir, jumpy_trajs)
    assert diag_light.e_pen > 0.2
    assert diag_light.e_jump > 1.0
    assert diag_light.psi_total == pytest.approx(diag_light.e_pen + diag_light.e_jump, abs=1e-12)

    ir_heavy = FactorizedSceneIR(
        case_token="psi_heavy",
        num_frames=6,
        fps=10.0,
        entities=[
            _make_box_entity("a", size_m=(0.2, 0.2, 0.2), mass_kg=20.0),
            _make_box_entity("b", size_m=(0.2, 0.2, 0.2), mass_kg=20.0),
        ],
        handover_windows=ir.handover_windows,
    )
    diag_heavy = compute_psi_diagnostics(ir_heavy, jumpy_trajs)
    assert diag_heavy.e_jump == pytest.approx(diag_light.e_jump, abs=1e-12)
    assert diag_heavy.e_pen == pytest.approx(diag_light.e_pen, abs=1e-12)


def test_psi_joint_exemption_and_floating_checks() -> None:
    ent_a = _make_box_entity("a", size_m=(0.2, 0.2, 0.2))
    ent_b = _make_box_entity("b", size_m=(0.2, 0.2, 0.2))
    joint_ir = FactorizedSceneIR(
        case_token="joint",
        num_frames=3,
        fps=10.0,
        entities=[ent_a, ent_b],
        constraints=[
            MechanicsConstraintSpec(
                constraint_id="hinge",
                kind=MechanicsConstraintKind.REVOLUTE_JOINT,
                part_a="a_p0",
                part_b="b_p0",
            )
        ],
    )
    overlap_trajs = {
        "a": [(f, np.array([0.0, 0.0, 0.1]), _ID_QUAT) for f in range(3)],
        "b": [(f, np.array([0.1, 0.0, 0.1]), _ID_QUAT) for f in range(3)],
    }
    assert compute_psi_diagnostics(joint_ir, overlap_trajs).e_pen == pytest.approx(0.0, abs=1e-12)

    # Floating checks when hand_masks is supplied.
    single_ir = FactorizedSceneIR(
        case_token="float",
        num_frames=5,
        fps=20.0,
        floor_z_m=0.0,
        entities=[ent_a],
    )
    floating_traj = {"a": [(f, np.array([0.0, 0.0, 0.5]), _ID_QUAT) for f in range(5)]}
    no_hand = compute_psi_diagnostics(
        single_ir, floating_traj, hand_masks={f: False for f in range(5)}
    )
    with_hand = compute_psi_diagnostics(
        single_ir, floating_traj, hand_masks={f: True for f in range(5)}
    )
    assert no_hand.e_float == pytest.approx(1.0, abs=1e-12)
    assert with_hand.e_float == pytest.approx(0.0, abs=1e-12)
    assert no_hand.psi_total == pytest.approx(no_hand.e_pen + no_hand.e_jump + 1.0, abs=1e-12)

    # Ideal gravity free-fall above floor without hand is NOT floating.
    dt = 1.0 / 20.0
    free_fall_traj = {
        "a": [
            (f, np.array([0.0, 0.0, 2.0 - 0.5 * 9.81 * (f * dt) ** 2]), _ID_QUAT) for f in range(5)
        ]
    }
    ff_diag = compute_psi_diagnostics(
        single_ir, free_fall_traj, hand_masks={f: False for f in range(5)}
    )
    assert ff_diag.e_float == pytest.approx(0.0, abs=1e-12)


def test_psi_diagnostics_permutation_invariance() -> None:
    ent_a = _make_box_entity("alpha", size_m=(0.20, 0.20, 0.20))
    ent_b = _make_box_entity("beta", size_m=(0.24, 0.18, 0.22))
    ent_c = _make_box_entity("gamma", size_m=(0.16, 0.16, 0.16))
    base_entities = [ent_a, ent_b, ent_c]
    base_trajs = {
        "alpha": [
            (0, np.array([0.0, 0.0, 0.10]), _ID_QUAT),
            (1, np.array([0.02, 0.0, 0.10]), _ID_QUAT),
            (2, np.array([0.09, 0.0, 0.10]), _ID_QUAT),
            (3, np.array([0.11, 0.0, 0.10]), _ID_QUAT),
        ],
        "beta": [
            (0, np.array([0.14, 0.0, 0.11]), _ID_QUAT),
            (1, np.array([0.14, 0.0, 0.11]), _ID_QUAT),
            (2, np.array([0.14, 0.0, 0.11]), _ID_QUAT),
            (3, np.array([0.14, 0.0, 0.11]), _ID_QUAT),
        ],
        "gamma": [
            (0, np.array([0.80, 0.0, 0.40]), _ID_QUAT),
            (1, np.array([0.80, 0.0, 0.40]), _ID_QUAT),
            (2, np.array([0.80, 0.0, 0.40]), _ID_QUAT),
            (3, np.array([0.80, 0.0, 0.40]), _ID_QUAT),
        ],
    }
    hand_masks = {f: False for f in range(4)}

    reference = compute_psi_diagnostics(
        FactorizedSceneIR(case_token="perm_ref", num_frames=4, fps=10.0, entities=base_entities),
        base_trajs,
        hand_masks=hand_masks,
    )
    assert reference.e_pen > 0.0
    assert reference.e_jump > 0.0
    assert reference.e_float is not None
    assert reference.e_float > 0.0

    for perm in itertools.permutations(base_entities):
        permuted_ir = FactorizedSceneIR(
            case_token="perm", num_frames=4, fps=10.0, entities=list(perm)
        )
        permuted_trajs = {ent.entity_id: list(reversed(base_trajs[ent.entity_id])) for ent in perm}
        diag = compute_psi_diagnostics(permuted_ir, permuted_trajs, hand_masks=hand_masks)
        assert diag.e_pen == pytest.approx(reference.e_pen, abs=1e-12)
        assert diag.e_jump == pytest.approx(reference.e_jump, abs=1e-12)
        assert diag.e_float == pytest.approx(reference.e_float, abs=1e-12)
        assert diag.psi_total == pytest.approx(reference.psi_total, abs=1e-12)
        assert diag.per_entity_e_pen == reference.per_entity_e_pen
        assert diag.per_entity_e_jump == reference.per_entity_e_jump


def test_compute_blocked_delta_phys_cv_and_bootstrap() -> None:
    frames = list(range(12))
    res_kin = [0.50 + 0.01 * (i % 3) for i in frames]
    res_phys = [0.20 + 0.01 * (i % 2) for i in frames]

    mean_pos, lo_pos = compute_blocked_delta_phys(frames, res_kin, res_phys, block_size=2, seed=7)
    assert mean_pos == pytest.approx(
        float(np.mean(np.array(res_kin) - np.array(res_phys))), abs=1e-12
    )
    assert lo_pos > 0.25
    assert lo_pos <= mean_pos

    # Shuffled frame order produces identical output after chronological sorting.
    perm = [11, 2, 7, 0, 5, 9, 1, 8, 4, 10, 3, 6]
    mean_shuf, lo_shuf = compute_blocked_delta_phys(
        [frames[i] for i in perm],
        [res_kin[i] for i in perm],
        [res_phys[i] for i in perm],
        block_size=2,
        seed=7,
    )
    assert mean_shuf == pytest.approx(mean_pos, abs=1e-12)
    assert lo_shuf == pytest.approx(lo_pos, abs=1e-12)

    # Negative advantage when physics is worse than kinematic interpolation.
    mean_neg, lo_neg = compute_blocked_delta_phys(frames, res_phys, res_kin, block_size=2, seed=7)
    assert mean_neg < -0.25
    assert lo_neg <= mean_neg

    # Zero-mean block-level noise crosses zero in the 95% lower CI.
    noisy_kin = [0.3 + (0.2 if (i // 2) % 2 == 0 else -0.2) for i in frames]
    noisy_phys = [0.3 for _ in frames]
    mean_noisy, lo_noisy = compute_blocked_delta_phys(frames, noisy_kin, noisy_phys, block_size=2)
    assert mean_noisy == pytest.approx(0.0, abs=1e-12)
    assert lo_noisy < 0.0

    # Constant delta has degenerate zero-width CI.
    mean_const, lo_const = compute_blocked_delta_phys(frames, [0.4] * 12, [0.15] * 12, block_size=3)
    assert mean_const == pytest.approx(0.25, abs=1e-12)
    assert lo_const == pytest.approx(0.25, abs=1e-12)

    # Autocorrelated regime blocks widen CI when block_size > 1.
    auto_kin = [0.30] * 8 + [0.05] * 8
    auto_phys = [0.10] * 16
    _, lo_iid = compute_blocked_delta_phys(
        list(range(16)), auto_kin, auto_phys, block_size=1, n_boot=500, seed=0
    )
    _, lo_blk = compute_blocked_delta_phys(
        list(range(16)), auto_kin, auto_phys, block_size=4, n_boot=500, seed=0
    )
    assert lo_blk < lo_iid

    # Edge cases and validation.
    assert compute_blocked_delta_phys([], [], []) == (0.0, 0.0)
    assert compute_blocked_delta_phys([0], [0.5], [0.2]) == pytest.approx((0.3, 0.3))
    with pytest.raises(ValueError, match="equal length"):
        compute_blocked_delta_phys([0, 1], [0.5], [0.2, 0.3])
    with pytest.raises(ValueError, match="block_size"):
        compute_blocked_delta_phys([0, 1], [0.5, 0.4], [0.2, 0.3], block_size=0)
