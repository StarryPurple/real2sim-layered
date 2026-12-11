"""Tests for v1 planar InterfaceSurgeryProtocol and unloaded ContinuumHandoverState."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import (
    ActivationMode,
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    HandoverState,
    MechanicsConstraintKind,
    ModeDecision,
    OwnershipSpec,
    PartSpec,
    TopologyKind,
)
from real2sim_layered.schemas.models import KeyframePose
from real2sim_layered.schemas.pipeline import BackendCapabilitySpec, InterfaceSurgeryProtocol
from real2sim_layered.sim.continuum import (
    build_unloaded_continuum_handover,
    gate_continuum_handover,
    gate_interface_surgery,
)
from real2sim_layered.sim.surgery import (
    MAX_SPLIT_FRACTION,
    MIN_SPLIT_FRACTION,
    PlanarInterfaceSurgery,
)
from real2sim_layered.sim.trajectory import EntityPoseTrajectory


def _make_capability(
    *,
    loaded_continuum: bool = False,
    nonplanar_interface: bool = False,
) -> BackendCapabilitySpec:
    return BackendCapabilitySpec(
        backend_id="test_backend",
        supported_constitutive=frozenset({ConstitutiveKind.RIGID, ConstitutiveKind.ELASTIC_SOLID}),
        supported_constraints=frozenset({MechanicsConstraintKind.COHESIVE_INTERFACE}),
        supports_continuum_loaded_handover=loaded_continuum,
        supports_nonplanar_interface=nonplanar_interface,
    )


def _make_parent_ir(
    *,
    mass_kg: float = 0.8,
    size_m: tuple[float, float, float] = (0.20, 0.10, 0.10),
    keyframes: list[KeyframePose] | None = None,
) -> FactorizedSceneIR:
    kfs = (
        keyframes
        if keyframes is not None
        else [
            KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.10)),
            KeyframePose(frame_idx=5, position=(0.5, 0.25, 0.10)),
            KeyframePose(frame_idx=10, position=(1.0, 0.50, 0.10)),
        ]
    )
    return FactorizedSceneIR(
        case_token="surgery_test",
        num_frames=12,
        fps=10.0,
        entities=[
            EntitySpec(
                entity_id="loaf",
                label="loaf",
                parts=[
                    PartSpec(
                        part_id="loaf_body",
                        label="loaf_body",
                        mass_kg=mass_kg,
                        size_m=size_m,
                    )
                ],
                keyframes=kfs,
            )
        ],
    )


def test_planar_surgery_protocol_and_can_apply() -> None:
    surgery: InterfaceSurgeryProtocol = PlanarInterfaceSurgery()
    assert surgery.supports_nonplanar is False

    ir = _make_parent_ir()
    assert surgery.can_apply(ir, "loaf") is True
    assert surgery.can_apply(ir, "missing_entity") is False


def test_planar_split_conserves_mass_momentum_and_sets_ownership() -> None:
    surgery = PlanarInterfaceSurgery()
    ir = _make_parent_ir(mass_kg=1.2)
    parent_mass = sum(p.mass_kg for p in ir.entities[0].parts)
    parent_twist = EntityPoseTrajectory.from_entity(ir.entities[0]).evaluate_twist(5.0, ir.fps)
    assert parent_twist is not None
    v_parent = parent_twist[0]

    updated_ir, outcome = surgery.apply_split(
        ir,
        "loaf",
        plane_point_m=(0.52, 0.25, 0.10),
        plane_normal=(1.0, 0.0, 0.0),
        split_frame=5,
    )

    # Original IR remains untouched.
    assert [e.entity_id for e in ir.entities] == ["loaf"]

    assert outcome.parent_entity_id == "loaf"
    assert outcome.child_entity_ids == ["loaf_piece_a", "loaf_piece_b"]
    assert outcome.mass_conservation_err < 1e-9
    assert outcome.momentum_conservation_err < 1e-9

    by_id = {e.entity_id: e for e in updated_ir.entities}
    assert set(by_id) == {"loaf_piece_a", "loaf_piece_b"}
    piece_a = by_id["loaf_piece_a"]
    piece_b = by_id["loaf_piece_b"]

    expected_ownership = OwnershipSpec(
        parent_entity_id="loaf",
        relation="derived_event_object",
        birth_frame=5,
    )
    for child in (piece_a, piece_b):
        assert child.topology == TopologyKind.FISSION_SPLIT
        assert child.split_parent_id == "loaf"
        assert child.ownership == expected_ownership
        assert all(kf.frame_idx <= 5 for kf in child.keyframes)

    m_a = sum(p.mass_kg for p in piece_a.parts)
    m_b = sum(p.mass_kg for p in piece_b.parts)
    assert abs((m_a + m_b) - parent_mass) < 1e-9
    # Plane offset +0.02 along +x over 0.20 span => 40% on +x (piece_a), 60% on -x (piece_b).
    assert math.isclose(m_a / parent_mass, 0.4, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(m_b / parent_mass, 0.6, rel_tol=0.0, abs_tol=1e-9)

    twist_a = EntityPoseTrajectory.from_entity(piece_a).evaluate_twist(5.0, updated_ir.fps)
    twist_b = EntityPoseTrajectory.from_entity(piece_b).evaluate_twist(5.0, updated_ir.fps)
    assert twist_a is not None
    assert twist_b is not None
    momentum_diff = np.linalg.norm((m_a * twist_a[0] + m_b * twist_b[0]) - (parent_mass * v_parent))
    assert float(momentum_diff) < 1e-9

    cohesive = [
        c for c in updated_ir.constraints if c.kind == MechanicsConstraintKind.COHESIVE_INTERFACE
    ]
    assert len(cohesive) == 1
    assert cohesive[0].release_frame == 5
    assert {cohesive[0].part_a, cohesive[0].part_b} == {
        piece_a.parts[0].part_id,
        piece_b.parts[0].part_id,
    }


def test_planar_split_clamps_mass_fraction_and_conserves_rotating_momentum() -> None:
    surgery = PlanarInterfaceSurgery()
    q0 = tuple(Rotation.from_euler("z", 0.0).as_quat(scalar_first=True))
    q1 = tuple(Rotation.from_euler("z", 0.6).as_quat(scalar_first=True))
    q2 = tuple(Rotation.from_euler("z", 1.2).as_quat(scalar_first=True))
    ir = _make_parent_ir(
        mass_kg=2.0,
        keyframes=[
            KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.2), quat_wxyz=q0),
            KeyframePose(frame_idx=4, position=(0.4, -0.2, 0.2), quat_wxyz=q1),
            KeyframePose(frame_idx=8, position=(0.8, -0.4, 0.2), quat_wxyz=q2),
        ],
    )

    # Extreme positive offset clamps piece_a fraction to MIN_SPLIT_FRACTION (0.15).
    ir_low, outcome_low = surgery.apply_split(
        ir,
        "loaf",
        plane_point_m=(5.0, 0.0, 0.2),
        plane_normal=(1.0, 0.0, 0.0),
        split_frame=4,
    )
    assert outcome_low.mass_conservation_err < 1e-9
    assert outcome_low.momentum_conservation_err < 1e-9
    masses_low = {e.entity_id: sum(p.mass_kg for p in e.parts) for e in ir_low.entities}
    assert math.isclose(masses_low["loaf_piece_a"], 2.0 * MIN_SPLIT_FRACTION, abs_tol=1e-9)
    assert math.isclose(masses_low["loaf_piece_b"], 2.0 * MAX_SPLIT_FRACTION, abs_tol=1e-9)

    # Extreme negative offset clamps piece_a fraction to MAX_SPLIT_FRACTION (0.85).
    ir_high, outcome_high = surgery.apply_split(
        ir,
        "loaf",
        plane_point_m=(-5.0, 0.0, 0.2),
        plane_normal=(1.0, 0.0, 0.0),
        split_frame=4,
    )
    assert outcome_high.mass_conservation_err < 1e-9
    assert outcome_high.momentum_conservation_err < 1e-9
    masses_high = {e.entity_id: sum(p.mass_kg for p in e.parts) for e in ir_high.entities}
    assert math.isclose(masses_high["loaf_piece_a"], 2.0 * MAX_SPLIT_FRACTION, abs_tol=1e-9)
    assert math.isclose(masses_high["loaf_piece_b"], 2.0 * MIN_SPLIT_FRACTION, abs_tol=1e-9)


def test_planar_split_rejects_invalid_inputs() -> None:
    surgery = PlanarInterfaceSurgery()
    ir = _make_parent_ir()
    with pytest.raises(ValueError, match="split_frame"):
        surgery.apply_split(
            ir, "loaf", plane_point_m=(0.0, 0.0, 0.0), plane_normal=(1.0, 0.0, 0.0), split_frame=-1
        )
    with pytest.raises(ValueError, match="nonzero normal"):
        surgery.apply_split(
            ir, "loaf", plane_point_m=(0.0, 0.0, 0.0), plane_normal=(0.0, 0.0, 0.0), split_frame=2
        )
    with pytest.raises(ValueError, match="missing"):
        surgery.apply_split(
            ir,
            "unknown",
            plane_point_m=(0.0, 0.0, 0.0),
            plane_normal=(1.0, 0.0, 0.0),
            split_frame=2,
        )


def test_build_unloaded_continuum_handover_zero_strain_and_rigid_field() -> None:
    entity = EntitySpec(
        entity_id="sponge",
        label="sponge",
        parts=[
            PartSpec(
                part_id="sponge_core",
                label="sponge_core",
                constitutive=ConstitutiveKind.ELASTIC_SOLID,
                size_m=(0.10, 0.08, 0.06),
                continuum=ContinuumPartSpec(grid_counts=(3, 2, 2)),
            )
        ],
    )
    rot = Rotation.from_euler("xyz", [0.3, -0.4, 0.5])
    quat = rot.as_quat(scalar_first=True)
    state = HandoverState(
        entity_id="sponge",
        position_m=(0.25, -0.15, 0.30),
        quat_wxyz=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
        linear_vel_mps=(0.4, -0.2, 0.1),
        angular_vel_rps=(0.0, 0.5, -1.2),
        ray_lambda=1.15,
        observability_weight=0.9,
        input_view_iou=0.88,
    )

    handover = build_unloaded_continuum_handover(entity, state)
    assert handover.entity_id == "sponge"
    assert handover.strain_energy_j == 0.0
    assert len(handover.rest_positions_m) == 12
    assert len(handover.displacement_m) == 12
    assert len(handover.velocity_mps) == 12

    rest = np.asarray(handover.rest_positions_m, dtype=float)
    disp = np.asarray(handover.displacement_m, dtype=float)
    vel = np.asarray(handover.velocity_mps, dtype=float)
    posed = rest + disp

    expected_posed = rot.apply(rest) + np.asarray(state.position_m, dtype=float)
    np.testing.assert_allclose(posed, expected_posed, atol=1e-12)

    # Rigid isometry preserves all pairwise node distances (unloaded / zero elastic strain).
    rest_dists = np.linalg.norm(rest[:, None, :] - rest[None, :, :], axis=-1)
    posed_dists = np.linalg.norm(posed[:, None, :] - posed[None, :, :], axis=-1)
    np.testing.assert_allclose(posed_dists, rest_dists, atol=1e-12)

    # Rigid velocity field: u_dot = v + omega x (R X).
    expected_vel = np.asarray(state.linear_vel_mps, dtype=float) + np.cross(
        np.asarray(state.angular_vel_rps, dtype=float), rot.apply(rest)
    )
    np.testing.assert_allclose(vel, expected_vel, atol=1e-12)

    with pytest.raises(ValueError, match="does not match"):
        build_unloaded_continuum_handover(
            entity,
            HandoverState(entity_id="other", position_m=(0.0, 0.0, 0.0)),
        )

    # Box-corner fallback when ContinuumPartSpec is omitted.
    box_entity = EntitySpec(
        entity_id="pad",
        label="pad",
        parts=[
            PartSpec(
                part_id="pad_part",
                label="pad_part",
                constitutive=ConstitutiveKind.ELASTIC_SOLID,
                size_m=(0.06, 0.06, 0.02),
            )
        ],
    )
    box_handover = build_unloaded_continuum_handover(
        box_entity,
        HandoverState(entity_id="pad", position_m=(0.1, 0.2, 0.3), linear_vel_mps=(0.0, 0.0, -0.5)),
    )
    assert box_handover.strain_energy_j == 0.0
    assert len(box_handover.rest_positions_m) == 8
    np.testing.assert_allclose(
        np.asarray(box_handover.displacement_m),
        np.broadcast_to((0.1, 0.2, 0.3), (8, 3)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(box_handover.velocity_mps),
        np.broadcast_to((0.0, 0.0, -0.5), (8, 3)),
        atol=1e-12,
    )


def test_capability_gating_for_continuum_and_interface_surgery() -> None:
    cpu_cap = _make_capability(loaded_continuum=False, nonplanar_interface=False)
    full_cap = _make_capability(loaded_continuum=True, nonplanar_interface=True)

    # Continuum handover gating.
    assert gate_continuum_handover(cpu_cap, is_loaded=True) == ModeDecision(
        level=ActivationMode.L0_OOD,
        reason="Loaded continuum handover requires continuum_loaded_handover capability",
    )
    assert gate_continuum_handover(cpu_cap, is_loaded=False) == ModeDecision(
        level=ActivationMode.L2_BRIDGE,
        reason="Continuum handover supported",
    )
    assert gate_continuum_handover(full_cap, is_loaded=True) == ModeDecision(
        level=ActivationMode.L2_BRIDGE,
        reason="Continuum handover supported",
    )

    # Interface surgery gating.
    assert gate_interface_surgery(cpu_cap, is_nonplanar=True) == ModeDecision(
        level=ActivationMode.L0_OOD,
        reason="Non-planar interface surgery requires nonplanar_interface capability",
    )
    assert gate_interface_surgery(cpu_cap, is_nonplanar=False) == ModeDecision(
        level=ActivationMode.L2_BRIDGE,
        reason="Planar interface surgery supported",
    )
    assert gate_interface_surgery(full_cap, is_nonplanar=True) == ModeDecision(
        level=ActivationMode.L2_BRIDGE,
        reason="Planar interface surgery supported",
    )
