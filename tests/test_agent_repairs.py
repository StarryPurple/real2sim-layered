from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real2sim_layered.agent.handover import (
    compute_despiked_angular_velocity,
    read_session_diagnostics,
    run_clearance_and_inject,
)
from real2sim_layered.agent.orchestrator import execute_factorized_scene
from real2sim_layered.agent.ray_contact import (
    _floor_feasible_range,
    _scale_entity_keyframes_on_ray,
    resolve_ray_consistent_contacts,
)
from real2sim_layered.agent.refiner import is_physically_consistent
from real2sim_layered.agent.worthiness import entity_diagnostics, evaluate_entity_worthiness
from real2sim_layered.schemas import (
    ActivationMode,
    BackendCapabilitySpec,
    CameraDepthBundle,
    CameraSpec,
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    ForcingKind,
    HandoverState,
    HandoverWindow,
    KeyframePose,
    MechanicalDomainKind,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    ObservabilityKind,
    PartSpec,
    PhysicsDiagnostics,
    PipelineProfile,
    SceneEventKind,
    StiffnessTier,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.schemas.pipeline import (
    AdvanceResult,
    BackendArtifact,
    DistanceQuery,
    DistanceResult,
    DistanceStatus,
    PhysicsSessionProtocol,
    ReasonerProfile,
    TimeInterval,
)
from real2sim_layered.sim.registry import BackendRegistry
from real2sim_layered.tools import vlm


def _entity(identity: str, position: Vec3 = (0.2, 0.0, 0.1)) -> EntitySpec:
    return EntitySpec(
        entity_id=identity,
        label=identity,
        parts=[PartSpec(part_id=identity, label=identity, size_m=(0.1, 0.1, 0.1))],
        keyframes=[KeyframePose(frame_idx=frame, position=position) for frame in (0, 2, 4)],
    )


def _scene() -> FactorizedSceneIR:
    driver, target = _entity("driver"), _entity("target", (0.5, 0.0, 0.05))
    driver.is_kinematic_carrier = True
    return FactorizedSceneIR(
        case_token="repairs",
        num_frames=12,
        fps=20.0,
        entities=[driver, target],
        constraints=[
            MechanicsConstraintSpec(
                constraint_id="coupling",
                kind=MechanicsConstraintKind.BILATERAL_COUPLING,
                part_a="driver",
                part_b="target",
                active_from_frame=2,
            )
        ],
    )


def _depth() -> CameraDepthBundle:
    return CameraDepthBundle(
        estimator_id="calibrated",
        camera=CameraSpec(name="input", position=(0.0, -1.0, 1.0)),
    )


class RepairSession(PhysicsSessionProtocol):
    def __init__(self, ir: FactorizedSceneIR, backend: RepairBackend) -> None:
        self.ir = ir
        self.backend = backend
        self.clock = 0.0
        self.states: dict[str, HandoverState] = {}
        self.collisions: dict[tuple[str, str], bool] = {}
        self.constraints: dict[str, bool] = {}
        self.advances: list[float] = []
        self.intervals: list[TimeInterval] = []

    @property
    def backend_id(self) -> str:
        return "repair"

    @property
    def time_s(self) -> float:
        return self.clock

    def advance_to(self, time_s: float) -> AdvanceResult:
        assert time_s >= self.clock
        steps = round((time_s - self.clock) / 0.002)
        self.advances.append(time_s)
        self.clock = time_s
        return AdvanceResult(requested_time_s=time_s, reached_time_s=time_s, steps_taken=steps)

    def step(self, num_steps: int = 1) -> None:
        raise AssertionError(f"step must not drive orchestration: {num_steps}")

    def snapshot(self) -> Any:
        return copy.deepcopy((self.clock, self.states, self.collisions, self.constraints))

    def restore(self, snap: Any) -> None:
        self.clock, self.states, self.collisions, self.constraints = copy.deepcopy(snap)

    def set_constraint_active(self, constraint_id: str, active: bool) -> None:
        self.constraints[constraint_id] = active

    def set_pair_collision(self, part_a: str, part_b: str, enabled: bool) -> None:
        self.collisions[part_a, part_b] = enabled

    def pair_signed_distance(self, part_a: str, part_b: str) -> float:
        raise AssertionError(f"use structured query: {part_a}, {part_b}")

    def probe_distance(self, query: DistanceQuery) -> DistanceResult:
        self.backend.queries.append(query)
        return self.backend.distance(query)

    def inject_state(self, state: HandoverState) -> None:
        self.states[state.entity_id] = state

    def read_diagnostics(self, num_steps: TimeInterval | int) -> PhysicsDiagnostics:
        assert isinstance(num_steps, TimeInterval)
        self.intervals.append(num_steps)
        replay = all(entity.is_kinematic_carrier for entity in self.ir.entities)
        return PhysicsDiagnostics(
            backend_id=self.backend_id,
            num_steps=max(1, round(self.time_s / 0.002)),
            stable=True,
            scale_normalized_max_pen=0.0 if replay else self.backend.rigid_pen,
            flex_scale_normalized_max_pen=self.backend.flex_pen,
            per_entity_max_pen=self.backend.replay_entity_pen
            if replay
            else self.backend.entity_pen,
        )

    def export_artifacts(self) -> tuple[BackendArtifact, ...]:
        return ()

    def render_views(
        self, cameras: list[CameraSpec], frame_indices: list[int]
    ) -> dict[str, list[np.ndarray]]:
        raise NotImplementedError((cameras, frame_indices))


class RepairBackend:
    def __init__(self) -> None:
        self.capability = BackendCapabilitySpec(
            backend_id="repair",
            supported_constitutive=frozenset(ConstitutiveKind),
            supported_constraints=frozenset(MechanicsConstraintKind),
        )
        self.queries: list[DistanceQuery] = []
        self.sessions: list[RepairSession] = []
        self.entity_pen: dict[str, float] = {}
        self.replay_entity_pen: dict[str, float] = {}
        self.rigid_pen = 0.0
        self.flex_pen = 0.0
        self.distance: Callable[[DistanceQuery], DistanceResult] = lambda _: DistanceResult(
            status=DistanceStatus.EXACT,
            distance_m=0.1,
        )

    def compile(self, ir: FactorizedSceneIR) -> RepairSession:
        session = RepairSession(ir, self)
        self.sessions.append(session)
        return session


def _execute(ir: FactorizedSceneIR, backend: RepairBackend, num_steps: int = 12):
    registry = BackendRegistry()
    registry.register(backend)
    profile = PipelineProfile(
        profile_name="repairs",
        mask_tracker="mask",
        asset_lifter="lifter",
        part_decomposer="parts",
        reasoner=ReasonerProfile(plugin_id="reasoner"),
        physics_backend="repair",
        visual_renderer="renderer",
    )
    return execute_factorized_scene(ir, profile, registry, num_steps=num_steps)


@pytest.mark.parametrize(
    ("constitutive", "domain"),
    [
        (ConstitutiveKind.ELASTIC_SOLID, MechanicalDomainKind.SOLID),
        (ConstitutiveKind.FLEXIBLE_1D_2D, MechanicalDomainKind.SHELL),
    ],
)
@pytest.mark.parametrize(
    ("tier", "modulus"),
    [
        (StiffnessTier.SOFT, 1.5e4),
        (StiffnessTier.MEDIUM, 8e4),
        (StiffnessTier.STIFF, 3e5),
    ],
)
def test_deformable_domains_have_no_solver_grid(constitutive, domain, tier, modulus) -> None:
    part = PartSpec(part_id="part", label="part", constitutive=constitutive, stiffness_tier=tier)
    normalized = vlm._normalize_part_spec(part, "object", ["object"])
    assert normalized.continuum is None
    material = normalized.mechanical_domain
    assert material is not None
    assert material.domain_kind == domain
    assert material.young_modulus_pa == modulus
    assert not {"grid_counts", "spacing_m", "radius_m"} & material.model_dump().keys()


def test_explicit_legacy_discretization_is_preserved() -> None:
    part = PartSpec(
        part_id="part",
        label="part",
        constitutive=ConstitutiveKind.ELASTIC_SOLID,
        continuum=ContinuumPartSpec(),
    )
    assert vlm._normalize_part_spec(part, "object", ["object"]).continuum == part.continuum


def test_grounding_keeps_six_dof_ray_positions_and_sixteen_samples() -> None:
    ir, depth = _scene(), _depth()
    positions = [(frame, (0.02 * frame, 0.1, -0.2)) for frame in range(31)]
    orientations = [
        (frame, tuple(Rotation.from_euler("z", frame * 0.1).as_quat(scalar_first=True)))
        for frame in range(31)
    ]
    depth.positions_3d_by_instance = {"driver": positions}
    depth.orientations_3d_by_instance = {"driver": orientations}
    grounded = vlm._ground_keyframes_from_depth(ir, depth)
    poses = grounded.entities[0].keyframes
    assert len(poses) == 16
    assert (poses[0].frame_idx, poses[-1].frame_idx) == (0, 30)
    for pose in poses:
        assert pose.position == dict(positions)[pose.frame_idx]
        assert pose.quat_wxyz == dict(orientations)[pose.frame_idx]
        assert pose.position[2] < depth.floor_z_m
    assert ir.entities[0].keyframes[0].position != poses[0].position


def test_prompt_digest_includes_compact_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    original = vlm.factorized_prompt_digest()
    monkeypatch.setattr(vlm, "_COMPACT_IR_CONTRACT", vlm._COMPACT_IR_CONTRACT + " physical domain")
    assert vlm.factorized_prompt_digest() != original


def test_depth_orientation_is_normalized_and_missing_samples_use_identity() -> None:
    ir, depth = _scene(), _depth()
    depth.positions_3d_by_instance = {"driver": [(0, (0, 0, 0.1)), (2, (0, 0, 0.2))]}
    depth.orientations_3d_by_instance = {"driver": [(0, (2.0, 0.0, 0.0, 2.0))]}
    poses = vlm._ground_keyframes_from_depth(ir, depth).entities[0].keyframes
    assert poses[0].quat_wxyz == pytest.approx((2**-0.5, 0, 0, 2**-0.5))
    assert poses[1].quat_wxyz == (1.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("kind", "event"),
    [
        (MechanicsConstraintKind.BILATERAL_COUPLING, SceneEventKind.GRASP_RELEASE),
        (MechanicsConstraintKind.COHESIVE_INTERFACE, SceneEventKind.FISSION_SPLIT),
    ],
)
def test_release_synthesis_is_timed_and_idempotent(kind, event) -> None:
    ir = _scene()
    ir.constraints[0].kind = kind
    ir.constraints[0].persistent = False
    ir.constraints[0].release_frame = 4
    normalized = vlm._normalize_ir_mechanics(ir)
    assert len(normalized.handover_windows) == len(normalized.events) == 1
    assert normalized.handover_windows[0].constraint_to_release == "coupling"
    assert normalized.handover_windows[0].start_frame == 4
    assert normalized.events[0].kind == event
    assert normalized.events[0].time_s == 4 / ir.fps
    assert vlm._normalize_ir_mechanics(normalized) == normalized


def test_persistent_coupling_does_not_synthesize_release() -> None:
    ir = _scene()
    ir.constraints[0].persistent = True
    ir.constraints[0].release_frame = 4
    normalized = vlm._normalize_ir_mechanics(ir)
    assert not normalized.handover_windows
    assert not normalized.events


def test_telemetry_uses_actual_fps_and_needs_three_samples() -> None:
    ir = _scene()
    entity = ir.entities[0]
    entity.keyframes = [
        KeyframePose(frame_idx=frame, position=(0, 0, 2 - 4.905 * (frame / ir.fps) ** 2))
        for frame in (0, 1, 2)
    ]
    telemetry = vlm._motion_telemetry(ir)["driver"]
    assert telemetry["vertical_acceleration_mps2"] == pytest.approx(-9.81)
    assert telemetry["free_fall"]
    entity.keyframes.pop()
    assert vlm._motion_telemetry(ir)["driver"]["vertical_acceleration_mps2"] is None


def test_rotated_height_and_other_entity_support() -> None:
    ir = _scene()
    base, top = ir.entities
    base.parts[0].size_m = (0.4, 0.2, 0.1)
    quat = tuple(Rotation.from_euler("y", math.pi / 2).as_quat(scalar_first=True))
    base.keyframes = [KeyframePose(frame_idx=0, position=(0, 0, 0.2), quat_wxyz=quat)]
    top.keyframes = [KeyframePose(frame_idx=0, position=(0, 0, 0.45))]
    telemetry = vlm._motion_telemetry(ir)
    assert telemetry["driver"]["unsupported_frames"] == []
    assert telemetry["target"]["entity_supported_frames"] == [0]
    assert telemetry["target"]["unsupported_frames"] == []


def test_ray_scaling_never_clamps_z() -> None:
    entity, depth = _entity("object"), _depth()
    before = np.asarray([pose.position for pose in entity.keyframes])
    camera = np.asarray(depth.camera.position)
    _scale_entity_keyframes_on_ray(entity, camera, 1.4)
    for pose, original in zip(entity.keyframes, before, strict=True):
        assert (
            np.linalg.norm(np.cross(np.asarray(pose.position) - camera, original - camera)) < 1e-6
        )
        assert pose.position[2] < 0


def test_floor_interval_intersects_every_keyframe() -> None:
    entity, depth = _entity("object"), _depth()
    entity.keyframes[-1].position = (0.2, 0, 0.02)
    bounds = _floor_feasible_range(entity, np.asarray(depth.camera.position), 0.0)
    assert bounds is not None
    assert bounds[1] == pytest.approx(0.995 / 0.98)
    _scale_entity_keyframes_on_ray(entity, np.asarray(depth.camera.position), bounds[1])
    assert min(pose.position[2] for pose in entity.keyframes) >= 0.005 - 1e-12


def test_injected_backend_resolves_penetration_at_activation_and_leaves_bystander() -> None:
    ir, depth, backend = _scene(), _depth(), RepairBackend()
    for pose in ir.entities[0].keyframes:
        pose.position = (0.19 + pose.frame_idx * 0.005, 0, 0.1)
        pose.quat_wxyz = tuple(
            Rotation.from_euler("z", pose.frame_idx * 0.1).as_quat(scalar_first=True)
        )
    ir.entities.append(_entity("bystander", (2, 2, 0.05)))
    original = ir.model_copy(deep=True)
    backend.distance = lambda query: (
        DistanceResult(
            status=DistanceStatus.EXACT,
            distance_m=query.candidate_pos_a[0] - 0.22,
        )
        if query.candidate_pos_a
        else DistanceResult(status=DistanceStatus.UNSUPPORTED)
    )
    result = resolve_ray_consistent_contacts(ir, depth, backend=backend)
    assert result.resolved_pairs
    assert not result.residual_diagnostics
    assert result.ir.entities[0].keyframes[1].position[0] >= 0.22
    assert result.ir.entities[0].keyframes[1].position[0] == pytest.approx(0.22, abs=1e-7)
    camera = np.asarray(depth.camera.position)
    for before, after in zip(
        ir.entities[0].keyframes, result.ir.entities[0].keyframes, strict=True
    ):
        assert (
            np.linalg.norm(
                np.cross(np.asarray(before.position) - camera, np.asarray(after.position) - camera)
            )
            < 1e-6
        )
    assert result.ir.entities[-1] == ir.entities[-1]
    assert ir == original
    assert all(
        query.time_s == 2 / ir.fps
        and query.candidate_quat_a is not None
        and np.allclose(query.candidate_quat_a, ir.entities[0].keyframes[1].quat_wxyz)
        for query in backend.queries
    )
    assert all(
        query.candidate_pos_a is not None and query.candidate_pos_a[2] >= 0.005 - 1e-12
        for query in backend.queries
    )


def test_infeasible_floor_reports_residual_without_editing_poses() -> None:
    ir, depth, backend = _scene(), _depth(), RepairBackend()
    depth.camera.position = (0, -1, -0.1)
    for pose in ir.entities[0].keyframes:
        pose.position = (0.2, 0, -0.2)
    result = resolve_ray_consistent_contacts(ir, depth, backend=backend)
    assert result.ir == ir
    assert "floor" in result.residual_diagnostics[0]
    assert not backend.queries


def test_no_floor_feasible_nonpenetrating_solution_preserves_ir() -> None:
    ir, depth, backend = _scene(), _depth(), RepairBackend()
    backend.distance = lambda _: DistanceResult(status=DistanceStatus.EXACT, distance_m=-0.1)
    result = resolve_ray_consistent_contacts(ir, depth, backend=backend)
    assert result.ir == ir
    assert "no nonpenetrating" in result.residual_diagnostics[0]


def test_unsupported_distance_is_not_contact_or_clearance() -> None:
    ir, depth, backend = _scene(), _depth(), RepairBackend()
    backend.distance = lambda _: DistanceResult(status=DistanceStatus.UNSUPPORTED, distance_m=None)
    result = resolve_ray_consistent_contacts(ir, depth, backend=backend)
    assert result.ir == ir
    assert "unsupported" in result.residual_diagnostics[0]
    session = backend.compile(ir)
    before = session.snapshot()
    window = HandoverWindow(window_id="release", entity_ids=["target"], start_frame=2, end_frame=4)
    accepted, steps = run_clearance_and_inject(
        session,
        window,
        HandoverState(entity_id="target", position_m=(0, 0, 0.2)),
        part_a="driver",
        part_b="target",
    )
    assert not accepted
    assert steps == 0
    assert session.snapshot() == before


def test_unrelated_moving_bystander_is_not_a_contact_candidate() -> None:
    ir, depth, backend = _scene(), _depth(), RepairBackend()
    ir.constraints = []
    for pose in ir.entities[0].keyframes:
        pose.position = (0.2 + pose.frame_idx * 0.02, 0, 0.1)
    for pose in ir.entities[1].keyframes:
        pose.position = (0.22 - pose.frame_idx * 0.02, 0, 0.1)
    result = resolve_ray_consistent_contacts(ir, depth, backend=backend)
    assert result.ir == ir
    assert not backend.queries


def test_real_angular_velocity_and_bounded_bridge_verdict() -> None:
    ir, backend = _scene(), RepairBackend()
    target = ir.entities[1]
    for pose in target.keyframes:
        pose.quat_wxyz = tuple(
            Rotation.from_euler("z", pose.frame_idx / ir.fps).as_quat(scalar_first=True)
        )
    ir.handover_windows = [
        HandoverWindow(
            window_id="release",
            entity_ids=["target"],
            start_frame=2,
            end_frame=4,
            constraint_to_release="coupling",
        )
    ]
    result = _execute(ir, backend)
    assert result.handover_states[0].angular_vel_rps == pytest.approx((0, 0, 1))
    bridge = next(
        verdict for verdict in result.verdicts if verdict.committed_mode == ActivationMode.L2_BRIDGE
    )
    assert (bridge.start_frame, bridge.end_frame) == (2, 4)
    assert result.committed_modes["target"] == ActivationMode.L3_AUTONOMOUS
    assert backend.sessions[0].advances[0] == 2 / ir.fps
    assert compute_despiked_angular_velocity(
        [pose.quat_wxyz for pose in target.keyframes],
        [pose.frame_idx / ir.fps for pose in target.keyframes],
    ) == pytest.approx((0, 0, 1))


def test_advance_to_is_the_only_live_integration_driver() -> None:
    ir, backend = _scene(), RepairBackend()
    _execute(ir, backend, num_steps=10)
    for session in backend.sessions:
        assert session.advances == [9 / ir.fps]
        assert session.time_s == 9 / ir.fps
        assert len(session.intervals) == 1
        assert session.intervals[0].end_s == session.time_s


def test_per_entity_loss_does_not_smear_worst_body_penetration() -> None:
    ir, backend = _scene(), RepairBackend()
    ir.constraints = []
    ir.entities[0].is_kinematic_carrier = False
    for pose in ir.entities[0].keyframes:
        pose.position = (-1, 0, 0.05)
    backend.rigid_pen = 0.5
    backend.entity_pen = {"driver": 0.5, "target": 0.0}
    backend.replay_entity_pen = {"driver": 0.3, "target": 0.0}
    result = _execute(ir, backend)
    verdicts = {verdict.entity_id: verdict for verdict in result.verdicts}
    assert verdicts["driver"].physics_loss == pytest.approx(0.5)
    assert verdicts["driver"].kinematic_loss == pytest.approx(0.3)
    assert verdicts["target"].physics_loss == 0.0
    assert verdicts["target"].delta_phys == 0.0
    assert result.committed_modes["driver"] == ActivationMode.L0_INFEASIBLE
    assert result.committed_modes["target"] == ActivationMode.L3_AUTONOMOUS


def test_soft_deflection_has_separate_threshold_and_zero_loss_activation() -> None:
    entity = _entity("soft")
    entity.parts[0].constitutive = ConstitutiveKind.ELASTIC_SOLID
    diag = PhysicsDiagnostics(
        backend_id="repair",
        num_steps=1,
        stable=True,
        flex_scale_normalized_max_pen=0.12,
        per_entity_max_pen={"soft": 0.12},
    )
    assert is_physically_consistent(entity_diagnostics(diag, entity))[0]
    verdict = evaluate_entity_worthiness(
        entity, n1_reachable=True, has_physical_trigger=True, kinematic_loss=0.0, physics_loss=0.0
    )
    assert verdict.committed_mode == ActivationMode.L3_AUTONOMOUS
    diag.flex_scale_normalized_max_pen = 0.21
    assert not is_physically_consistent(diag)[0]


def test_legacy_diagnostic_reader_does_not_advance_live_state() -> None:
    class LegacySession(RepairSession):
        def read_diagnostics(self, num_steps: TimeInterval | int) -> PhysicsDiagnostics:
            if not isinstance(num_steps, int):
                raise TypeError("legacy step count required")
            self.clock += num_steps * 0.002
            return PhysicsDiagnostics(backend_id=self.backend_id, num_steps=num_steps, stable=True)

    session = LegacySession(_scene(), RepairBackend())
    before = session.snapshot()
    diag = read_session_diagnostics(session, 10)
    assert session.snapshot() == before
    assert "live session restored" in diag.notes[0]


def test_bridge_remains_active_only_when_horizon_ends_inside_window() -> None:
    ir, backend = _scene(), RepairBackend()
    ir.handover_windows = [
        HandoverWindow(
            window_id="release",
            entity_ids=["target"],
            start_frame=2,
            end_frame=4,
            constraint_to_release="coupling",
        )
    ]
    result = _execute(ir, backend, num_steps=4)
    assert result.committed_modes["target"] == ActivationMode.L2_BRIDGE
    verdict = next(item for item in result.verdicts if item.entity_id == "target")
    assert (verdict.start_frame, verdict.end_frame) == (2, 3)


def test_clearance_advances_absolute_time_without_diagnostic_steps() -> None:
    ir, backend = _scene(), RepairBackend()
    backend.distance = lambda query: DistanceResult(
        status=DistanceStatus.EXACT,
        distance_m=0.01 if query.time_s >= 0.004 else -0.01,
    )
    session = backend.compile(ir)
    window = HandoverWindow(
        window_id="release",
        entity_ids=["target"],
        start_frame=2,
        end_frame=4,
        max_clearance_steps=3,
    )
    accepted, steps = run_clearance_and_inject(
        session,
        window,
        HandoverState(entity_id="target", position_m=(0, 0, 0.2)),
        part_a="driver",
        part_b="target",
    )
    assert accepted
    assert steps == 2
    assert session.advances == [0.002, 0.004]
    assert session.time_s == 0.004
    assert session.collisions["driver", "target"]


def test_contact_only_below_floor_is_not_accepted() -> None:
    ir, depth, backend = _scene(), _depth(), RepairBackend()
    backend.distance = lambda query: (
        DistanceResult(
            status=DistanceStatus.EXACT,
            distance_m=query.candidate_pos_a[0] - 0.25,
        )
        if query.candidate_pos_a
        else DistanceResult(status=DistanceStatus.UNSUPPORTED)
    )
    result = resolve_ray_consistent_contacts(ir, depth, backend=backend)
    assert result.ir == ir
    assert "no nonpenetrating" in result.residual_diagnostics[0]


def test_clearance_past_handover_window_rolls_back() -> None:
    ir, backend = _scene(), RepairBackend()
    backend.distance = lambda query: DistanceResult(
        status=DistanceStatus.EXACT,
        distance_m=0.01 if query.time_s > 0.1 else -0.01,
    )
    ir.handover_windows = [
        HandoverWindow(
            window_id="release",
            entity_ids=["target"],
            start_frame=2,
            end_frame=2,
            constraint_to_release="coupling",
        )
    ]
    result = _execute(ir, backend)
    assert result.committed_modes["target"] == ActivationMode.L0_INFEASIBLE
    assert not result.handover_states
    assert not backend.sessions[0].states


def test_worthiness_rejects_visible_l3_trajectory_collapse_and_keeps_true_fall() -> None:
    """Hovering/hand-held entities that fall away under L3 must abstain; true falls commit L3."""
    from real2sim_layered.sim.backends.mujoco import MuJoCoBackend
    from real2sim_layered.sim.registry import BackendRegistry

    def _run_mj(ir: FactorizedSceneIR) -> Any:
        registry = BackendRegistry()
        registry.register(MuJoCoBackend())
        profile = PipelineProfile(
            profile_name="mj_test",
            mask_tracker="mask",
            asset_lifter="lifter",
            part_decomposer="parts",
            reasoner=ReasonerProfile(plugin_id="reasoner"),
            physics_backend="mujoco",
            visual_renderer="renderer",
        )
        return execute_factorized_scene(ir, profile, registry, num_steps=10)

    # Stationary object observed at z=0.25m above floor_z=0 (e.g., hand-held or raised platform).
    hovering_ir = FactorizedSceneIR(
        case_token="hover_case",
        num_frames=10,
        fps=10.0,
        floor_z_m=0.0,
        entities=[
            EntitySpec(
                entity_id="held_obj",
                label="held object",
                forcing=ForcingKind.AUTONOMOUS,
                observability=ObservabilityKind.FULLY_VISIBLE,
                is_kinematic_carrier=False,
                parts=[
                    PartSpec(
                        part_id="held_obj_body",
                        label="held object body",
                        size_m=(0.08, 0.08, 0.08),
                        mass_kg=0.1,
                    )
                ],
                keyframes=[
                    KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.25)),
                    KeyframePose(frame_idx=9, position=(0.0, 0.0, 0.25)),
                ],
            )
        ],
    )
    hover_res = _run_mj(hovering_ir)
    assert hover_res.diagnostics is not None
    assert hover_res.diagnostics.per_entity_traj_err_norm["held_obj"] > 0.8
    assert hover_res.committed_modes["held_obj"] == ActivationMode.L0_LOW_GAIN

    # Same object observed actually falling under gravity along z(t) = max(0.04, 0.25 - 0.5*9.81*t^2).
    falling_kfs = [
        KeyframePose(
            frame_idx=f,
            position=(0.0, 0.0, max(0.04, 0.25 - 0.5 * 9.81 * (f / 10.0) ** 2)),
        )
        for f in range(10)
    ]
    falling_ir = hovering_ir.model_copy(
        update={
            "case_token": "fall_case",
            "entities": [
                hovering_ir.entities[0].model_copy(update={"keyframes": falling_kfs}),
            ],
        },
        deep=True,
    )
    fall_res = _run_mj(falling_ir)
    assert fall_res.diagnostics is not None
    assert fall_res.diagnostics.per_entity_traj_err_norm["held_obj"] < 0.35
    assert fall_res.committed_modes["held_obj"] == ActivationMode.L3_AUTONOMOUS

    # Enclosed/unobserved entity (w_vis = 0) ignores visual trajectory drift and relies on physics.
    occluded_ir = hovering_ir.model_copy(
        update={
            "case_token": "occ_case",
            "entities": [
                hovering_ir.entities[0].model_copy(
                    update={"observability": ObservabilityKind.ENCLOSED_UNOBSERVED}
                ),
            ],
        },
        deep=True,
    )
    occ_res = _run_mj(occluded_ir)
    assert occ_res.committed_modes["held_obj"] == ActivationMode.L3_AUTONOMOUS
