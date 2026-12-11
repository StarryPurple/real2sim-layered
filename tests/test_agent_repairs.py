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
from real2sim_layered.agent.orchestrator import (
    _check_observation_consistency,
    _diagnostic_loss,
    _has_physical_trigger,
    _run_replay,
    build_committed_execution_ir,
    execute_factorized_scene,
    recheck_committed_execution,
)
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
    EntityLocalDiagnostics,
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
    SupportState,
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
            per_entity_traj_err_norm={
                entity.entity_id: 0.0
                for entity in self.ir.entities
                if not entity.is_kinematic_carrier
            },
            per_entity_obs_samples={
                entity.entity_id: max(1, len(entity.keyframes))
                for entity in self.ir.entities
                if not entity.is_kinematic_carrier
            },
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
    target.keyframes = [
        KeyframePose(
            frame_idx=frame,
            position=(0.5 + 0.02 * frame, 0.0, 0.05),
            quat_wxyz=tuple(Rotation.from_euler("z", frame / ir.fps).as_quat(scalar_first=True)),
        )
        for frame in (0, 2, 4)
    ]
    backend.replay_entity_pen = {"target": 0.08}
    backend.entity_pen = {"target": 0.0}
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
    assert result.committed_modes["target"] == ActivationMode.L0_LOW_GAIN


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
    verdict_unknown = evaluate_entity_worthiness(
        entity, n1_reachable=True, has_physical_trigger=True, kinematic_loss=0.0, physics_loss=0.0
    )
    assert verdict_unknown.committed_mode == ActivationMode.L0_UNVERIFIABLE
    verdict_gain = evaluate_entity_worthiness(
        entity,
        n1_reachable=True,
        has_physical_trigger=True,
        obs_consistent=True,
        kinematic_loss=0.10,
        physics_loss=0.01,
    )
    assert verdict_gain.committed_mode == ActivationMode.L3_AUTONOMOUS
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

    # Enclosed/unobserved entity without physical trigger stays conservative (L0_LOW_GAIN) rather than blindly promoting L3.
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
    assert occ_res.committed_modes["held_obj"] == ActivationMode.L0_LOW_GAIN


def test_unknown_support_stationary_platform_gets_zero_replay_floating_and_no_jitter_trigger() -> (
    None
):
    """Static elevated object with UNKNOWN support must not eat replay floating penalty or jitter N3."""
    gingerbread = EntitySpec(
        entity_id="gingerbread",
        label="gingerbread",
        forcing=ForcingKind.AUTONOMOUS,
        observability=ObservabilityKind.FULLY_VISIBLE,
        support_state=SupportState.UNKNOWN,
        parts=[PartSpec(part_id="gb_body", label="gb_body", size_m=(0.08, 0.08, 0.10))],
        keyframes=[
            KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.30)),
            # Sub-centimeter tracking jitter (< 0.015 m) on an unmodeled raised platform.
            KeyframePose(frame_idx=5, position=(0.004, -0.003, 0.302)),
            KeyframePose(frame_idx=10, position=(0.002, 0.002, 0.298)),
        ],
    )
    ir = FactorizedSceneIR(
        case_token="static_platform_0017",
        num_frames=11,
        fps=10.0,
        floor_z_m=0.0,
        entities=[gingerbread],
    )
    assert not _has_physical_trigger(ir, gingerbread)

    replay_diag = _run_replay(ir, RepairBackend(), num_steps=11)
    assert replay_diag.execution_stage == "replay_baseline"
    assert replay_diag.floating_ratio == 0.0
    assert replay_diag.per_entity_floating_ratio["gingerbread"] == 0.0
    assert replay_diag.per_entity_diagnostics["gingerbread"].floating_ratio == 0.0
    assert _diagnostic_loss(replay_diag, ObservabilityKind.FULLY_VISIBLE) == 0.0

    # Even if a synthetic replay diagnostic sets floating_ratio=1.0 under UNKNOWN support,
    # _diagnostic_loss must not charge unmodeled support as a confirmed violation.
    synthetic_replay = PhysicsDiagnostics(
        backend_id="repair",
        num_steps=10,
        stable=True,
        execution_stage="replay_baseline",
        floating_ratio=1.0,
        per_entity_diagnostics={
            "gingerbread": EntityLocalDiagnostics(
                floating_ratio=1.0, support_state=SupportState.UNKNOWN
            )
        },
    )
    assert _diagnostic_loss(synthetic_replay, ObservabilityKind.FULLY_VISIBLE) == 0.0

    # Disproved support IS a confirmed replay floating violation and physical trigger.
    disproved = gingerbread.model_copy(update={"support_state": SupportState.DISPROVED})
    ir_disproved = ir.model_copy(update={"entities": [disproved]})
    assert _has_physical_trigger(ir_disproved, disproved)
    disproved_replay = _run_replay(ir_disproved, RepairBackend(), num_steps=11)
    assert disproved_replay.per_entity_floating_ratio["gingerbread"] == 1.0
    assert disproved_replay.per_entity_diagnostics["gingerbread"].floating_ratio == 1.0


def test_local_diagnostics_decontaminate_unrelated_floating_and_penetration() -> None:
    """An unrelated floating/penetrating entity must not pollute a clean entity's loss or verdict."""
    clean = _entity("clean", (0.0, 0.0, 0.05))
    clean.keyframes = [
        KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.05)),
        KeyframePose(frame_idx=4, position=(0.10, 0.0, 0.05)),
    ]
    polluter = _entity("polluter", (0.8, 0.0, 0.50))
    polluter.support_state = SupportState.DISPROVED

    clean_local = EntityLocalDiagnostics(
        max_pen_norm=0.0,
        flex_max_pen_norm=0.0,
        floating_ratio=0.0,
        pos_err_norm=0.05,
        rot_err_rad=0.10,
        observed_samples=4,
        support_state=SupportState.OBSERVED,
    )
    bad_local = EntityLocalDiagnostics(
        max_pen_norm=0.65,
        flex_max_pen_norm=0.40,
        floating_ratio=1.0,
        pos_err_norm=2.5,
        rot_err_rad=2.8,
        observed_samples=4,
        support_state=SupportState.DISPROVED,
    )
    solo_diag = PhysicsDiagnostics(
        backend_id="mujoco",
        num_steps=10,
        stable=True,
        fatal_error=False,
        scale_normalized_max_pen=0.0,
        floating_ratio=0.0,
        per_entity_diagnostics={"clean": clean_local},
    )
    mixed_diag = PhysicsDiagnostics(
        backend_id="mujoco",
        num_steps=10,
        stable=False,
        fatal_error=False,
        scale_normalized_max_pen=0.65,
        flex_scale_normalized_max_pen=0.40,
        floating_ratio=0.95,
        per_entity_diagnostics={"clean": clean_local, "polluter": bad_local},
    )

    solo_clean = entity_diagnostics(solo_diag, clean)
    mixed_clean = entity_diagnostics(mixed_diag, clean)
    assert is_physically_consistent(mixed_clean)[0]
    assert mixed_clean.floating_ratio == 0.0
    assert mixed_clean.scale_normalized_max_pen == 0.0
    assert _diagnostic_loss(mixed_clean, clean.observability) == pytest.approx(
        _diagnostic_loss(solo_clean, clean.observability)
    )
    assert _check_observation_consistency(clean, mixed_clean) is True

    mixed_polluter = entity_diagnostics(mixed_diag, polluter)
    assert not is_physically_consistent(mixed_polluter)[0]
    assert _check_observation_consistency(polluter, mixed_polluter) is False

    # Global fatal_error MUST still mark every entity fatally inconsistent.
    fatal_diag = mixed_diag.model_copy(update={"fatal_error": True})
    assert not is_physically_consistent(entity_diagnostics(fatal_diag, clean))[0]


def test_missing_observation_samples_are_never_treated_as_zero_error() -> None:
    """observed_samples=0 / pos_err_norm=None must remain None and never silently pass as 0 error."""
    visible_entity = _entity("vis", (0.0, 0.0, 0.05))
    visible_entity.keyframes = [
        KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.05)),
        KeyframePose(frame_idx=10, position=(0.20, 0.0, 0.05)),
    ]
    missing_local = EntityLocalDiagnostics(
        max_pen_norm=0.0,
        floating_ratio=0.0,
        pos_err_norm=None,
        rot_err_rad=None,
        observed_samples=0,
        support_state=SupportState.OBSERVED,
    )
    diag = PhysicsDiagnostics(
        backend_id="mujoco",
        num_steps=10,
        stable=True,
        per_entity_diagnostics={"vis": missing_local},
    )
    scoped = entity_diagnostics(diag, visible_entity)
    assert scoped.per_entity_traj_err_norm == {}
    assert scoped.per_entity_rot_err_rad == {}
    assert scoped.per_entity_obs_samples == {"vis": 0}
    assert _check_observation_consistency(visible_entity, scoped) is None

    # End-to-end with a backend emitting per_entity_diagnostics with observed_samples=0:
    # fully visible entity with >=2 keyframes must NOT be promoted to L3_AUTONOMOUS.
    class MissingObsSession(RepairSession):
        def read_diagnostics(self, num_steps: TimeInterval | int) -> PhysicsDiagnostics:
            assert isinstance(num_steps, TimeInterval)
            self.intervals.append(num_steps)
            replay = all(entity.is_kinematic_carrier for entity in self.ir.entities)
            return PhysicsDiagnostics(
                backend_id=self.backend_id,
                num_steps=max(1, round(self.time_s / 0.002)),
                stable=True,
                scale_normalized_max_pen=0.1 if replay else 0.0,
                per_entity_diagnostics={
                    "vis": EntityLocalDiagnostics(
                        max_pen_norm=0.1 if replay else 0.0,
                        observed_samples=0,
                        pos_err_norm=None,
                    )
                },
            )

    class MissingObsBackend(RepairBackend):
        def compile(self, ir: FactorizedSceneIR) -> RepairSession:
            session = MissingObsSession(ir, self)
            self.sessions.append(session)
            return session

    ir = FactorizedSceneIR(
        case_token="missing_obs", num_frames=12, fps=10.0, entities=[visible_entity]
    )
    res = _execute(ir, MissingObsBackend(), num_steps=12)
    assert res.verdicts[0].obs_consistent is None
    assert res.committed_modes["vis"] == ActivationMode.L0_UNVERIFIABLE


def test_observation_consistency_checks_rotation_and_observability_tiers() -> None:
    """Rotation error contributes to both _diagnostic_loss and _check_observation_consistency."""
    ent = _entity("cube", (0.0, 0.0, 0.05))
    good_pos_bad_rot = PhysicsDiagnostics(
        backend_id="mujoco",
        num_steps=10,
        stable=True,
        per_entity_diagnostics={
            "cube": EntityLocalDiagnostics(
                pos_err_norm=0.10,
                rot_err_rad=1.10,
                observed_samples=5,
            )
        },
    )
    scoped = entity_diagnostics(good_pos_bad_rot, ent)
    assert _check_observation_consistency(ent, scoped) is False
    # Same 1.10 rad error is tolerated under CONTACT_OCCLUDED (<= 1.25 rad) and unknown (None) if ENCLOSED.
    occluded = ent.model_copy(update={"observability": ObservabilityKind.CONTACT_OCCLUDED})
    assert _check_observation_consistency(occluded, scoped) is True
    enclosed = ent.model_copy(update={"observability": ObservabilityKind.ENCLOSED_UNOBSERVED})
    assert _check_observation_consistency(enclosed, scoped) is None

    # Rotation error increases visual loss proportionally to observability_visual_weight.
    no_rot = entity_diagnostics(
        PhysicsDiagnostics(
            backend_id="mujoco",
            num_steps=10,
            stable=True,
            per_entity_diagnostics={
                "cube": EntityLocalDiagnostics(
                    pos_err_norm=0.10, rot_err_rad=0.0, observed_samples=5
                )
            },
        ),
        ent,
    )
    loss_rot = _diagnostic_loss(scoped, ObservabilityKind.FULLY_VISIBLE)
    loss_no_rot = _diagnostic_loss(no_rot, ObservabilityKind.FULLY_VISIBLE)
    assert loss_rot - loss_no_rot == pytest.approx(0.5 * (1.10 / math.pi), abs=1e-6)


def test_recheck_committed_execution_downgrades_drifting_l3_in_mixed_mode() -> None:
    """Committed mixed-mode recheck stamps execution_stage and downgrades drifting L3 entities."""
    from real2sim_layered.sim.backends.mujoco import MuJoCoBackend

    falling = EntitySpec(
        entity_id="falling_box",
        label="falling_box",
        forcing=ForcingKind.AUTONOMOUS,
        observability=ObservabilityKind.FULLY_VISIBLE,
        support_state=SupportState.DISPROVED,
        parts=[PartSpec(part_id="falling_body", label="falling_body", size_m=(0.08, 0.08, 0.08))],
        keyframes=[
            KeyframePose(
                frame_idx=f,
                position=(0.0, 0.0, max(0.04, 0.25 - 0.5 * 9.81 * (f / 10.0) ** 2)),
            )
            for f in range(10)
        ],
    )
    hovering = EntitySpec(
        entity_id="hovering_box",
        label="hovering_box",
        forcing=ForcingKind.AUTONOMOUS,
        observability=ObservabilityKind.FULLY_VISIBLE,
        support_state=SupportState.UNKNOWN,
        parts=[PartSpec(part_id="hovering_body", label="hovering_body", size_m=(0.08, 0.08, 0.08))],
        keyframes=[
            KeyframePose(frame_idx=0, position=(0.5, 0.0, 0.25)),
            KeyframePose(frame_idx=9, position=(0.5, 0.0, 0.25)),
        ],
    )
    ood_entity = EntitySpec(
        entity_id="fluid_ood",
        label="fluid_ood",
        parts=[
            PartSpec(
                part_id="fluid_part",
                label="fluid_part",
                constitutive=ConstitutiveKind.FLUID_OR_MULTIPHYSICS,
            )
        ],
        keyframes=[KeyframePose(frame_idx=0, position=(1.0, 0.0, 0.1))],
    )
    ir = FactorizedSceneIR(
        case_token="mixed_recheck",
        num_frames=10,
        fps=10.0,
        floor_z_m=0.0,
        entities=[falling, hovering, ood_entity],
    )
    initial_modes = {
        "falling_box": ActivationMode.L3_AUTONOMOUS,
        "hovering_box": ActivationMode.L3_AUTONOMOUS,
        "fluid_ood": ActivationMode.L0_OOD,
    }

    built = build_committed_execution_ir(ir, initial_modes)
    assert built is not None
    assert [e.entity_id for e in built.entities] == ["falling_box", "hovering_box"]

    recheck = recheck_committed_execution(ir, initial_modes, MuJoCoBackend(), num_steps=10)
    assert recheck.diagnostics is not None
    assert recheck.diagnostics.execution_stage == "committed_mixed_mode"
    assert recheck.downgraded_entities == ["hovering_box"]
    assert recheck.committed_modes["falling_box"] == ActivationMode.L3_AUTONOMOUS
    assert recheck.committed_modes["hovering_box"] == ActivationMode.L0_INCONSISTENT
    assert recheck.committed_modes["fluid_ood"] == ActivationMode.L0_OOD
    assert recheck.consistent is True
    # Downgraded entity must now be compiled as kinematic in the final IR.
    final_by_id = {entity.entity_id: entity for entity in recheck.ir.entities}
    assert final_by_id["falling_box"].is_kinematic_carrier is False
    assert final_by_id["hovering_box"].is_kinematic_carrier is True


def test_airborne_ballistic_freefall_before_landing_commits_l3() -> None:
    """R1 regression: 8cm block falling from 2.0m at 60fps for 10 frames stays airborne and commits L3."""
    from real2sim_layered.sim.backends.mujoco import MuJoCoBackend
    from real2sim_layered.sim.registry import BackendRegistry

    kfs = [
        KeyframePose(
            frame_idx=f,
            position=(0.0, 0.0, 2.0 - 0.5 * 9.81 * (f / 60.0) ** 2),
        )
        for f in range(10)
    ]
    ir = FactorizedSceneIR(
        case_token="airborne_drop",
        num_frames=10,
        fps=60.0,
        floor_z_m=0.0,
        entities=[
            EntitySpec(
                entity_id="drop_block",
                label="drop_block",
                forcing=ForcingKind.AUTONOMOUS,
                observability=ObservabilityKind.FULLY_VISIBLE,
                support_state=SupportState.DISPROVED,
                parts=[PartSpec(part_id="drop_body", label="drop_body", size_m=(0.08, 0.08, 0.08))],
                keyframes=kfs,
            )
        ],
    )
    registry = BackendRegistry()
    registry.register(MuJoCoBackend())
    profile = PipelineProfile(
        profile_name="airborne_test",
        mask_tracker="mask",
        asset_lifter="lifter",
        part_decomposer="parts",
        reasoner=ReasonerProfile(plugin_id="reasoner"),
        physics_backend="mujoco",
        visual_renderer="renderer",
    )
    result = execute_factorized_scene(ir, profile, registry, num_steps=10)
    assert result.committed_modes["drop_block"] == ActivationMode.L3_AUTONOMOUS
    recheck = recheck_committed_execution(
        result.ir, result.committed_modes, MuJoCoBackend(), num_steps=10
    )
    assert recheck.consistent is True
    assert recheck.committed_modes["drop_block"] == ActivationMode.L3_AUTONOMOUS


def test_recheck_cascading_downgrade_converges_to_fixed_point() -> None:
    """R1+R2 regression: when downgrading A causes B to fail on round 2, B is also downgraded."""
    from real2sim_layered.schemas import EntityLocalDiagnostics

    class CascadingBackend(RepairBackend):
        def __init__(self) -> None:
            super().__init__()
            self.call_count = 0

        def compile(self, ir: FactorizedSceneIR) -> RepairSession:
            self.call_count += 1
            call_idx = self.call_count

            class CascadingSession(RepairSession):
                def read_diagnostics(self, num_steps: TimeInterval | int) -> PhysicsDiagnostics:
                    _ = num_steps
                    if call_idx == 1:
                        # Round 1: ent_a fails penetration, ent_b passes.
                        return PhysicsDiagnostics(
                            backend_id=self.backend_id,
                            num_steps=10,
                            stable=True,
                            scale_normalized_max_pen=0.25,
                            per_entity_diagnostics={
                                "ent_a": EntityLocalDiagnostics(
                                    max_pen_norm=0.25, pos_err_norm=0.05, observed_samples=5
                                ),
                                "ent_b": EntityLocalDiagnostics(
                                    max_pen_norm=0.01, pos_err_norm=0.05, observed_samples=5
                                ),
                            },
                        )
                    if call_idx == 2:
                        # Round 2 (after ent_a became kinematic): ent_b now fails penetration!
                        return PhysicsDiagnostics(
                            backend_id=self.backend_id,
                            num_steps=10,
                            stable=True,
                            scale_normalized_max_pen=0.22,
                            per_entity_diagnostics={
                                "ent_a": EntityLocalDiagnostics(
                                    max_pen_norm=0.0, pos_err_norm=0.0, observed_samples=5
                                ),
                                "ent_b": EntityLocalDiagnostics(
                                    max_pen_norm=0.22, pos_err_norm=0.05, observed_samples=5
                                ),
                            },
                        )
                    # Round 3 (both kinematic): fully consistent!
                    return PhysicsDiagnostics(
                        backend_id=self.backend_id,
                        num_steps=10,
                        stable=True,
                        scale_normalized_max_pen=0.0,
                        per_entity_diagnostics={
                            "ent_a": EntityLocalDiagnostics(
                                max_pen_norm=0.0, pos_err_norm=0.0, observed_samples=5
                            ),
                            "ent_b": EntityLocalDiagnostics(
                                max_pen_norm=0.0, pos_err_norm=0.0, observed_samples=5
                            ),
                        },
                    )

            return CascadingSession(ir, self)

    ir = FactorizedSceneIR(
        case_token="cascade_test",
        num_frames=10,
        fps=10.0,
        entities=[
            _entity("ent_a"),
            _entity("ent_b"),
        ],
    )
    modes = {
        "ent_a": ActivationMode.L3_AUTONOMOUS,
        "ent_b": ActivationMode.L3_AUTONOMOUS,
    }
    recheck = recheck_committed_execution(ir, modes, CascadingBackend(), num_steps=10)
    assert recheck.consistent is True
    assert recheck.committed_modes["ent_a"] == ActivationMode.L0_INFEASIBLE
    assert recheck.committed_modes["ent_b"] == ActivationMode.L0_INFEASIBLE
    assert recheck.downgraded_entities == ["ent_a", "ent_b"]
