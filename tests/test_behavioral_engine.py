"""In-memory behavioral contract tests without a physics installation or model service."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from real2sim_layered.agent import (
    bridge_handover_window,
    compute_despiked_release_velocity,
    evaluate_entity_worthiness,
    execute_factorized_scene,
    is_physically_consistent,
    load_pipeline_profile,
    observability_visual_weight,
    run_clearance_and_inject,
    run_diagnostic_refinement,
    run_preflight_checks,
    verify_checkpoint_manifest,
)
from real2sim_layered.schemas.ir import (
    ActivationMode,
    ConstitutiveKind,
    EntityLocalDiagnostics,
    EntitySpec,
    FactorizedSceneIR,
    ForcingKind,
    HandoverState,
    HandoverWindow,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    ObservabilityKind,
    PartSpec,
    PhysicsDiagnostics,
    axes_taxonomy_digest,
)
from real2sim_layered.schemas.models import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    KeyframePose,
    MultiGranularityPartGraph,
    MvoikCase,
    SupportState,
    Vec3,
)
from real2sim_layered.schemas.pipeline import (
    AdvanceResult,
    ArtifactManifest,
    BackendArtifact,
    BackendCapabilitySpec,
    DistanceQuery,
    DistanceResult,
    DistanceStatus,
    FactorizedReasonerProtocol,
    PhysicsSessionProtocol,
    PipelineProfile,
    PreflightOutcome,
    ReasonerProfile,
    SlotCapabilitySpec,
)
from real2sim_layered.sim.registry import BackendRegistry, CapabilityMismatchError


class MemorySession(PhysicsSessionProtocol):
    def __init__(self, ir: FactorizedSceneIR, *, clear_after: int = 0) -> None:
        self.ir = ir
        self.clear_after = clear_after
        self.steps = 0
        self.states: dict[str, HandoverState] = {}
        self.collisions: dict[tuple[str, str], bool] = {}
        self.constraints = {constraint.constraint_id: True for constraint in ir.constraints}
        self.injections: list[HandoverState] = []

    @property
    def backend_id(self) -> str:
        return "memory"

    @property
    def time_s(self) -> float:
        return self.steps * 0.002

    def advance_to(self, time_s: float) -> AdvanceResult:
        steps = max(0, round((time_s - self.time_s) / 0.002))
        self.step(steps)
        return AdvanceResult(
            requested_time_s=time_s,
            reached_time_s=self.time_s,
            steps_taken=steps,
            stable=True,
        )

    def step(self, num_steps: int = 1) -> None:
        self.steps += num_steps

    def snapshot(self) -> Any:
        return copy.deepcopy((self.steps, self.states, self.collisions, self.constraints))

    def restore(self, snap: Any) -> None:
        self.steps, self.states, self.collisions, self.constraints = copy.deepcopy(snap)

    def set_constraint_active(self, constraint_id: str, active: bool) -> None:
        self.constraints[constraint_id] = active

    def set_pair_collision(self, part_a: str, part_b: str, enabled: bool) -> None:
        self.collisions[part_a, part_b] = enabled

    def pair_signed_distance(self, part_a: str, part_b: str) -> float:
        assert part_a != part_b
        return 0.1 if self.steps >= self.clear_after else -0.1

    def probe_distance(self, query: DistanceQuery) -> DistanceResult:
        return DistanceResult(
            status=DistanceStatus.EXACT,
            distance_m=self.pair_signed_distance(query.part_a, query.part_b),
        )

    def export_artifacts(self) -> tuple[BackendArtifact, ...]:
        return (BackendArtifact(name="memory.txt", content="memory"),)

    def inject_state(self, state: HandoverState) -> None:
        self.states[state.entity_id] = state
        self.injections.append(state)

    def read_diagnostics(self, num_steps: int) -> PhysicsDiagnostics:
        replay = all(entity.is_kinematic_carrier for entity in self.ir.entities)
        penetration = 0.04 if replay else 0.0
        if self.ir.reasoner_tag == "bad":
            penetration = 0.2
        return PhysicsDiagnostics(
            backend_id=self.backend_id,
            num_steps=num_steps,
            stable=True,
            scale_normalized_max_pen=penetration,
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

    def render_views(
        self, cameras: list[CameraSpec], frame_indices: list[int]
    ) -> dict[str, list[np.ndarray]]:
        raise NotImplementedError((cameras, frame_indices))


class MemoryBackend:
    def __init__(self, *, clear_after: int = 0) -> None:
        self.clear_after = clear_after
        self.sessions: list[MemorySession] = []
        self.capability = BackendCapabilitySpec(
            backend_id="memory",
            supported_constitutive=frozenset({ConstitutiveKind.RIGID}),
            supported_constraints=frozenset(MechanicsConstraintKind),
        )

    def compile(self, ir: FactorizedSceneIR) -> MemorySession:
        assert not any(self.capability.missing_for(ir))
        session = MemorySession(ir, clear_after=self.clear_after)
        self.sessions.append(session)
        return session


class MemoryReasoner(FactorizedReasonerProtocol):
    def __init__(self, *, converge_at: int = 1) -> None:
        self.converge_at = converge_at
        self.calls: list[int] = []

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="reasoner", slot="reasoner", supports_iterative_refine=True
        )

    def propose(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        parts: MultiGranularityPartGraph,
        *,
        depth: CameraDepthBundle | None = None,
        cutoff_frame: int | None = None,
    ) -> FactorizedSceneIR:
        raise NotImplementedError((case, tracks, parts, depth, cutoff_frame))

    def refine(
        self, ir: FactorizedSceneIR, diagnostics: PhysicsDiagnostics, round_idx: int
    ) -> tuple[FactorizedSceneIR, list[str]]:
        assert diagnostics.scale_normalized_max_pen > 0.08 or not diagnostics.stable
        self.calls.append(round_idx)
        ir.reasoner_tag = "good" if round_idx >= self.converge_at else "bad"
        return ir, ["adjusted physical hypothesis"]


@pytest.fixture
def scene() -> FactorizedSceneIR:
    return FactorizedSceneIR(
        case_token="toy",
        num_frames=12,
        entities=[
            EntitySpec(
                entity_id="object",
                label="object",
                parts=[PartSpec(part_id="part", label="part")],
                keyframes=[
                    KeyframePose(frame_idx=frame, position=(float(frame), 0.0, 1.0))
                    for frame in range(4)
                ],
            )
        ],
    )


@pytest.fixture
def profile() -> PipelineProfile:
    return PipelineProfile(
        profile_name="test",
        mask_tracker="mask",
        asset_lifter="lifter",
        part_decomposer="parts",
        reasoner=ReasonerProfile(plugin_id="reasoner"),
        physics_backend="memory",
        visual_renderer="renderer",
    )


@pytest.fixture
def registry() -> BackendRegistry:
    registry = BackendRegistry()
    registry.register(MemoryBackend())
    return registry


@pytest.fixture
def window() -> HandoverWindow:
    return HandoverWindow(
        window_id="release",
        entity_ids=["object"],
        start_frame=3,
        end_frame=5,
        max_clearance_steps=3,
    )


def _write_manifest(tmp_path: Path, **updates: Any) -> None:
    manifest = ArtifactManifest(
        slot="reasoner",
        base_model_id="test",
        input_feature_spec="ir",
        axes_taxonomy_sha256=axes_taxonomy_digest(),
        prompt_template_sha256="prompt",
        hard_requires={"asset_lifter.provides_scene_pose": True},
        trained_with={"asset_lifter": "lifter", "reasoner": "reasoner"},
    ).model_dump()
    manifest.update(updates)
    (tmp_path / "artifact_manifest.json").write_text(json.dumps(manifest))


def _caps(*, scene_pose: bool = True) -> dict[str, SlotCapabilitySpec]:
    return {
        "asset_lifter": SlotCapabilitySpec(
            plugin_id="lifter", slot="asset_lifter", provides_scene_pose=scene_pose
        )
    }


def test_preflight_exact_match(
    tmp_path: Path, profile: PipelineProfile, registry: BackendRegistry
) -> None:
    _write_manifest(tmp_path)
    profile.reasoner.checkpoint_dir = tmp_path
    report = run_preflight_checks(profile, _caps(), registry, expected_prompt_sha256="prompt")
    assert report.outcome == PreflightOutcome.PASS
    assert report.skip_pose_aligner
    assert report.errors == report.warnings == []


@pytest.mark.parametrize("allow_shift", [False, True])
def test_preflight_plugin_shift(
    tmp_path: Path, profile: PipelineProfile, allow_shift: bool
) -> None:
    _write_manifest(tmp_path, trained_with={"mask_tracker": "different"})
    profile.allow_plugin_shift = allow_shift
    report = verify_checkpoint_manifest(tmp_path, profile, _caps())
    assert report.outcome == (
        PreflightOutcome.WARN_SHIFT if allow_shift else PreflightOutcome.BLOCK
    )
    assert (report.warnings if allow_shift else report.errors) == [
        "trained_with.mask_tracker: expected 'different', got 'mask'"
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("axes_taxonomy_sha256", "wrong"),
        ("ir_schema_version", 999),
        ("prompt_template_sha256", "wrong"),
    ],
)
def test_preflight_manifest_conflicts(
    tmp_path: Path, profile: PipelineProfile, field: str, value: Any
) -> None:
    _write_manifest(tmp_path, **{field: value})
    report = verify_checkpoint_manifest(tmp_path, profile, _caps(), expected_prompt_sha256="prompt")
    assert report.outcome == PreflightOutcome.BLOCK
    assert len(report.errors) == 1
    assert report.errors[0].startswith(f"{field}: expected ")
    assert f"got {value!r}" in report.errors[0]


def test_preflight_missing_and_invalid_manifest(tmp_path: Path, profile: PipelineProfile) -> None:
    assert verify_checkpoint_manifest(tmp_path, profile, {}).outcome == PreflightOutcome.BLOCK
    (tmp_path / "artifact_manifest.json").write_text("{broken")
    assert verify_checkpoint_manifest(tmp_path, profile, {}).outcome == PreflightOutcome.BLOCK


def test_preflight_hard_requirement_and_block_dominance(
    tmp_path: Path, profile: PipelineProfile, registry: BackendRegistry
) -> None:
    _write_manifest(tmp_path, trained_with={"mask_tracker": "different"})
    profile.reasoner.checkpoint_dir = tmp_path
    profile.allow_plugin_shift = True
    report = run_preflight_checks(profile, _caps(scene_pose=False), registry)
    assert report.outcome == PreflightOutcome.BLOCK
    assert report.warnings
    assert (
        "hard_requires.asset_lifter.provides_scene_pose: expected True, got False" in report.errors
    )
    assert "depth_camera is required when asset_lifter.provides_scene_pose=False" in report.errors


def test_pose_wiring(profile: PipelineProfile, registry: BackendRegistry) -> None:
    assert (
        run_preflight_checks(profile, _caps(scene_pose=False), registry).outcome
        == PreflightOutcome.BLOCK
    )
    profile.depth_camera = "depth"
    report = run_preflight_checks(profile, _caps(scene_pose=False), registry)
    assert report.outcome == PreflightOutcome.PASS
    assert not report.skip_pose_aligner


@pytest.mark.parametrize("backend", [None, "", "   "])
def test_profile_requires_explicit_backend(
    tmp_path: Path, profile: PipelineProfile, backend: str | None
) -> None:
    payload = profile.model_dump(mode="json")
    if backend is None:
        del payload["physics_backend"]
    else:
        payload["physics_backend"] = backend
    path = tmp_path / "profile.yaml"
    path.write_text(json.dumps(payload))
    with pytest.raises((ValueError, ValidationError)):
        load_pipeline_profile(path)


def test_unknown_backend_blocks(profile: PipelineProfile, scene: FactorizedSceneIR) -> None:
    assert run_preflight_checks(profile, {}, BackendRegistry()).outcome == PreflightOutcome.BLOCK
    with pytest.raises(ValueError, match="Preflight blocked"):
        execute_factorized_scene(scene, profile, BackendRegistry())


@pytest.mark.parametrize(
    ("obs", "weight", "depth"),
    [
        (ObservabilityKind.FULLY_VISIBLE, 1.0, 0.8),
        (ObservabilityKind.CONTACT_OCCLUDED, 0.35, 1.2),
        (ObservabilityKind.ENCLOSED_UNOBSERVED, 0.0, 1.2),
    ],
)
def test_observability_bridge(
    window: HandoverWindow, obs: ObservabilityKind, weight: float, depth: float
) -> None:
    window.observability = obs

    def score(position: Vec3) -> tuple[float, float, bool]:
        contact = (position[0] - 0.8) / 0.4
        return max(0.0, 1 - contact), max(0.0, contact), True

    proposals = bridge_handover_window(
        window,
        camera_pos=(0.0, 0.0, 0.0),
        anchor_pos=(1.0, 0.0, 0.0),
        pre_release_positions=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
        timestamps=[0.0, 1.0],
        score_fn=score,
    )
    assert len(proposals) == 2
    assert proposals[0].ray_lambda == depth
    assert proposals[0].observability_weight == weight
    assert observability_visual_weight(obs) == weight


def test_release_despiking_and_lever_arm() -> None:
    positions: list[Vec3] = [(float(value), 0.0, 0.0) for value in (0, 1, 2, 100, 4, 5)]
    velocity = compute_despiked_release_velocity(
        positions,
        [0, 1, 2, 3, 4, 5],
        carrier_omega_rps=(0.0, 0.0, 2.0),
        lever_arm_m=(1.0, 0.0, 0.0),
    )
    assert velocity == (1.0, 2.0, 0.0)


@pytest.mark.parametrize("times", [[0.0], [0.0, 0.0], [1.0, 0.0], [0.0, float("nan")]])
def test_invalid_release_samples(times: list[float]) -> None:
    with pytest.raises(ValueError, match=r"release|timestamps"):
        compute_despiked_release_velocity([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], times)


def test_clearance_injects_and_restores_pair(
    scene: FactorizedSceneIR, window: HandoverWindow
) -> None:
    session = MemorySession(scene, clear_after=2)
    window.constraint_to_release = "coupling"
    state = HandoverState(
        entity_id="object", position_m=(2.0, 3.0, 4.0), linear_vel_mps=(1.0, 2.0, 3.0)
    )
    assert run_clearance_and_inject(session, window, state, part_a="part", part_b="carrier") == (
        True,
        2,
    )
    assert session.states["object"] == state
    assert session.collisions["part", "carrier"]
    assert not session.constraints["coupling"]


def test_clearance_timeout_restores_entire_snapshot(
    scene: FactorizedSceneIR, window: HandoverWindow
) -> None:
    session = MemorySession(scene, clear_after=4)
    before = session.snapshot()
    state = HandoverState(entity_id="object", position_m=(1.0, 0.0, 0.0))
    assert run_clearance_and_inject(session, window, state, part_a="part", part_b="carrier") == (
        False,
        3,
    )
    assert session.snapshot() == before
    assert session.injections == [state]


@pytest.mark.parametrize(
    ("rounds", "converge_at", "expected", "calls"),
    [(0, 1, False, 0), (1, 1, True, 1), (2, 2, True, 2), (2, 3, False, 2)],
)
def test_bounded_refinement(
    scene: FactorizedSceneIR, rounds: int, converge_at: int, expected: bool, calls: int
) -> None:
    scene.reasoner_tag = "bad"
    reasoner = MemoryReasoner(converge_at=converge_at)
    backend = MemoryBackend()
    revised, diag, revisions, consistent = run_diagnostic_refinement(
        scene, backend, reasoner, num_steps=5, max_rounds=rounds
    )
    assert consistent == expected
    assert len(revisions) == calls
    assert reasoner.calls == list(range(1, calls + 1))
    assert len(backend.sessions) == calls + 1
    assert all(session.steps == 5 for session in backend.sessions)
    assert scene.reasoner_tag == "bad"
    assert revised.reasoner_tag == ("good" if expected else "bad")
    assert is_physically_consistent(diag)[0] == expected


@pytest.mark.parametrize(
    "change",
    [
        {"stable": False},
        {"scale_normalized_max_pen": 0.081},
        {"floating_ratio": 0.451},
        {"handover_max_vel_jump_mps": 4.01},
        {"cavity_conflict_detected": True},
        {"warning_flags": {"solver": 1}},
    ],
)
def test_physical_failure_signals(change: dict[str, Any]) -> None:
    diag = PhysicsDiagnostics(backend_id="memory", num_steps=1, stable=True).model_copy(
        update=change
    )
    consistent, failures = is_physically_consistent(diag)
    assert not consistent
    assert failures


def test_worthiness_precedence(scene: FactorizedSceneIR) -> None:
    entity = scene.entities[0]
    entity.is_kinematic_carrier = True
    arguments = {
        "n1_reachable": False,
        "has_physical_trigger": False,
        "kinematic_loss": 0.5,
        "physics_loss": 0.0,
        "physically_consistent": False,
        "obs_consistent": True,
    }
    assert evaluate_entity_worthiness(entity, **arguments).committed_mode == ActivationMode.L0_OOD
    arguments["n1_reachable"] = True
    assert (
        evaluate_entity_worthiness(entity, **arguments).committed_mode == ActivationMode.L1_DRIVEN
    )
    entity.is_kinematic_carrier = False
    assert (
        evaluate_entity_worthiness(entity, **arguments).committed_mode
        == ActivationMode.L0_INFEASIBLE
    )
    arguments["physically_consistent"] = True
    assert (
        evaluate_entity_worthiness(entity, **arguments).committed_mode == ActivationMode.L0_LOW_GAIN
    )
    arguments["has_physical_trigger"] = True
    assert (
        evaluate_entity_worthiness(entity, **arguments).committed_mode
        == ActivationMode.L3_AUTONOMOUS
    )


def test_worthiness_threshold_and_grasp(scene: FactorizedSceneIR) -> None:
    entity = scene.entities[0]
    verdict = evaluate_entity_worthiness(
        entity,
        n1_reachable=True,
        has_physical_trigger=True,
        obs_consistent=True,
        kinematic_loss=0.02,
        physics_loss=0.0,
    )
    assert verdict.committed_mode == ActivationMode.L0_LOW_GAIN
    entity.forcing = ForcingKind.AGENT_GRASP
    verdict = evaluate_entity_worthiness(
        entity, n1_reachable=True, has_physical_trigger=False, kinematic_loss=1.0, physics_loss=0.0
    )
    assert verdict.committed_mode == ActivationMode.L1_DRIVEN


def test_unsupported_abstains_without_compile(
    scene: FactorizedSceneIR, profile: PipelineProfile
) -> None:
    scene.entities[0].parts[0].constitutive = ConstitutiveKind.FLUID_OR_MULTIPHYSICS
    backend = MemoryBackend()
    registry = BackendRegistry()
    registry.register(backend)
    result = execute_factorized_scene(scene, profile, registry)
    assert result.committed_modes == {"object": ActivationMode.L0_OOD}
    assert result.diagnostics is None
    assert not backend.sessions
    profile.on_unsupported_capability = "fail_closed"
    with pytest.raises(CapabilityMismatchError):
        execute_factorized_scene(scene, profile, registry)


def test_mixed_capabilities_never_compile_unsupported(
    scene: FactorizedSceneIR, profile: PipelineProfile, registry: BackendRegistry
) -> None:
    fluid = scene.entities[0].model_copy(deep=True)
    fluid.entity_id = "fluid"
    fluid.parts[0].part_id = "fluid_part"
    fluid.parts[0].constitutive = ConstitutiveKind.FLUID_OR_MULTIPHYSICS
    scene.entities.append(fluid)
    result = execute_factorized_scene(scene, profile, registry)
    assert result.committed_modes == {
        "object": ActivationMode.L3_AUTONOMOUS,
        "fluid": ActivationMode.L0_OOD,
    }


@pytest.mark.parametrize(
    ("rounds", "mode"), [(0, ActivationMode.L0_INFEASIBLE), (1, ActivationMode.L3_AUTONOMOUS)]
)
def test_orchestrator_refinement(
    scene: FactorizedSceneIR,
    profile: PipelineProfile,
    registry: BackendRegistry,
    rounds: int,
    mode: ActivationMode,
) -> None:
    scene.reasoner_tag = "bad"
    profile.reasoner.max_refinement_rounds = rounds
    result = execute_factorized_scene(scene, profile, registry, reasoner=MemoryReasoner())
    assert result.committed_modes["object"] == mode
    assert len(result.revisions) == rounds


def test_orchestrator_handover_writes_real_state(
    scene: FactorizedSceneIR, profile: PipelineProfile, window: HandoverWindow
) -> None:
    scene.handover_windows = [window]
    backend = MemoryBackend()
    registry = BackendRegistry()
    registry.register(backend)
    result = execute_factorized_scene(scene, profile, registry, num_steps=12)
    assert len(result.handover_states) == 1
    injected = result.handover_states[0]
    assert backend.sessions[0].states["object"] == injected
    assert injected.linear_vel_mps == (24.0, 0.0, 0.0)
    assert result.committed_modes["object"] == ActivationMode.L3_AUTONOMOUS


def test_orchestrator_clearance_failure(
    scene: FactorizedSceneIR, profile: PipelineProfile, window: HandoverWindow
) -> None:
    carrier = scene.entities[0].model_copy(deep=True)
    carrier.entity_id = "carrier"
    carrier.parts[0].part_id = "carrier_part"
    carrier.is_kinematic_carrier = True
    scene.entities.append(carrier)
    scene.constraints = [
        MechanicsConstraintSpec(
            constraint_id="release",
            kind=MechanicsConstraintKind.BILATERAL_COUPLING,
            part_a="part",
            part_b="carrier_part",
        )
    ]
    window.constraint_to_release = "release"
    scene.handover_windows = [window]
    backend = MemoryBackend(clear_after=1000)
    registry = BackendRegistry()
    registry.register(backend)
    result = execute_factorized_scene(scene, profile, registry)
    assert result.committed_modes["object"] == ActivationMode.L0_INFEASIBLE
    assert result.handover_states == []
    assert not backend.sessions[0].states


def test_clearance_exception_restores_state(
    scene: FactorizedSceneIR, window: HandoverWindow
) -> None:
    class FailingSession(MemorySession):
        def pair_signed_distance(self, part_a: str, part_b: str) -> float:
            raise RuntimeError(f"distance failed for {part_a}/{part_b}")

    session = FailingSession(scene)
    before = session.snapshot()
    with pytest.raises(RuntimeError, match="distance failed"):
        run_clearance_and_inject(
            session,
            window,
            HandoverState(entity_id="object", position_m=(1.0, 0.0, 0.0)),
            part_a="part",
            part_b="carrier",
        )
    assert session.snapshot() == before


def test_orchestrator_exhausted_refinement(
    scene: FactorizedSceneIR, profile: PipelineProfile, registry: BackendRegistry
) -> None:
    scene.reasoner_tag = "bad"
    reasoner = MemoryReasoner(converge_at=3)
    result = execute_factorized_scene(scene, profile, registry, reasoner=reasoner)
    assert reasoner.calls == [1, 2]
    assert len(result.revisions) == 2
    assert result.committed_modes["object"] == ActivationMode.L0_INFEASIBLE


@pytest.mark.parametrize("fail_closed", [False, True])
def test_refinement_rechecks_capability_policy(
    scene: FactorizedSceneIR, profile: PipelineProfile, registry: BackendRegistry, fail_closed: bool
) -> None:
    class FluidReasoner(MemoryReasoner):
        def refine(
            self, ir: FactorizedSceneIR, diagnostics: PhysicsDiagnostics, round_idx: int
        ) -> tuple[FactorizedSceneIR, list[str]]:
            revised, changes = super().refine(ir, diagnostics, round_idx)
            revised.entities[0].parts[0].constitutive = ConstitutiveKind.FLUID_OR_MULTIPHYSICS
            return revised, changes

    scene.reasoner_tag = "bad"
    profile.reasoner.max_refinement_rounds = 1
    if fail_closed:
        profile.on_unsupported_capability = "fail_closed"
        with pytest.raises(CapabilityMismatchError):
            execute_factorized_scene(scene, profile, registry, reasoner=FluidReasoner())
    else:
        result = execute_factorized_scene(scene, profile, registry, reasoner=FluidReasoner())
        assert result.committed_modes["object"] == ActivationMode.L0_OOD
        assert result.diagnostics is None


def test_bridge_discards_infeasible_proposals(window: HandoverWindow) -> None:
    def score(position: Vec3) -> tuple[float, float, bool]:
        return 1.0, 1.0, position[0] > 100.0

    proposals = bridge_handover_window(
        window,
        camera_pos=(0.0, 0.0, 0.0),
        anchor_pos=(1.0, 0.0, 0.0),
        pre_release_positions=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
        timestamps=[0.0, 1.0],
        score_fn=score,
    )
    assert proposals == []


def test_yaml_profile_loads(tmp_path: Path) -> None:
    path = tmp_path / "profile.yaml"
    path.write_text(
        "profile_name: test\nmask_tracker: mask\nasset_lifter: lifter\npart_decomposer: parts\nreasoner:\n  plugin_id: reasoner\nphysics_backend: memory\nvisual_renderer: renderer\n"
    )
    assert load_pipeline_profile(path).physics_backend == "memory"


def test_future_handover_does_not_unlock_grasp(
    scene: FactorizedSceneIR, profile: PipelineProfile, registry: BackendRegistry
) -> None:
    scene.entities[0].forcing = ForcingKind.AGENT_GRASP
    scene.handover_windows = [
        HandoverWindow(window_id="future", entity_ids=["object"], start_frame=10, end_frame=11)
    ]
    result = execute_factorized_scene(scene, profile, registry, num_steps=5)
    assert result.committed_modes["object"] == ActivationMode.L1_DRIVEN
    assert result.handover_states == []
    assert result.verdicts[0].end_frame == 4


def test_n3_and_observation_consistency_hard_gates(scene: FactorizedSceneIR) -> None:
    entity = scene.entities[0]
    # N3=False hard gate blocks promotion even with large positive counterfactual gain.
    blocked_n3 = evaluate_entity_worthiness(
        entity,
        n1_reachable=True,
        has_physical_trigger=False,
        kinematic_loss=1.50,
        physics_loss=0.0,
        obs_consistent=True,
        support_state=SupportState.UNKNOWN,
    )
    assert blocked_n3.committed_mode == ActivationMode.L0_LOW_GAIN
    assert blocked_n3.obs_consistent is True
    assert blocked_n3.support_state == SupportState.UNKNOWN

    # Absolute observation consistency hard gate blocks promotion even when delta > threshold.
    blocked_obs = evaluate_entity_worthiness(
        entity,
        n1_reachable=True,
        has_physical_trigger=True,
        kinematic_loss=1.50,
        physics_loss=1.25,
        obs_consistent=False,
        support_state=SupportState.UNKNOWN,
    )
    assert blocked_obs.delta_phys == pytest.approx(0.25)
    assert blocked_obs.committed_mode == ActivationMode.L0_INCONSISTENT
    assert blocked_obs.obs_consistent is False

    # Passing both N3 and obs_consistent allows L3_AUTONOMOUS.
    allowed = evaluate_entity_worthiness(
        entity,
        n1_reachable=True,
        has_physical_trigger=True,
        kinematic_loss=1.50,
        physics_loss=0.25,
        obs_consistent=True,
        support_state=SupportState.DISPROVED,
    )
    assert allowed.committed_mode == ActivationMode.L3_AUTONOMOUS
    assert allowed.support_state == SupportState.DISPROVED


def test_fatal_error_is_distinguished_from_local_residuals() -> None:
    fatal_diag = PhysicsDiagnostics(
        backend_id="memory",
        num_steps=1,
        stable=True,
        fatal_error=True,
        per_entity_diagnostics={"object": EntityLocalDiagnostics()},
    )
    consistent, failures = is_physically_consistent(fatal_diag)
    assert not consistent
    assert any("fatal" in msg for msg in failures)
