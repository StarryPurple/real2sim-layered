"""Capability-gated scene execution with diagnostic-only counterfactual scoring.

The IR carries no camera calibration or observed masks. Automatic handovers therefore
retain observed anchor depth, and worthiness uses matched diagnostic residuals rather
than claiming a visual reconstruction loss. Calibrated callers can use the public bridge.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field
from scipy.spatial.transform import Rotation

from real2sim_layered.agent.handover import (
    bridge_handover_window,
    compute_despiked_angular_velocity,
    compute_despiked_release_velocity,
    observability_visual_weight,
    read_session_diagnostics,
    run_clearance_and_inject,
)
from real2sim_layered.agent.preflight import run_preflight_checks
from real2sim_layered.agent.refiner import _refine_rollouts, is_physically_consistent
from real2sim_layered.agent.worthiness import entity_diagnostics, evaluate_entity_worthiness
from real2sim_layered.schemas.ir import (
    ActivationMode,
    ConstitutiveKind,
    DiagnosticRevision,
    EntityLocalDiagnostics,
    EntitySpec,
    FactorizedSceneIR,
    ForcingKind,
    HandoverState,
    HandoverWindow,
    InterfaceKind,
    MechanicsConstraintKind,
    ObservabilityKind,
    PhysicsDiagnostics,
    WorthinessVerdict,
)
from real2sim_layered.schemas.models import (
    SUPPORT_PHYSICS,
    CameraSpec,
    SupportState,
    Vec3,
    detect_sustained_free_fall_accel,
)
from real2sim_layered.schemas.pipeline import (
    CommittedRecheckResult,
    FactorizedReasonerProtocol,
    PhysicsBackendProtocol,
    PhysicsSessionProtocol,
    PipelineProfile,
    PreflightOutcome,
    PreflightReport,
    SlotCapabilitySpec,
)
from real2sim_layered.sim.registry import BackendRegistry, CapabilityMismatchError
from real2sim_layered.sim.trajectory import EntityPoseTrajectory
from real2sim_layered.verify import compute_psi_diagnostics

_TRIGGER_MIN_DISP_M = 0.015
_TRIGGER_MIN_ROT_RAD = 0.08
_DEFORMABLE_KINDS = frozenset({ConstitutiveKind.ELASTIC_SOLID, ConstitutiveKind.FLEXIBLE_1D_2D})
_OBS_POS_ERR_LIMIT: dict[ObservabilityKind, float] = {
    ObservabilityKind.FULLY_VISIBLE: 0.45,
    ObservabilityKind.CONTACT_OCCLUDED: 0.75,
}
_OBS_ROT_ERR_LIMIT: dict[ObservabilityKind, float] = {
    ObservabilityKind.FULLY_VISIBLE: 0.90,
    ObservabilityKind.CONTACT_OCCLUDED: 1.25,
}


class SceneExecutionResult(BaseModel):
    """Final IR and decisions; diagnostics are absent when no entity can be simulated."""

    ir: FactorizedSceneIR
    committed_modes: dict[str, ActivationMode] = Field(default_factory=dict)
    verdicts: list[WorthinessVerdict] = Field(default_factory=list)
    handover_states: list[HandoverState] = Field(default_factory=list)
    diagnostics: PhysicsDiagnostics | None = None
    revisions: list[DiagnosticRevision] = Field(default_factory=list)
    preflight: PreflightReport
    backend_id: str


def _unsupported_entities(ir: FactorizedSceneIR, backend: PhysicsBackendProtocol) -> set[str]:
    unsupported = set()
    for entity in ir.entities:
        isolated = ir.model_copy(update={"entities": [entity], "constraints": []})
        if any(backend.capability.missing_for(isolated)):
            unsupported.add(entity.entity_id)
    owners = {part: entity.entity_id for part, (entity, _) in ir.part_map().items()}
    for constraint in ir.constraints:
        if constraint.kind not in backend.capability.supported_constraints:
            unsupported.update((owners[constraint.part_a], owners[constraint.part_b]))
    previous: set[str] = set()
    while previous != unsupported:
        previous = unsupported.copy()
        for constraint in ir.constraints:
            connected = {owners[constraint.part_a], owners[constraint.part_b]}
            if connected & unsupported:
                unsupported.update(connected)
        for window in ir.handover_windows:
            connected = set(window.entity_ids)
            if window.carrier_entity_id is not None:
                connected.add(window.carrier_entity_id)
            if connected & unsupported:
                unsupported.update(connected)
    return unsupported


def _reachable_ir(ir: FactorizedSceneIR, unsupported: set[str]) -> FactorizedSceneIR | None:
    entities = [entity for entity in ir.entities if entity.entity_id not in unsupported]
    if not entities:
        return None
    parts = {part.part_id for entity in entities for part in entity.parts}
    windows = [
        window.model_copy(
            update={
                "entity_ids": [
                    identity for identity in window.entity_ids if identity not in unsupported
                ]
            }
        )
        for window in ir.handover_windows
        if any(identity not in unsupported for identity in window.entity_ids)
    ]
    return ir.model_copy(
        update={
            "entities": entities,
            "constraints": [
                constraint
                for constraint in ir.constraints
                if constraint.part_a in parts and constraint.part_b in parts
            ],
            "handover_windows": windows,
        },
        deep=True,
    )


def _effective_support_state(diag: PhysicsDiagnostics) -> SupportState:
    if len(diag.per_entity_diagnostics) == 1:
        return next(iter(diag.per_entity_diagnostics.values())).support_state
    return SupportState.UNKNOWN


def _within_obs_tolerance(
    obs: ObservabilityKind,
    pos_err: float,
    rot_err: float | None,
) -> bool:
    pos_limit = _OBS_POS_ERR_LIMIT[obs]
    rot_limit = _OBS_ROT_ERR_LIMIT[obs]
    if not math.isfinite(pos_err) or pos_err > pos_limit:
        return False
    return rot_err is None or (math.isfinite(rot_err) and rot_err <= rot_limit)


def _check_observation_consistency(
    entity: EntitySpec,
    local_physics: PhysicsDiagnostics | None,
) -> bool | None:
    if observability_visual_weight(entity.observability) == 0.0:
        return None
    if local_physics is None:
        return None
    local = local_physics.per_entity_diagnostics.get(entity.entity_id)
    if local is not None:
        if local.observed_samples == 0 or local.pos_err_norm is None:
            return None
        return _within_obs_tolerance(entity.observability, local.pos_err_norm, local.rot_err_rad)
    pos_err = local_physics.per_entity_traj_err_norm.get(entity.entity_id)
    if pos_err is None:
        return None
    rot_err = local_physics.per_entity_rot_err_rad.get(entity.entity_id)
    return _within_obs_tolerance(entity.observability, pos_err, rot_err)


def _missing_visible_observation(
    entity: EntitySpec,
    local_physics: PhysicsDiagnostics | None,
    obs_consistent: bool | None,
) -> bool:
    return (
        obs_consistent is None
        and entity.observability == ObservabilityKind.FULLY_VISIBLE
        and len(entity.keyframes) >= 2
        and local_physics is not None
        and entity.entity_id in local_physics.per_entity_diagnostics
    )


def _has_local_scope(entity_id: str, local_physics: PhysicsDiagnostics | None) -> bool:
    return bool(
        local_physics
        and (
            entity_id in local_physics.per_entity_diagnostics
            or local_physics.per_entity_max_pen
            or local_physics.per_entity_floating_ratio
        )
    )


def _diagnostic_loss(
    diag: PhysicsDiagnostics,
    obs: ObservabilityKind,
    *,
    support_state: SupportState | None = None,
    expected_airborne_ratio: float = 0.0,
) -> float:
    weight = observability_visual_weight(obs)
    resolved_support = (
        support_state if support_state is not None else _effective_support_state(diag)
    )
    ignore_unmodeled_float = (
        diag.execution_stage == "replay_baseline"
        and resolved_support == SupportState.UNKNOWN
        and obs != ObservabilityKind.ENCLOSED_UNOBSERVED
    )
    if ignore_unmodeled_float:
        floating_term = 0.0
    elif diag.execution_stage != "replay_baseline" and expected_airborne_ratio > 0.0:
        floating_term = max(0.0, diag.floating_ratio - expected_airborne_ratio)
    else:
        floating_term = diag.floating_ratio
    feasibility = (
        diag.scale_normalized_max_pen
        + max(0.0, diag.flex_scale_normalized_max_pen - 0.2) * 0.4
        + floating_term
        + float(diag.cavity_conflict_detected)
    )
    traj_err = max(diag.per_entity_traj_err_norm.values(), default=0.0)
    rot_err = max(diag.per_entity_rot_err_rad.values(), default=0.0)
    rot_term = 0.5 * min(rot_err / math.pi, 1.0)
    visual_drift = weight * (1.5 * min(traj_err, 3.0) + rot_term)
    momentum = min(diag.handover_max_vel_jump_mps / 4.0, 1.0)
    instability = float(diag.fatal_error or not diag.stable)
    loss = feasibility + visual_drift + (1 - weight) * momentum + instability
    return loss if math.isfinite(loss) else 1.0


def _clearance_pair(
    ir: FactorizedSceneIR, window: HandoverWindow, entity: EntitySpec
) -> tuple[str | None, str | None]:
    if window.constraint_to_release is not None:
        constraint = next(
            (item for item in ir.constraints if item.constraint_id == window.constraint_to_release),
            None,
        )
        if constraint is None:
            raise ValueError(f"Unknown release constraint: {window.constraint_to_release}")
        return constraint.part_a, constraint.part_b
    carrier = next(
        (item for item in ir.entities if item.entity_id == window.carrier_entity_id), None
    )
    if carrier is not None:
        if len(carrier.parts) != 1 or len(entity.parts) != 1:
            raise ValueError("multipart clearance requires an explicit release constraint")
        return entity.parts[0].part_id, carrier.parts[0].part_id
    return None, None


def _anchor_proposals(
    session: PhysicsSessionProtocol,
    window: HandoverWindow,
    entity: EntitySpec,
    fps: float,
    camera: CameraSpec | None = None,
) -> list[HandoverState]:
    history = sorted(
        (pose for pose in entity.keyframes if pose.frame_idx <= window.start_frame),
        key=lambda pose: pose.frame_idx,
    )
    if len(history) < 2:
        return []
    snapshot = session.snapshot()
    velocity = compute_despiked_release_velocity(
        [pose.position for pose in history], [pose.frame_idx / fps for pose in history]
    )
    angular_velocity = compute_despiked_angular_velocity(
        [pose.quat_wxyz for pose in history], [pose.frame_idx / fps for pose in history]
    )

    def score(position: Vec3) -> tuple[float, float, bool]:
        try:
            session.inject_state(
                HandoverState(
                    entity_id=entity.entity_id,
                    position_m=position,
                    quat_wxyz=history[-1].quat_wxyz,
                    linear_vel_mps=velocity,
                    angular_vel_rps=angular_velocity,
                )
            )
            session.advance_to(session.time_s + 0.002)
            diag = read_session_diagnostics(session, 1)
            consistent, _ = is_physically_consistent(diag)
            stability = max(0.0, 1.0 - _diagnostic_loss(diag, window.observability))
            return 0.0, stability, consistent
        finally:
            session.restore(snapshot)

    anchor = history[-1].position
    # Use real calibrated camera origin when supplied; otherwise strictly retain lambda=1.
    cam_pos = camera.position if camera is not None else anchor
    proposals = bridge_handover_window(
        window.model_copy(update={"entity_ids": [entity.entity_id]}),
        camera_pos=cam_pos,
        anchor_pos=anchor,
        pre_release_positions=[pose.position for pose in history],
        timestamps=[pose.frame_idx / fps for pose in history],
        score_fn=score,
        carrier_omega_rps=angular_velocity,
    )
    return [
        proposal.model_copy(update={"quat_wxyz": history[-1].quat_wxyz}) for proposal in proposals
    ]


def _apply_window(
    session: PhysicsSessionProtocol,
    ir: FactorizedSceneIR,
    window: HandoverWindow,
    horizon_s: float,
    camera: CameraSpec | None = None,
) -> tuple[list[HandoverState], set[str], int]:
    snapshot = session.snapshot()
    accepted: list[HandoverState] = []
    elapsed = 0
    entities = {entity.entity_id: entity for entity in ir.entities}
    deadline_s = min(horizon_s, window.end_frame / ir.fps)
    try:
        for identity in window.entity_ids:
            entity = entities[identity]
            part_a, part_b = _clearance_pair(ir, window, entity)
            proposals = _anchor_proposals(session, window, entity, ir.fps, camera=camera)
            for proposal in proposals:
                cleared, steps = run_clearance_and_inject(
                    session, window, proposal, part_a=part_a, part_b=part_b
                )
                if cleared and session.time_s <= deadline_s + 1e-9:
                    accepted.append(proposal)
                    elapsed += steps
                    break
            else:
                session.restore(snapshot)
                return [], set(window.entity_ids), 0
    except Exception:
        session.restore(snapshot)
        raise
    return accepted, set(), elapsed


@dataclass
class _SceneRollout:
    backend: PhysicsBackendProtocol
    num_steps: int
    fail_closed: bool = False
    camera: CameraSpec | None = None
    handovers: list[HandoverState] = field(default_factory=list)
    completed_windows: set[str] = field(default_factory=set)
    failed: set[str] = field(default_factory=set)
    unsupported: set[str] = field(default_factory=set)
    simulated: bool = False

    def __call__(self, ir: FactorizedSceneIR) -> PhysicsDiagnostics:
        missing_constitutive, missing_constraints = self.backend.capability.missing_for(ir)
        if self.fail_closed and (missing_constitutive or missing_constraints):
            raise CapabilityMismatchError(
                self.backend.capability.backend_id, missing_constitutive, missing_constraints
            )
        self.handovers.clear()
        self.completed_windows.clear()
        self.failed.clear()
        self.unsupported = _unsupported_entities(ir, self.backend)
        reachable = _reachable_ir(ir, self.unsupported)
        self.simulated = reachable is not None
        if reachable is None:
            return PhysicsDiagnostics(
                backend_id=self.backend.capability.backend_id,
                num_steps=self.num_steps,
                stable=False,
                notes=["No reachable entities; simulation not executed"],
            )
        return self._run(reachable)

    def _run(self, ir: FactorizedSceneIR) -> PhysicsDiagnostics:
        session = self.backend.compile(ir)
        frame_limit = min(ir.num_frames, self.num_steps)
        horizon_s = max(self.num_steps * 0.002, (frame_limit - 1) / ir.fps)
        steps = 0
        for window in sorted(ir.handover_windows, key=lambda item: item.start_frame):
            if window.start_frame >= frame_limit:
                continue
            target_s = window.start_frame / ir.fps
            if target_s > session.time_s:
                steps += session.advance_to(target_s).steps_taken
            states, failed, elapsed = _apply_window(
                session, ir, window, horizon_s, camera=self.camera
            )
            steps += elapsed
            self.handovers.extend(states)
            self.failed.update(failed)
            if states and not failed:
                self.completed_windows.add(window.window_id)
        if session.time_s < horizon_s:
            steps += session.advance_to(horizon_s).steps_taken
        diag = read_session_diagnostics(session, max(1, steps))
        if self.failed:
            diag.stable = False
            diag.notes.append(f"handover failed: {sorted(self.failed)!r}")
        diag.notes.append(
            "Diagnostic-only loss; camera/mask evidence unavailable; handovers retain observed anchor depth"
        )
        return diag


def _verdicts(
    ir: FactorizedSceneIR,
    unsupported: set[str],
    failed: set[str],
    baseline: PhysicsDiagnostics | None,
    diagnostics: PhysicsDiagnostics | None,
    consistent: bool,
    num_steps: int,
    completed: set[str],
) -> list[WorthinessVerdict]:
    released = {
        identity
        for window in ir.handover_windows
        if window.window_id in completed
        for identity in window.entity_ids
    }
    verdicts = []
    for entity in ir.entities:
        local_baseline = entity_diagnostics(baseline, entity) if baseline else None
        local_physics = entity_diagnostics(diagnostics, entity) if diagnostics else None
        expected_airborne = (
            local_baseline.floating_ratio
            if local_baseline is not None and _replay_checks_floating(ir, entity)
            else 0.0
        )
        local_for_gate = (
            local_physics.model_copy(
                update={
                    "floating_ratio": max(0.0, local_physics.floating_ratio - expected_airborne)
                }
            )
            if local_physics is not None and expected_airborne > 0.0
            else local_physics
        )
        local_consistent = (
            is_physically_consistent(local_for_gate)[0]
            if _has_local_scope(entity.entity_id, local_for_gate) and local_for_gate is not None
            else consistent
        )
        obs_consistent = _check_observation_consistency(entity, local_physics)
        verdict = evaluate_entity_worthiness(
            entity,
            n1_reachable=entity.entity_id not in unsupported,
            has_physical_trigger=entity.entity_id in released or _has_physical_trigger(ir, entity),
            kinematic_loss=_diagnostic_loss(local_baseline, entity.observability)
            if local_baseline
            else 0.0,
            physics_loss=_diagnostic_loss(
                local_physics,
                entity.observability,
                expected_airborne_ratio=expected_airborne,
            )
            if local_physics
            else 0.0,
            end_frame=min(ir.num_frames, num_steps) - 1,
            physically_consistent=local_consistent and entity.entity_id not in failed,
            obs_consistent=obs_consistent,
            support_state=entity.support_state,
        )
        if entity.entity_id in failed:
            verdict.committed_mode = ActivationMode.L0_INFEASIBLE
            verdict.reason = "Handover proposals were infeasible or clearance timed out"
        elif (
            verdict.committed_mode == ActivationMode.L3_AUTONOMOUS
            and _missing_visible_observation(entity, local_physics, obs_consistent)
        ):
            verdict.committed_mode = ActivationMode.L0_LOW_GAIN
            verdict.reason = "Insufficient observation samples for fully visible entity"
        verdicts.extend(_window_verdicts(ir, verdict, completed))
    return verdicts


def _max_keyframe_motion(entity: EntitySpec) -> tuple[float, float]:
    """Return (max_displacement_m, max_rotation_rad) relative to the first keyframe."""
    if len(entity.keyframes) < 2:
        return 0.0, 0.0
    ordered = sorted(entity.keyframes, key=lambda pose: pose.frame_idx)
    origin_pos = np.asarray(ordered[0].position, dtype=float)
    origin_q = np.asarray(ordered[0].quat_wxyz, dtype=float)
    origin_rot = (
        Rotation.from_quat(origin_q, scalar_first=True)
        if np.isfinite(origin_q).all() and float(np.linalg.norm(origin_q)) > 1e-12
        else Rotation.identity()
    )
    max_disp = 0.0
    max_rot = 0.0
    for pose in ordered[1:]:
        disp = float(np.linalg.norm(np.asarray(pose.position, dtype=float) - origin_pos))
        if math.isfinite(disp):
            max_disp = max(max_disp, disp)
        quat = np.asarray(pose.quat_wxyz, dtype=float)
        if np.isfinite(quat).all() and float(np.linalg.norm(quat)) > 1e-12:
            ang = float(
                (origin_rot.inv() * Rotation.from_quat(quat, scalar_first=True)).magnitude()
            )
            if math.isfinite(ang):
                max_rot = max(max_rot, ang)
    return max_disp, max_rot


def _has_observed_gravity_drop(entity: EntitySpec, fps: float, floor_z_m: float = 0.0) -> bool:
    """Return True when observed keyframes show net downward drop or sustained free-fall."""
    if len(entity.keyframes) < 2:
        return False
    ordered = sorted(entity.keyframes, key=lambda pose: pose.frame_idx)
    zs = [float(pose.position[2]) for pose in ordered]
    if zs[0] - zs[-1] >= SUPPORT_PHYSICS.free_fall_drop_min_m:
        return True
    if len(ordered) < 3:
        return False
    times = [pose.frame_idx / max(fps, 1e-6) for pose in ordered]
    half_z = 0.5 * max((float(part.size_m[2]) for part in entity.parts), default=0.0)
    elevated = [(z - half_z) > floor_z_m + SUPPORT_PHYSICS.support_surface_tol_m for z in zs]
    return detect_sustained_free_fall_accel(times, zs, elevated) is not None


def _replay_checks_floating(ir: FactorizedSceneIR, entity: EntitySpec) -> bool:
    return (
        entity.support_state == SupportState.DISPROVED
        or entity.observability == ObservabilityKind.ENCLOSED_UNOBSERVED
        or _has_observed_gravity_drop(entity, ir.fps, ir.floor_z_m)
    )


def _has_physical_trigger(ir: FactorizedSceneIR, entity: EntitySpec) -> bool:
    _ = ir
    if entity.forcing != ForcingKind.AUTONOMOUS or entity.is_kinematic_carrier:
        return False
    max_disp, max_rot = _max_keyframe_motion(entity)
    if max_disp >= _TRIGGER_MIN_DISP_M or max_rot >= _TRIGGER_MIN_ROT_RAD:
        return True
    return entity.support_state == SupportState.DISPROVED


def _window_verdicts(
    ir: FactorizedSceneIR, verdict: WorthinessVerdict, completed: set[str]
) -> list[WorthinessVerdict]:
    if verdict.committed_mode in {
        ActivationMode.L0_OOD,
        ActivationMode.L0_INFEASIBLE,
        ActivationMode.L0_UNVERIFIABLE,
        ActivationMode.L0_INCONSISTENT,
    }:
        return [verdict]
    windows = sorted(
        (
            window
            for window in ir.handover_windows
            if window.window_id in completed
            and verdict.entity_id in window.entity_ids
            and window.start_frame <= verdict.end_frame
        ),
        key=lambda window: window.start_frame,
    )
    segments = [
        verdict.model_copy(
            update={
                "start_frame": window.start_frame,
                "end_frame": min(window.end_frame, verdict.end_frame),
                "committed_mode": ActivationMode.L2_BRIDGE,
                "reason": "Successful bounded physical handover",
            }
        )
        for window in windows
    ]
    if segments and segments[-1].end_frame < verdict.end_frame:
        segments.append(
            verdict.model_copy(
                update={
                    "start_frame": segments[-1].end_frame + 1,
                    "committed_mode": (
                        ActivationMode.L3_AUTONOMOUS
                        if (
                            verdict.committed_mode == ActivationMode.L3_AUTONOMOUS
                            or verdict.delta_phys > verdict.threshold_delta
                        )
                        and verdict.obs_consistent is True
                        else verdict.committed_mode
                    ),
                    "reason": "Autonomous continuation after successful handover",
                }
            )
        )
    return segments or [verdict]


def execute_factorized_scene(
    ir: FactorizedSceneIR,
    profile: PipelineProfile,
    registry: BackendRegistry,
    *,
    slot_caps: dict[str, SlotCapabilitySpec] | None = None,
    reasoner: FactorizedReasonerProtocol | None = None,
    num_steps: int = 60,
    camera: CameraSpec | None = None,
) -> SceneExecutionResult:
    """Preflight, abstain outside capability, refine simulation, and compare matched replay."""
    _ = camera
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    preflight = run_preflight_checks(profile, slot_caps or {}, registry)
    if preflight.outcome == PreflightOutcome.BLOCK:
        raise ValueError("Preflight blocked: " + "; ".join(preflight.errors))
    backend, _, _ = registry.resolve_for_ir(
        ir,
        profile.physics_backend,
        strict_capabilities=profile.on_unsupported_capability == "fail_closed",
    )
    unsupported = _unsupported_entities(ir, backend)
    reachable = _reachable_ir(ir, unsupported)
    result = SceneExecutionResult(
        ir=ir.model_copy(deep=True), preflight=preflight, backend_id=backend.capability.backend_id
    )
    baseline = None
    consistent = False
    rollout = _SceneRollout(
        backend,
        num_steps,
        profile.on_unsupported_capability == "fail_closed",
        camera=camera,
    )
    if reachable is not None:
        refined, diagnostics, revisions, consistent = _refine_rollouts(
            reachable, reasoner, rollout, profile.reasoner.max_refinement_rounds
        )
        replacement = {entity.entity_id: entity for entity in refined.entities}
        result.ir = refined.model_copy(
            update={
                "entities": [replacement.get(entity.entity_id, entity) for entity in ir.entities],
                "constraints": [
                    *refined.constraints,
                    *[
                        constraint
                        for constraint in ir.constraints
                        if constraint not in reachable.constraints
                    ],
                ],
                "handover_windows": [
                    *refined.handover_windows,
                    *[
                        window
                        for window in ir.handover_windows
                        if all(identity in unsupported for identity in window.entity_ids)
                    ],
                ],
            },
            deep=True,
        )
        result.diagnostics = diagnostics if rollout.simulated else None
        if result.diagnostics is not None:
            ir_trajs = {
                ent.entity_id: [
                    (
                        kf.frame_idx,
                        np.asarray(kf.position, dtype=np.float64),
                        np.asarray(kf.quat_wxyz, dtype=np.float64),
                    )
                    for kf in ent.keyframes
                ]
                for ent in result.ir.entities
                if ent.keyframes
            }
            psi = compute_psi_diagnostics(result.ir, ir_trajs, fps=result.ir.fps)
            result.diagnostics.notes.append(
                f"verify.psi: e_pen={psi.e_pen:.4f} e_jump={psi.e_jump:.4f} psi_total={psi.psi_total:.4f}"
            )
        result.revisions = revisions
        result.handover_states = list(rollout.handovers)
        unsupported.update(rollout.unsupported)
        replay = _reachable_ir(refined, rollout.unsupported)
        if replay is not None:
            baseline = _run_replay(replay, backend, num_steps)
    result.verdicts = _verdicts(
        result.ir,
        unsupported,
        rollout.failed,
        baseline,
        result.diagnostics,
        consistent,
        num_steps,
        rollout.completed_windows,
    )
    result.committed_modes = {
        verdict.entity_id: verdict.committed_mode for verdict in result.verdicts
    }
    return result


def _entity_box_at_frame(entity: EntitySpec, frame_idx: float) -> tuple[Vec3, Vec3] | None:
    if not entity.keyframes or not entity.parts:
        return None
    pose = EntityPoseTrajectory.from_entity(entity).evaluate(frame_idx)
    assert pose is not None
    position, rotation = pose
    matrix = rotation.as_matrix()
    centers = [position + matrix @ np.asarray(part.local_offset_m) for part in entity.parts]
    halves = [np.abs(matrix) @ (np.asarray(part.size_m) * 0.5) for part in entity.parts]
    lower = np.min([center - half for center, half in zip(centers, halves, strict=True)], axis=0)
    upper = np.max([center + half for center, half in zip(centers, halves, strict=True)], axis=0)
    center, half = (upper + lower) * 0.5, (upper - lower) * 0.5
    return (float(center[0]), float(center[1]), float(center[2])), (
        float(half[0]),
        float(half[1]),
        float(half[2]),
    )


def _frame_max_overlap(
    boxes: Mapping[str, tuple[Vec3, Vec3]],
    hollow_owners: set[str],
    entity_id: str | None,
) -> float:
    max_norm_overlap = 0.0
    entity_ids = list(boxes)
    for i, aid in enumerate(entity_ids):
        for bid in entity_ids[i + 1 :]:
            if (
                aid in hollow_owners
                or bid in hollow_owners
                or (entity_id is not None and entity_id not in {aid, bid})
            ):
                continue
            (pa, ha), (pb, hb) = boxes[aid], boxes[bid]
            ox = (ha[0] + hb[0]) - abs(pa[0] - pb[0])
            oy = (ha[1] + hb[1]) - abs(pa[1] - pb[1])
            oz = (ha[2] + hb[2]) - abs(pa[2] - pb[2])
            if ox > 0.006 and oy > 0.006 and oz > 0.006:
                pen = min(ox, oy, oz)
                scale = max(0.03, min(*ha, *hb) * 2.0)
                max_norm_overlap = max(max_norm_overlap, min(0.5, pen / scale))
    return max_norm_overlap


def _is_box_supported(
    entity_id: str,
    box: tuple[Vec3, Vec3],
    boxes: Mapping[str, tuple[Vec3, Vec3]],
    floor_z_m: float,
) -> bool:
    pos, half = box
    bottom_z = pos[2] - half[2]
    if bottom_z <= floor_z_m + SUPPORT_PHYSICS.floating_clearance_m:
        return True
    return any(
        oid != entity_id
        and abs(opos[0] - pos[0]) <= (ohalf[0] + half[0])
        and abs(opos[1] - pos[1]) <= (ohalf[1] + half[1])
        and abs((opos[2] + ohalf[2]) - bottom_z) <= SUPPORT_PHYSICS.support_surface_tol_m
        for oid, (opos, ohalf) in boxes.items()
    )


def _kinematic_physical_violations(
    ir: FactorizedSceneIR, entity_id: str | None = None
) -> tuple[float, float]:
    """Measure confirmed unsupported floating and inter-body overlap of pure kinematic playback."""
    autonomous = [
        entity
        for entity in ir.entities
        if entity.forcing == ForcingKind.AUTONOMOUS
        and not entity.is_kinematic_carrier
        and (entity_id is None or entity.entity_id == entity_id)
    ]
    if not autonomous:
        return 0.0, 0.0
    sample_frames = sorted(
        {pose.frame_idx for entity in ir.entities for pose in entity.keyframes}
    ) or [0]
    hollow_owners = {
        entity.entity_id
        for entity in ir.entities
        if any(part.interface == InterfaceKind.HOLLOW_CAVITY for part in entity.parts)
    }
    floating_entities = [entity for entity in autonomous if _replay_checks_floating(ir, entity)]

    floating_checks = 0
    floating_hits = 0
    max_norm_overlap = 0.0
    for frame in sample_frames:
        boxes = {
            entity.entity_id: box
            for entity in ir.entities
            if (box := _entity_box_at_frame(entity, float(frame))) is not None
        }
        for entity in floating_entities:
            box = boxes.get(entity.entity_id)
            if box is None:
                continue
            floating_checks += 1
            if not _is_box_supported(entity.entity_id, box, boxes, ir.floor_z_m):
                floating_hits += 1
        max_norm_overlap = max(
            max_norm_overlap, _frame_max_overlap(boxes, hollow_owners, entity_id)
        )

    floating_ratio = floating_hits / float(floating_checks) if floating_checks > 0 else 0.0
    return floating_ratio, max_norm_overlap


def _replay_entity_penalties(
    diag: PhysicsDiagnostics, entity: EntitySpec, local_overlap: float
) -> tuple[float, float]:
    existing = diag.per_entity_diagnostics.get(entity.entity_id)
    if existing is not None:
        return max(existing.max_pen_norm, local_overlap), existing.flex_max_pen_norm
    if diag.per_entity_max_pen:
        base_pen = diag.per_entity_max_pen.get(entity.entity_id, 0.0)
        deformable = all(part.constitutive in _DEFORMABLE_KINDS for part in entity.parts)
        rigid_pen = local_overlap if deformable else max(base_pen, local_overlap)
        flex_pen = base_pen if deformable else 0.0
        return rigid_pen, flex_pen
    return max(diag.scale_normalized_max_pen, local_overlap), diag.flex_scale_normalized_max_pen


def _run_replay(
    ir: FactorizedSceneIR, backend: PhysicsBackendProtocol, num_steps: int
) -> PhysicsDiagnostics:
    replay = ir.model_copy(deep=True)
    replay.handover_windows = []
    for entity in replay.entities:
        entity.is_kinematic_carrier = True
    session = backend.compile(replay)
    horizon_s = max(num_steps * 0.002, (min(ir.num_frames, num_steps) - 1) / ir.fps)
    advanced = session.advance_to(horizon_s)
    diag = read_session_diagnostics(session, max(1, advanced.steps_taken))
    floating_ratio, norm_overlap = _kinematic_physical_violations(ir)
    per_entity_max_pen = dict(diag.per_entity_max_pen)
    per_entity_floating = dict(diag.per_entity_floating_ratio)
    per_entity_diag = dict(diag.per_entity_diagnostics)
    for entity in ir.entities:
        eid = entity.entity_id
        local_float, local_overlap = _kinematic_physical_violations(ir, eid)
        rigid_pen, flex_pen = _replay_entity_penalties(diag, entity, local_overlap)
        existing = diag.per_entity_diagnostics.get(eid)
        base_float = (
            existing.floating_ratio
            if existing is not None
            else diag.per_entity_floating_ratio.get(eid, 0.0)
        )
        entity_float = max(base_float, local_float)
        per_entity_floating[eid] = entity_float
        if diag.per_entity_max_pen or diag.per_entity_diagnostics or local_overlap > 0.0:
            per_entity_max_pen[eid] = max(
                per_entity_max_pen.get(eid, 0.0), rigid_pen, flex_pen, local_overlap
            )
        effective_support = (
            SupportState.DISPROVED
            if local_float > 0.0
            and entity.support_state == SupportState.UNKNOWN
            and _replay_checks_floating(ir, entity)
            else entity.support_state
        )
        per_entity_diag[eid] = EntityLocalDiagnostics(
            max_pen_norm=rigid_pen,
            flex_max_pen_norm=flex_pen,
            floating_ratio=entity_float,
            pos_err_norm=existing.pos_err_norm if existing is not None else None,
            rot_err_rad=existing.rot_err_rad if existing is not None else None,
            deform_err_norm=existing.deform_err_norm if existing is not None else None,
            observed_samples=existing.observed_samples if existing is not None else 0,
            support_state=effective_support,
        )
    return diag.model_copy(
        update={
            "execution_stage": "replay_baseline",
            "floating_ratio": max(diag.floating_ratio, floating_ratio),
            "scale_normalized_max_pen": max(diag.scale_normalized_max_pen, norm_overlap),
            "per_entity_max_pen": per_entity_max_pen,
            "per_entity_floating_ratio": per_entity_floating,
            "per_entity_diagnostics": per_entity_diag,
        }
    )


def build_committed_execution_ir(
    ir: FactorizedSceneIR,
    committed_modes: Mapping[str, ActivationMode],
) -> FactorizedSceneIR | None:
    """Build the executable mixed-mode IR honoring committed L0/L1/L2/L3 modes and welds."""
    part_owner = {part_id: ent.entity_id for part_id, (ent, _) in ir.part_map().items()}
    kept_ids = {
        entity.entity_id
        for entity in ir.entities
        if committed_modes.get(entity.entity_id) != ActivationMode.L0_OOD
    }
    welded_targets = {
        part_owner[c.part_b]
        for c in ir.constraints
        if c.kind
        in {
            MechanicsConstraintKind.BILATERAL_COUPLING,
            MechanicsConstraintKind.COHESIVE_INTERFACE,
        }
        and c.part_a in part_owner
        and c.part_b in part_owner
        and part_owner[c.part_a] in kept_ids
        and part_owner[c.part_b] in kept_ids
    }
    kept: list[EntitySpec] = []
    for entity in ir.entities:
        mode = committed_modes.get(entity.entity_id)
        if mode == ActivationMode.L0_OOD:
            continue
        is_welded_driven = (
            (not entity.is_kinematic_carrier)
            and (entity.entity_id in welded_targets)
            and mode == ActivationMode.L1_DRIVEN
        )
        kinematic = entity.is_kinematic_carrier or (
            not is_welded_driven
            and mode
            in {
                ActivationMode.L1_DRIVEN,
                ActivationMode.L0_LOW_GAIN,
                ActivationMode.L0_INFEASIBLE,
                ActivationMode.L0_UNVERIFIABLE,
                ActivationMode.L0_INCONSISTENT,
            }
        )
        kept.append(entity.model_copy(update={"is_kinematic_carrier": kinematic}, deep=True))
    if not kept:
        return None
    kept_parts = {part.part_id for entity in kept for part in entity.parts}
    active_dynamic = {
        entity.entity_id
        for entity in kept
        if committed_modes.get(entity.entity_id)
        in {ActivationMode.L2_BRIDGE, ActivationMode.L3_AUTONOMOUS}
    }
    windows = [
        window.model_copy(
            update={
                "entity_ids": [eid for eid in window.entity_ids if eid in active_dynamic],
            }
        )
        for window in ir.handover_windows
        if any(eid in active_dynamic for eid in window.entity_ids)
    ]
    return ir.model_copy(
        update={
            "entities": kept,
            "constraints": [
                c for c in ir.constraints if c.part_a in kept_parts and c.part_b in kept_parts
            ],
            "handover_windows": windows,
        },
        deep=True,
    )


def _schedule_committed_handovers(
    committed_ir: FactorizedSceneIR,
    modes: Mapping[str, ActivationMode],
    handover_states: list[HandoverState] | None,
) -> list[tuple[int, str | None, HandoverState]]:
    if not handover_states:
        return []
    dynamic_ids = {
        entity.entity_id
        for entity in committed_ir.entities
        if not entity.is_kinematic_carrier
        and modes.get(entity.entity_id) in {ActivationMode.L2_BRIDGE, ActivationMode.L3_AUTONOMOUS}
    }
    valid_constraints = {constraint.constraint_id for constraint in committed_ir.constraints}
    window_meta: dict[str, tuple[int, str | None]] = {}
    for window in committed_ir.handover_windows:
        rel = (
            window.constraint_to_release
            if window.constraint_to_release in valid_constraints
            else None
        )
        for entity_id in window.entity_ids:
            window_meta.setdefault(entity_id, (window.start_frame, rel))
    scheduled = [
        (*window_meta.get(state.entity_id, (0, None)), state)
        for state in handover_states
        if state.entity_id in dynamic_ids
    ]
    scheduled.sort(key=lambda item: item[0])
    return scheduled


def _simulate_committed_ir(
    committed_ir: FactorizedSceneIR,
    modes: Mapping[str, ActivationMode],
    backend: PhysicsBackendProtocol,
    *,
    num_steps: int,
    handover_states: list[HandoverState] | None,
) -> PhysicsDiagnostics:
    missing_const, missing_cons = backend.capability.missing_for(committed_ir)
    if missing_const or missing_cons:
        return PhysicsDiagnostics(
            backend_id=backend.capability.backend_id,
            num_steps=num_steps,
            stable=False,
            fatal_error=True,
            execution_stage="committed_mixed_mode",
            notes=["Committed mixed-mode IR requires unsupported backend capabilities"],
        )
    session = backend.compile(committed_ir)
    frame_limit = min(committed_ir.num_frames, num_steps)
    horizon_s = max(num_steps * 0.002, (frame_limit - 1) / committed_ir.fps)
    steps = 0
    for start_frame, constraint_id, state in _schedule_committed_handovers(
        committed_ir, modes, handover_states
    ):
        if start_frame >= frame_limit:
            continue
        target_s = start_frame / committed_ir.fps
        if target_s > session.time_s + 1e-9:
            steps += session.advance_to(target_s).steps_taken
        if constraint_id is not None:
            session.set_constraint_active(constraint_id, False)
        session.inject_state(state)
    if session.time_s < horizon_s - 1e-9:
        steps += session.advance_to(horizon_s).steps_taken
    diag = read_session_diagnostics(session, max(1, steps))
    return diag.model_copy(update={"execution_stage": "committed_mixed_mode"})


def _find_failing_l3_entities(
    committed_ir: FactorizedSceneIR,
    modes: Mapping[str, ActivationMode],
    diag: PhysicsDiagnostics,
) -> tuple[list[tuple[str, ActivationMode]], list[str]]:
    global_ok, global_failures = is_physically_consistent(diag)
    failing: list[tuple[str, ActivationMode]] = []
    notes: list[str] = []
    for entity in committed_ir.entities:
        eid = entity.entity_id
        if modes.get(eid) != ActivationMode.L3_AUTONOMOUS:
            continue
        local_diag = entity_diagnostics(diag, entity)
        expected_airborne = (
            _kinematic_physical_violations(committed_ir, eid)[0]
            if _replay_checks_floating(committed_ir, entity)
            else 0.0
        )
        local_for_gate = (
            local_diag.model_copy(
                update={"floating_ratio": max(0.0, local_diag.floating_ratio - expected_airborne)}
            )
            if expected_airborne > 0.0
            else local_diag
        )
        phys_ok, phys_failures = (
            is_physically_consistent(local_for_gate)
            if _has_local_scope(eid, local_for_gate)
            else (global_ok, global_failures)
        )
        obs_ok = _check_observation_consistency(entity, local_diag)
        reasons: list[str] = []
        target_mode: ActivationMode | None = None
        if not phys_ok:
            reasons.extend(phys_failures)
            target_mode = ActivationMode.L0_INFEASIBLE
        if obs_ok is False:
            reasons.append("observation consistency exceeded tolerance")
            target_mode = target_mode or ActivationMode.L0_INCONSISTENT
        elif obs_ok is None:
            reasons.append("observation consistency unverifiable (no valid samples)")
            target_mode = target_mode or ActivationMode.L0_UNVERIFIABLE
        if reasons and target_mode is not None:
            failing.append((eid, target_mode))
            notes.append(f"Downgraded {eid} to {target_mode.value}: {'; '.join(reasons)}")
    return failing, notes


def recheck_committed_execution(
    ir: FactorizedSceneIR,
    committed_modes: Mapping[str, ActivationMode],
    backend: PhysicsBackendProtocol,
    *,
    num_steps: int = 60,
    handover_states: list[HandoverState] | None = None,
) -> CommittedRecheckResult:
    """Re-simulate committed mixed-mode IR and monotonically downgrade failing L3 to fixed point."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    modes = dict(committed_modes)
    downgraded: list[str] = []
    notes: list[str] = []
    max_rounds = sum(1 for m in modes.values() if m == ActivationMode.L3_AUTONOMOUS) + 1

    committed_ir = build_committed_execution_ir(ir, modes)
    if committed_ir is None:
        return CommittedRecheckResult(
            ir=ir.model_copy(deep=True),
            committed_modes=modes,
            diagnostics=None,
            consistent=True,
            downgraded_entities=[],
            notes=["No executable entities after excluding L0_OOD"],
        )

    diag: PhysicsDiagnostics | None = None
    for _ in range(max_rounds):
        committed_ir = build_committed_execution_ir(ir, modes)
        if committed_ir is None:
            return CommittedRecheckResult(
                ir=ir.model_copy(deep=True),
                committed_modes=modes,
                diagnostics=None,
                consistent=True,
                downgraded_entities=downgraded,
                notes=notes,
            )
        diag = _simulate_committed_ir(
            committed_ir, modes, backend, num_steps=num_steps, handover_states=handover_states
        )
        failing, round_notes = _find_failing_l3_entities(committed_ir, modes, diag)
        if not failing:
            return CommittedRecheckResult(
                ir=committed_ir,
                committed_modes=modes,
                diagnostics=diag,
                consistent=is_physically_consistent(diag)[0],
                downgraded_entities=downgraded,
                notes=notes,
            )
        # Monotonic single-worst downgrade per round (Proposition 3): avoids collateral demotions.
        worst_idx = 0
        worst_score = -1.0
        for idx, (eid, _mode) in enumerate(failing):
            ld = diag.per_entity_diagnostics.get(eid)
            score = (
                (ld.max_pen_norm + ld.floating_ratio + (ld.pos_err_norm or 0.0))
                if ld is not None
                else 1.0
            )
            if score > worst_score:
                worst_score = score
                worst_idx = idx
        target_eid, target_mode = failing[worst_idx]
        notes.append(round_notes[worst_idx])
        modes[target_eid] = target_mode
        if target_eid not in downgraded:
            downgraded.append(target_eid)

    assert committed_ir is not None
    return CommittedRecheckResult(
        ir=committed_ir,
        committed_modes=modes,
        diagnostics=diag,
        consistent=False,
        downgraded_entities=downgraded,
        notes=notes,
    )
