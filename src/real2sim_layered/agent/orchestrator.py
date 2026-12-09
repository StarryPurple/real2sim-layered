"""Capability-gated scene execution with diagnostic-only counterfactual scoring.

The IR carries no camera calibration or observed masks. Automatic handovers therefore
retain observed anchor depth, and worthiness uses matched diagnostic residuals rather
than claiming a visual reconstruction loss. Calibrated callers can use the public bridge.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from real2sim_layered.agent.handover import (
    bridge_handover_window,
    compute_despiked_release_velocity,
    observability_visual_weight,
    run_clearance_and_inject,
)
from real2sim_layered.agent.preflight import run_preflight_checks
from real2sim_layered.agent.refiner import _refine_rollouts, is_physically_consistent
from real2sim_layered.agent.worthiness import evaluate_entity_worthiness
from real2sim_layered.schemas.ir import (
    ActivationMode,
    DiagnosticRevision,
    EntitySpec,
    FactorizedSceneIR,
    ForcingKind,
    HandoverState,
    HandoverWindow,
    InterfaceKind,
    ObservabilityKind,
    PhysicsDiagnostics,
    WorthinessVerdict,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.schemas.pipeline import (
    FactorizedReasonerProtocol,
    PhysicsBackendProtocol,
    PhysicsSessionProtocol,
    PipelineProfile,
    PreflightOutcome,
    PreflightReport,
    SlotCapabilitySpec,
)
from real2sim_layered.sim.registry import BackendRegistry, CapabilityMismatchError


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


def _diagnostic_loss(diag: PhysicsDiagnostics, obs: ObservabilityKind) -> float:
    weight = observability_visual_weight(obs)
    feasibility = (
        diag.scale_normalized_max_pen + diag.floating_ratio + float(diag.cavity_conflict_detected)
    )
    momentum = min(diag.handover_max_vel_jump_mps / 4.0, 1.0)
    loss = feasibility + (1 - weight) * momentum + float(not diag.stable)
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
    session: PhysicsSessionProtocol, window: HandoverWindow, entity: EntitySpec, fps: float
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

    def score(position: Vec3) -> tuple[float, float, bool]:
        try:
            session.inject_state(
                HandoverState(
                    entity_id=entity.entity_id,
                    position_m=position,
                    quat_wxyz=history[-1].quat_wxyz,
                    linear_vel_mps=velocity,
                )
            )
            session.step()
            diag = session.read_diagnostics(1)
            consistent, _ = is_physically_consistent(diag)
            stability = max(0.0, 1.0 - _diagnostic_loss(diag, window.observability))
            return 0.0, stability, consistent
        finally:
            session.restore(snapshot)

    proposals = bridge_handover_window(
        window.model_copy(update={"entity_ids": [entity.entity_id]}),
        camera_pos=history[-1].position,
        anchor_pos=history[-1].position,
        pre_release_positions=[pose.position for pose in history],
        timestamps=[pose.frame_idx / fps for pose in history],
        score_fn=score,
    )
    return [
        proposal.model_copy(update={"quat_wxyz": history[-1].quat_wxyz}) for proposal in proposals
    ]


def _apply_window(
    session: PhysicsSessionProtocol, ir: FactorizedSceneIR, window: HandoverWindow
) -> tuple[list[HandoverState], set[str], int]:
    snapshot = session.snapshot()
    accepted: list[HandoverState] = []
    elapsed = 0
    entities = {entity.entity_id: entity for entity in ir.entities}
    try:
        for identity in window.entity_ids:
            entity = entities[identity]
            part_a, part_b = _clearance_pair(ir, window, entity)
            proposals = _anchor_proposals(session, window, entity, ir.fps)
            for proposal in proposals:
                cleared, steps = run_clearance_and_inject(
                    session, window, proposal, part_a=part_a, part_b=part_b
                )
                if cleared:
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
    handovers: list[HandoverState] = field(default_factory=list)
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
        cursor = 0
        for window in sorted(ir.handover_windows, key=lambda item: item.start_frame):
            target = min(self.num_steps, window.start_frame)
            if target > cursor:
                session.step(target - cursor)
            cursor = max(cursor, target)
            if window.start_frame >= self.num_steps:
                continue
            states, failed, elapsed = _apply_window(session, ir, window)
            cursor += elapsed
            self.handovers.extend(states)
            self.failed.update(failed)
        if cursor < self.num_steps:
            session.step(self.num_steps - cursor)
        diag = session.read_diagnostics(max(self.num_steps, cursor))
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
) -> list[WorthinessVerdict]:
    triggered = {
        identity
        for window in ir.handover_windows
        if window.start_frame < num_steps
        for identity in window.entity_ids
    }
    verdicts = []
    for entity in ir.entities:
        verdict = evaluate_entity_worthiness(
            entity,
            n1_reachable=entity.entity_id not in unsupported,
            has_physical_trigger=entity.entity_id in triggered
            or entity.observability != ObservabilityKind.FULLY_VISIBLE,
            kinematic_loss=_diagnostic_loss(baseline, entity.observability) if baseline else 0.0,
            physics_loss=_diagnostic_loss(diagnostics, entity.observability)
            if diagnostics
            else 0.0,
            end_frame=min(ir.num_frames, num_steps) - 1,
            physically_consistent=consistent and entity.entity_id not in failed,
        )
        if entity.entity_id in failed:
            verdict.committed_mode = ActivationMode.L0_INFEASIBLE
            verdict.reason = "Handover proposals were infeasible or clearance timed out"
        verdicts.append(verdict)
    return verdicts


def execute_factorized_scene(
    ir: FactorizedSceneIR,
    profile: PipelineProfile,
    registry: BackendRegistry,
    *,
    slot_caps: dict[str, SlotCapabilitySpec] | None = None,
    reasoner: FactorizedReasonerProtocol | None = None,
    num_steps: int = 60,
) -> SceneExecutionResult:
    """Preflight, abstain outside capability, refine simulation, and compare matched replay."""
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
    rollout = _SceneRollout(backend, num_steps, profile.on_unsupported_capability == "fail_closed")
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
        result.revisions = revisions
        result.handover_states = list(rollout.handovers)
        unsupported.update(rollout.unsupported)
        replay = _reachable_ir(refined, rollout.unsupported)
        if replay is not None:
            baseline = _run_replay(replay, backend, diagnostics.num_steps)
    result.verdicts = _verdicts(
        result.ir, unsupported, rollout.failed, baseline, result.diagnostics, consistent, num_steps
    )
    result.committed_modes = {
        verdict.entity_id: verdict.committed_mode for verdict in result.verdicts
    }
    return result


def _entity_box_at_frame(entity: EntitySpec, frame_idx: float) -> tuple[Vec3, Vec3] | None:
    if not entity.keyframes or not entity.parts:
        return None
    ordered = sorted(entity.keyframes, key=lambda pose: pose.frame_idx)
    if frame_idx <= ordered[0].frame_idx:
        pos = ordered[0].position
    elif frame_idx >= ordered[-1].frame_idx:
        pos = ordered[-1].position
    else:
        pos = ordered[-1].position
        for left, right in itertools.pairwise(ordered):
            if left.frame_idx <= frame_idx <= right.frame_idx:
                span = max(1, right.frame_idx - left.frame_idx)
                t = (frame_idx - left.frame_idx) / float(span)
                pos = (
                    left.position[0] + t * (right.position[0] - left.position[0]),
                    left.position[1] + t * (right.position[1] - left.position[1]),
                    left.position[2] + t * (right.position[2] - left.position[2]),
                )
                break
    half = (
        max(part.size_m[0] for part in entity.parts) * 0.5,
        max(part.size_m[1] for part in entity.parts) * 0.5,
        max(part.size_m[2] for part in entity.parts) * 0.5,
    )
    return pos, half


def _kinematic_physical_violations(ir: FactorizedSceneIR) -> tuple[float, float]:
    """Measure unsupported floating and inter-body overlap of pure kinematic playback."""
    autonomous = [
        entity
        for entity in ir.entities
        if entity.forcing == ForcingKind.AUTONOMOUS and not entity.is_kinematic_carrier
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

    floating_checks = 0
    floating_hits = 0
    max_norm_overlap = 0.0
    for frame in sample_frames:
        boxes = {
            entity.entity_id: box
            for entity in ir.entities
            if (box := _entity_box_at_frame(entity, float(frame))) is not None
        }
        for entity in autonomous:
            box = boxes.get(entity.entity_id)
            if box is None:
                continue
            floating_checks += 1
            pos, half = box
            bottom_z = pos[2] - half[2]
            if bottom_z > ir.floor_z_m + 0.028:
                supported = any(
                    oid != entity.entity_id
                    and abs(opos[0] - pos[0]) <= (ohalf[0] + half[0])
                    and abs(opos[1] - pos[1]) <= (ohalf[1] + half[1])
                    and abs((opos[2] + ohalf[2]) - bottom_z) <= 0.03
                    for oid, (opos, ohalf) in boxes.items()
                )
                if not supported:
                    floating_hits += 1
        entity_ids = list(boxes)
        for i, aid in enumerate(entity_ids):
            for bid in entity_ids[i + 1 :]:
                if aid in hollow_owners or bid in hollow_owners:
                    continue
                (pa, ha), (pb, hb) = boxes[aid], boxes[bid]
                ox = (ha[0] + hb[0]) - abs(pa[0] - pb[0])
                oy = (ha[1] + hb[1]) - abs(pa[1] - pb[1])
                oz = (ha[2] + hb[2]) - abs(pa[2] - pb[2])
                if ox > 0.006 and oy > 0.006 and oz > 0.006:
                    pen = min(ox, oy, oz)
                    scale = max(0.03, min(*ha, *hb) * 2.0)
                    max_norm_overlap = max(max_norm_overlap, min(0.5, pen / scale))

    floating_ratio = floating_hits / float(floating_checks) if floating_checks > 0 else 0.0
    return floating_ratio, max_norm_overlap


def _run_replay(
    ir: FactorizedSceneIR, backend: PhysicsBackendProtocol, num_steps: int
) -> PhysicsDiagnostics:
    replay = ir.model_copy(deep=True)
    replay.handover_windows = []
    for entity in replay.entities:
        entity.is_kinematic_carrier = True
    session = backend.compile(replay)
    session.step(num_steps)
    diag = session.read_diagnostics(num_steps)
    floating_ratio, norm_overlap = _kinematic_physical_violations(ir)
    return diag.model_copy(
        update={
            "floating_ratio": max(diag.floating_ratio, floating_ratio),
            "scale_normalized_max_pen": max(diag.scale_normalized_max_pen, norm_overlap),
        }
    )
