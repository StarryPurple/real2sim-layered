"""Bounded diagnostic feedback with capability validation on every revision."""

from __future__ import annotations

import math
from collections.abc import Callable

from real2sim_layered.agent.handover import read_session_diagnostics
from real2sim_layered.schemas.ir import DiagnosticRevision, FactorizedSceneIR, PhysicsDiagnostics
from real2sim_layered.schemas.pipeline import FactorizedReasonerProtocol, PhysicsBackendProtocol
from real2sim_layered.sim.registry import CapabilityMismatchError


def is_physically_consistent(
    diag: PhysicsDiagnostics,
    *,
    max_pen_ratio: float = 0.08,
    max_floating_ratio: float = 0.45,
    max_vel_jump_mps: float = 4.0,
    max_flex_pen_ratio: float = 0.2,
) -> tuple[bool, list[str]]:
    """Reject fatal solver errors, warnings, cavity conflict and excessive local residuals."""
    if not all(
        math.isfinite(value) and value >= 0
        for value in (max_pen_ratio, max_floating_ratio, max_vel_jump_mps, max_flex_pen_ratio)
    ):
        raise ValueError("diagnostic thresholds must be finite and nonnegative")
    failures: list[str] = []
    if diag.fatal_error:
        failures.append("fatal solver error detected")
    elif not diag.stable:
        failures.append("solver is unstable")
    for name, limit in (
        ("scale_normalized_max_pen", max_pen_ratio),
        ("flex_scale_normalized_max_pen", max_flex_pen_ratio),
        ("floating_ratio", max_floating_ratio),
        ("handover_max_vel_jump_mps", max_vel_jump_mps),
    ):
        value = getattr(diag, name)
        if not math.isfinite(value) or value > limit:
            failures.append(f"{name}={value!r} exceeds {limit!r} or is nonfinite")
    if diag.cavity_conflict_detected:
        failures.append("cavity conflict detected")
    failures.extend(
        f"solver warning {name}: {count}"
        for name, count in sorted(diag.warning_flags.items())
        if count
    )
    return not failures, failures


def _refine_rollouts(
    ir: FactorizedSceneIR,
    reasoner: FactorizedReasonerProtocol | None,
    rollout: Callable[[FactorizedSceneIR], PhysicsDiagnostics],
    max_rounds: int,
) -> tuple[FactorizedSceneIR, PhysicsDiagnostics, list[DiagnosticRevision], bool]:
    if max_rounds < 0:
        raise ValueError("max_rounds must be nonnegative")
    current = ir.model_copy(deep=True)
    diagnostics = rollout(current)
    consistent, failures = is_physically_consistent(diagnostics)
    revisions: list[DiagnosticRevision] = []
    for round_idx in range(1, max_rounds + 1):
        if consistent or reasoner is None:
            break
        candidate, changes = reasoner.refine(
            current.model_copy(deep=True), diagnostics.model_copy(deep=True), round_idx
        )
        candidate = FactorizedSceneIR.model_validate(candidate.model_dump())
        if {entity.entity_id for entity in candidate.entities} != {
            entity.entity_id for entity in current.entities
        }:
            raise ValueError("diagnostic refinement must preserve entity identities")
        diagnostics = rollout(candidate)
        consistent, next_failures = is_physically_consistent(diagnostics)
        revisions.append(
            DiagnosticRevision(
                round_idx=round_idx,
                triggered_by=failures,
                applied_changes=changes,
                resolved=consistent,
            )
        )
        current, failures = candidate, next_failures
    return current, diagnostics, revisions, consistent


def run_diagnostic_refinement(
    ir: FactorizedSceneIR,
    backend: PhysicsBackendProtocol,
    reasoner: FactorizedReasonerProtocol | None,
    *,
    num_steps: int = 60,
    max_rounds: int = 2,
) -> tuple[FactorizedSceneIR, PhysicsDiagnostics, list[DiagnosticRevision], bool]:
    """Run the original hypothesis plus at most max_rounds simulator-verified revisions."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")

    def rollout(candidate: FactorizedSceneIR) -> PhysicsDiagnostics:
        missing_constitutive, missing_constraints = backend.capability.missing_for(candidate)
        if missing_constitutive or missing_constraints:
            raise CapabilityMismatchError(
                backend.capability.backend_id, missing_constitutive, missing_constraints
            )
        session = backend.compile(candidate)
        session.advance_to(num_steps * 0.002)
        return read_session_diagnostics(session, num_steps)

    return _refine_rollouts(ir, reasoner, rollout, max_rounds)
