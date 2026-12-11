"""Exhaustive tests for the 8-branch tri-state selective gating engine (Proposition 2)."""

from __future__ import annotations

import itertools
import math

import pytest

from real2sim_layered.agent.worthiness import decide_activation_mode, evaluate_entity_worthiness
from real2sim_layered.schemas.ir import (
    ActivationMode,
    EntitySpec,
    ForcingKind,
    ModeDecision,
    ObservabilityKind,
    PartSpec,
)
from real2sim_layered.schemas.models import SupportState

_DRIVEN_FORCINGS = frozenset(
    {ForcingKind.AGENT_GRASP, ForcingKind.TOOL_MEDIATED, ForcingKind.SELF_ACTUATED}
)


def _make_entity(
    *,
    forcing: ForcingKind = ForcingKind.AUTONOMOUS,
    is_kinematic_carrier: bool = False,
    observability: ObservabilityKind = ObservabilityKind.FULLY_VISIBLE,
) -> EntitySpec:
    return EntitySpec(
        entity_id="obj",
        label="obj",
        forcing=forcing,
        is_kinematic_carrier=is_kinematic_carrier,
        observability=observability,
        parts=[PartSpec(part_id="obj_part", label="obj_part")],
    )


def _reference_branch(
    *,
    n1_reachable: bool,
    driven: bool,
    physically_consistent: bool,
    require_physical_trigger: bool,
    has_physical_trigger: bool,
    obs_consistent: bool | None,
    delta: float,
    threshold_delta: float,
) -> tuple[int, ActivationMode]:
    """Independent 8-branch oracle matching the exact selective gating specification."""
    rules: tuple[tuple[bool, tuple[int, ActivationMode]], ...] = (
        (not n1_reachable, (1, ActivationMode.L0_OOD)),
        (driven, (2, ActivationMode.L1_DRIVEN)),
        (not physically_consistent, (3, ActivationMode.L0_INFEASIBLE)),
        (require_physical_trigger and not has_physical_trigger, (4, ActivationMode.L0_LOW_GAIN)),
        (obs_consistent is None, (5, ActivationMode.L0_UNVERIFIABLE)),
        (obs_consistent is False, (6, ActivationMode.L0_INCONSISTENT)),
        (delta > threshold_delta, (7, ActivationMode.L3_AUTONOMOUS)),
    )
    for matched, outcome in rules:
        if matched:
            return outcome
    return 8, ActivationMode.L0_LOW_GAIN


def test_decide_activation_mode_exhaustive_proposition_2() -> None:
    """Every input tuple maps deterministically to exactly one branch; unknown obs never yields L3."""
    threshold = 0.02
    delta_samples = (-0.10, 0.0, threshold, 0.05)
    hit_branches: set[int] = set()
    hit_modes: set[ActivationMode] = set()

    combinations = itertools.product(
        (False, True),  # n1_reachable
        (False, True),  # driven
        (False, True),  # physically_consistent
        (False, True),  # require_physical_trigger
        (False, True),  # has_physical_trigger
        (True, False, None),  # obs_consistent (tri-state)
        delta_samples,  # delta
    )
    count = 0
    for (
        n1_reachable,
        driven,
        physically_consistent,
        require_physical_trigger,
        has_physical_trigger,
        obs_consistent,
        delta,
    ) in combinations:
        count += 1
        expected_branch, expected_mode = _reference_branch(
            n1_reachable=n1_reachable,
            driven=driven,
            physically_consistent=physically_consistent,
            require_physical_trigger=require_physical_trigger,
            has_physical_trigger=has_physical_trigger,
            obs_consistent=obs_consistent,
            delta=delta,
            threshold_delta=threshold,
        )
        decision = decide_activation_mode(
            n1_reachable=n1_reachable,
            driven=driven,
            physically_consistent=physically_consistent,
            has_physical_trigger=has_physical_trigger,
            obs_consistent=obs_consistent,
            delta=delta,
            threshold_delta=threshold,
            require_physical_trigger=require_physical_trigger,
        )
        repeat = decide_activation_mode(
            n1_reachable=n1_reachable,
            driven=driven,
            physically_consistent=physically_consistent,
            has_physical_trigger=has_physical_trigger,
            obs_consistent=obs_consistent,
            delta=delta,
            threshold_delta=threshold,
            require_physical_trigger=require_physical_trigger,
        )

        assert isinstance(decision, ModeDecision)
        assert decision == repeat
        assert decision.level == expected_mode
        assert decision.reason.strip() != ""
        assert decision.level != ActivationMode.L2_BRIDGE

        if obs_consistent is None:
            assert decision.level != ActivationMode.L3_AUTONOMOUS
        if obs_consistent is False:
            assert decision.level != ActivationMode.L3_AUTONOMOUS

        hit_branches.add(expected_branch)
        hit_modes.add(decision.level)

    assert count == 2 * 2 * 2 * 2 * 2 * 3 * len(delta_samples)
    assert hit_branches == {1, 2, 3, 4, 5, 6, 7, 8}
    assert hit_modes == {
        ActivationMode.L0_OOD,
        ActivationMode.L1_DRIVEN,
        ActivationMode.L0_INFEASIBLE,
        ActivationMode.L0_LOW_GAIN,
        ActivationMode.L0_UNVERIFIABLE,
        ActivationMode.L0_INCONSISTENT,
        ActivationMode.L3_AUTONOMOUS,
    }


def test_evaluate_entity_worthiness_exhaustive_matches_mode_decision() -> None:
    """WorthinessVerdict.committed_mode and reason match ModeDecision across all forcing/gate tuples."""
    threshold = 0.02
    loss_pairs = (
        (0.0, 0.0),  # former zero_clean loophole must never promote to L3
        (0.02, 0.0),  # exact boundary delta == threshold
        (0.10, 0.0),  # strict positive gain delta > threshold
        (0.0, 0.10),  # negative gain
    )

    for (
        forcing,
        is_kinematic_carrier,
        n1_reachable,
        physically_consistent,
        has_physical_trigger,
        obs_consistent,
        (kinematic_loss, physics_loss),
    ) in itertools.product(
        tuple(ForcingKind),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (True, False, None),
        loss_pairs,
    ):
        entity = _make_entity(forcing=forcing, is_kinematic_carrier=is_kinematic_carrier)
        expected_driven = is_kinematic_carrier or forcing in _DRIVEN_FORCINGS
        expected_delta = kinematic_loss - physics_loss

        direct = decide_activation_mode(
            n1_reachable=n1_reachable,
            driven=expected_driven,
            physically_consistent=physically_consistent,
            has_physical_trigger=has_physical_trigger,
            obs_consistent=obs_consistent,
            delta=expected_delta,
            threshold_delta=threshold,
            require_physical_trigger=True,
        )
        verdict = evaluate_entity_worthiness(
            entity,
            n1_reachable=n1_reachable,
            has_physical_trigger=has_physical_trigger,
            kinematic_loss=kinematic_loss,
            physics_loss=physics_loss,
            threshold_delta=threshold,
            physically_consistent=physically_consistent,
            obs_consistent=obs_consistent,
        )

        assert verdict.committed_mode == direct.level
        assert verdict.reason == direct.reason
        assert verdict.n1_reachable is n1_reachable
        assert verdict.n2_active_dof is (not expected_driven)
        assert verdict.n3_physical_trigger is has_physical_trigger
        assert verdict.obs_consistent is obs_consistent
        assert verdict.delta_phys == pytest.approx(expected_delta)

        if obs_consistent is None:
            assert verdict.committed_mode != ActivationMode.L3_AUTONOMOUS
        if kinematic_loss == physics_loss == 0.0:
            assert verdict.committed_mode != ActivationMode.L3_AUTONOMOUS


@pytest.mark.parametrize(
    ("forcing", "is_kinematic_carrier"),
    [
        (ForcingKind.AGENT_GRASP, False),
        (ForcingKind.TOOL_MEDIATED, False),
        (ForcingKind.SELF_ACTUATED, False),
        (ForcingKind.AUTONOMOUS, True),
    ],
)
def test_all_driven_encodings_commit_l1_even_with_trigger_and_gain(
    forcing: ForcingKind,
    is_kinematic_carrier: bool,
) -> None:
    """Branch 2 takes precedence over feasibility, trigger, observation, and gain gates."""
    entity = _make_entity(forcing=forcing, is_kinematic_carrier=is_kinematic_carrier)
    verdict = evaluate_entity_worthiness(
        entity,
        n1_reachable=True,
        has_physical_trigger=True,
        kinematic_loss=1.0,
        physics_loss=0.0,
        physically_consistent=False,
        obs_consistent=True,
    )
    assert verdict.committed_mode == ActivationMode.L1_DRIVEN
    assert verdict.n2_active_dof is False


def test_zero_clean_loophole_removed_even_with_zero_threshold() -> None:
    """Zero kinematic and physics loss does not bypass strict delta > threshold_delta."""
    entity = _make_entity()
    verdict_default = evaluate_entity_worthiness(
        entity,
        n1_reachable=True,
        has_physical_trigger=True,
        kinematic_loss=0.0,
        physics_loss=0.0,
        obs_consistent=True,
    )
    assert verdict_default.committed_mode == ActivationMode.L0_LOW_GAIN

    verdict_zero_thresh = evaluate_entity_worthiness(
        entity,
        n1_reachable=True,
        has_physical_trigger=True,
        kinematic_loss=0.0,
        physics_loss=0.0,
        threshold_delta=0.0,
        obs_consistent=True,
    )
    assert verdict_zero_thresh.committed_mode == ActivationMode.L0_LOW_GAIN


def test_omitted_obs_consistent_defaults_to_unverifiable() -> None:
    """Omitting obs_consistent must default to None and abstain as L0_UNVERIFIABLE."""
    entity = _make_entity(observability=ObservabilityKind.ENCLOSED_UNOBSERVED)
    verdict = evaluate_entity_worthiness(
        entity,
        n1_reachable=True,
        has_physical_trigger=True,
        kinematic_loss=1.0,
        physics_loss=0.0,
        support_state=SupportState.DISPROVED,
        start_frame=2,
        end_frame=8,
    )
    assert verdict.obs_consistent is None
    assert verdict.committed_mode == ActivationMode.L0_UNVERIFIABLE
    assert verdict.observability == ObservabilityKind.ENCLOSED_UNOBSERVED
    assert verdict.support_state == SupportState.DISPROVED
    assert (verdict.start_frame, verdict.end_frame) == (2, 8)


def test_require_physical_trigger_false_reaches_obs_and_gain_branches() -> None:
    """Disabling N3 trigger requirement forwards directly to tri-state obs and gain checks."""
    entity = _make_entity()
    assert (
        evaluate_entity_worthiness(
            entity,
            n1_reachable=True,
            has_physical_trigger=False,
            kinematic_loss=0.5,
            physics_loss=0.0,
            obs_consistent=None,
            require_physical_trigger=False,
        ).committed_mode
        == ActivationMode.L0_UNVERIFIABLE
    )
    assert (
        evaluate_entity_worthiness(
            entity,
            n1_reachable=True,
            has_physical_trigger=False,
            kinematic_loss=0.5,
            physics_loss=0.0,
            obs_consistent=False,
            require_physical_trigger=False,
        ).committed_mode
        == ActivationMode.L0_INCONSISTENT
    )
    assert (
        evaluate_entity_worthiness(
            entity,
            n1_reachable=True,
            has_physical_trigger=False,
            kinematic_loss=0.5,
            physics_loss=0.0,
            obs_consistent=True,
            require_physical_trigger=False,
        ).committed_mode
        == ActivationMode.L3_AUTONOMOUS
    )


def test_nan_delta_falls_back_safely_to_low_gain() -> None:
    """NaN delta never satisfies delta > threshold_delta and lands deterministically in branch 8."""
    decision = decide_activation_mode(
        n1_reachable=True,
        driven=False,
        physically_consistent=True,
        has_physical_trigger=True,
        obs_consistent=True,
        delta=math.nan,
        threshold_delta=0.02,
    )
    assert decision.level == ActivationMode.L0_LOW_GAIN


def test_evaluate_entity_worthiness_input_validation() -> None:
    """Invalid options, losses, or frame ranges fail loudly."""
    entity = _make_entity()
    unknown_opts: dict[str, object] = {"bogus": True}
    with pytest.raises(TypeError, match="Unexpected worthiness arguments"):
        evaluate_entity_worthiness(
            entity,
            n1_reachable=True,
            has_physical_trigger=True,
            kinematic_loss=0.1,
            physics_loss=0.0,
            **unknown_opts,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="finite and nonnegative"):
        evaluate_entity_worthiness(
            entity,
            n1_reachable=True,
            has_physical_trigger=True,
            kinematic_loss=-0.1,
            physics_loss=0.0,
            obs_consistent=True,
        )
    with pytest.raises(ValueError, match="end_frame"):
        evaluate_entity_worthiness(
            entity,
            n1_reachable=True,
            has_physical_trigger=True,
            kinematic_loss=0.1,
            physics_loss=0.0,
            obs_consistent=True,
            start_frame=5,
            end_frame=3,
        )
