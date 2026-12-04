"""Unit tests for layered topology compilation, Phi_bridge handover, and causal hybrid rollout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from real2sim_layered import agent as agent_pkg
from real2sim_layered.agent import (
    LayeredRolloutResult,
    bridge_handover_window,
    calibrate_depth_along_camera_ray,
    compile_router_output_to_plan,
    compute_despiked_release_velocity,
    evaluate_physics_worthiness,
    run_layered_hybrid_rollout,
    step_clearance_gate,
)
from real2sim_layered.schemas import (
    ConstraintKind,
    DynamicCueSummary,
    HandoverProposal,
    HandoverWindow,
    InteractionGraph,
    InteractionInterval,
    KeyframePose,
    LayeredMode,
    LineageKind,
    MvoikCase,
    ObjectEntity,
    ObjectRoutingDecision,
    PhysicalRegime,
    PhysicsRouterOutput,
    SceneObjectSpec,
    StiffnessTier,
    UnifiedPhysicsDiagnostics,
    Vec3,
)


def _make_active_cues() -> DynamicCueSummary:
    return DynamicCueSummary(
        cutoff_frame=20,
        frame_indices=[0, 5, 10, 15],
        mean_flow_mag=[0.4, 2.2, 3.8, 1.5],
        mask_area_delta=[0.0, 0.08, -0.12, 0.02],
        contact_proximity_px=[40.0, 12.0, 4.0, 18.0],
        detected_split_frame=10,
    )


def _make_static_cues() -> DynamicCueSummary:
    return DynamicCueSummary(
        cutoff_frame=20,
        frame_indices=[0, 5, 10, 15],
        mean_flow_mag=[0.0, 0.1, 0.05, 0.0],
        mask_area_delta=[0.0, 0.01, -0.01, 0.0],
        contact_proximity_px=[120.0, 118.0, 119.0, 121.0],
    )


def _make_dummy_case(
    tmp_path: Path,
    *,
    num_frames: int = 20,
    regime: PhysicalRegime = PhysicalRegime.RIGID,
) -> MvoikCase:
    frames = [tmp_path / f"frame_{idx:03d}.png" for idx in range(num_frames)]
    return MvoikCase(
        case_id="case_anon_01",
        regime=regime,
        input_dir=tmp_path,
        eval_gt_dir=tmp_path,
        input_frames=frames,
        eval_views={"eval_0": frames},
        num_frames=num_frames,
        width=160,
        height=120,
    )


def _make_base_object(
    object_id: str,
    pos: Vec3 = (0.0, 0.0, 0.08),
    size_m: Vec3 = (0.04, 0.04, 0.04),
) -> SceneObjectSpec:
    return SceneObjectSpec(
        object_id=object_id,
        label=object_id,
        primitive="box",
        size_m=size_m,
        mass_kg=0.25,
        keyframes=[
            KeyframePose(frame_idx=0, position=pos),
            KeyframePose(frame_idx=5, position=(pos[0] + 0.02, pos[1], pos[2])),
            KeyframePose(frame_idx=10, position=(pos[0] + 0.04, pos[1], pos[2])),
        ],
    )


def _make_ikg(
    case_id: str,
    regime: PhysicalRegime,
    object_ids: list[str],
) -> InteractionGraph:
    return InteractionGraph(
        case_id=case_id,
        summary="Synthetic interaction fixture.",
        dominant_regime=regime,
        objects=[ObjectEntity(object_id=oid, label=oid) for oid in object_ids],
        intervals=[
            InteractionInterval(
                start_frame=0,
                end_frame=15,
                subject_id=object_ids[0],
                object_id=object_ids[-1],
                action="interacts",
                regime=regime,
                requires_physics_escalation=True,
            )
        ],
    )


# ---------------------------------------------------------------------------
# 1. evaluate_physics_worthiness
# ---------------------------------------------------------------------------


def test_physics_worthiness_ood_abstention() -> None:
    decision = ObjectRoutingDecision(
        object_id="cola_jet",
        lineage=LineageKind.OOD_ABSTAIN,
        mode=LayeredMode.L0_OOD,
    )
    verdict = evaluate_physics_worthiness(
        "cola_jet",
        decision,
        _make_active_cues(),
        kinematic_loss=0.5,
        physics_loss=0.1,
    )
    assert verdict.n1_reachable is False
    assert verdict.n2_active_dof is False
    assert verdict.committed_mode == LayeredMode.L0_OOD


def test_physics_worthiness_infeasible_abstention() -> None:
    decision = ObjectRoutingDecision(
        object_id="apple_left",
        lineage=LineageKind.PRE_BISECTED,
        mode=LayeredMode.L3_RIGID,
    )
    verdict = evaluate_physics_worthiness(
        "apple_left",
        decision,
        _make_active_cues(),
        kinematic_loss=0.4,
        physics_loss=0.05,
        feasible=False,
    )
    assert verdict.n1_reachable is True
    assert verdict.committed_mode == LayeredMode.L0_INFEASIBLE


def test_physics_worthiness_low_gain_outcomes() -> None:
    active_cues = _make_active_cues()

    # Case A: passes N1-N3, but Delta_phys <= threshold_delta
    rigid_dec = ObjectRoutingDecision(
        object_id="brick",
        lineage=LineageKind.RIGID_FREE,
        mode=LayeredMode.L3_RIGID,
    )
    low_gain = evaluate_physics_worthiness(
        "brick",
        rigid_dec,
        active_cues,
        kinematic_loss=0.10,
        physics_loss=0.09,
        threshold_delta=0.02,
    )
    assert low_gain.n1_reachable is True
    assert low_gain.n2_active_dof is True
    assert low_gain.n3_physical_trigger is True
    assert low_gain.delta_phys == pytest.approx(0.01)
    assert low_gain.committed_mode == LayeredMode.L0_LOW_GAIN

    # Case B: externally locked carry fails N2
    carry_dec = ObjectRoutingDecision(
        object_id="held_cup",
        lineage=LineageKind.COEXISTING,
        mode=LayeredMode.L1_CARRY,
        carrier_id="hand",
    )
    no_dof = evaluate_physics_worthiness(
        "held_cup",
        carry_dec,
        active_cues,
        kinematic_loss=0.40,
        physics_loss=0.05,
    )
    assert no_dof.n2_active_dof is False
    assert no_dof.committed_mode == LayeredMode.L0_LOW_GAIN

    # Case C: static scene fails N3
    no_trigger = evaluate_physics_worthiness(
        "brick",
        rigid_dec,
        _make_static_cues(),
        kinematic_loss=0.40,
        physics_loss=0.05,
    )
    assert no_trigger.n3_physical_trigger is False
    assert no_trigger.committed_mode == LayeredMode.L0_LOW_GAIN


def test_physics_worthiness_commits_rigid_and_flex() -> None:
    active_cues = _make_active_cues()

    rigid_dec = ObjectRoutingDecision(
        object_id="brick",
        lineage=LineageKind.RIGID_FREE,
        mode=LayeredMode.L3_RIGID,
    )
    rigid_verdict = evaluate_physics_worthiness(
        "brick",
        rigid_dec,
        active_cues,
        kinematic_loss=0.30,
        physics_loss=0.08,
        threshold_delta=0.02,
    )
    assert rigid_verdict.committed_mode == LayeredMode.L3_RIGID
    assert rigid_verdict.delta_phys == pytest.approx(0.22)

    flex_dec = ObjectRoutingDecision(
        object_id="foam_ball",
        lineage=LineageKind.FLEX_CAGE,
        mode=LayeredMode.L3_FLEX,
        stiffness_tier=StiffnessTier.SOFT,
    )
    flex_verdict = evaluate_physics_worthiness(
        "foam_ball",
        flex_dec,
        active_cues,
        kinematic_loss=0.35,
        physics_loss=0.10,
        threshold_delta=0.02,
    )
    assert flex_verdict.committed_mode == LayeredMode.L3_FLEX


# ---------------------------------------------------------------------------
# 2. compute_despiked_release_velocity
# ---------------------------------------------------------------------------


def test_despiked_velocity_ignores_tearing_frame_and_adds_lever_arm() -> None:
    # Constant velocity (1.0, -0.5, 0.0) m/s over t = 0.0..0.3s, then huge tearing jump at t=0.4s.
    positions: list[Vec3] = [
        (0.0, 0.0, 0.2),
        (0.1, -0.05, 0.2),
        (0.2, -0.10, 0.2),
        (0.3, -0.15, 0.2),
        (9.5, -8.0, 5.0),  # Mask-tearing transition frame
    ]
    timestamps = [0.0, 0.1, 0.2, 0.3, 0.4]

    # omega = (0, 0, 2.0) rad/s, r = (0.25, 0, 0) m -> omega x r = (0, 0.5, 0) m/s.
    vel = compute_despiked_release_velocity(
        positions,
        timestamps,
        carrier_omega=(0.0, 0.0, 2.0),
        lever_arm_r=(0.25, 0.0, 0.0),
    )
    assert vel[0] == pytest.approx(1.0, abs=1e-6)
    assert vel[1] == pytest.approx(0.0, abs=1e-6)  # -0.5 linear + 0.5 lever arm
    assert vel[2] == pytest.approx(0.0, abs=1e-6)


def test_despiked_velocity_rejects_interior_spike_and_validates_lengths() -> None:
    positions: list[Vec3] = [
        (0.0, 0.0, 0.0),
        (0.1, 0.0, 0.0),
        (0.2, 0.0, 0.0),
        (2.2, 0.0, 0.0),  # Interior outlier interval
        (2.3, 0.0, 0.0),
        (2.4, 0.0, 0.0),
        (9.9, 0.0, 0.0),  # Dropped tearing frame
    ]
    timestamps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    vel = compute_despiked_release_velocity(positions, timestamps)
    assert vel[0] == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(ValueError, match="equal length"):
        compute_despiked_release_velocity([(0.0, 0.0, 0.0)], [0.0, 0.1])


# ---------------------------------------------------------------------------
# 3. calibrate_depth_along_camera_ray & bridge_handover_window
# ---------------------------------------------------------------------------


def test_calibrate_depth_along_camera_ray_prunes_top_k_and_rejects_infeasible() -> None:
    cam: Vec3 = (0.0, -1.0, 0.5)
    anchor: Vec3 = (0.0, 0.0, 0.2)
    lambdas = [-0.5, 0.0, 0.8, 0.95, 1.0, 1.1, 1.3]

    def _score(pos: Vec3) -> tuple[float, float, bool]:
        # Infeasible if ray pushes past y > 0.2 (e.g. behind tabletop wall).
        if pos[1] > 0.2:
            return 0.99, 0.99, False
        dist_to_opt = abs(pos[1] - (-0.05))  # Optimal near lambda=0.95 (y=-0.05)
        iou = max(0.0, 1.0 - 2.0 * dist_to_opt)
        stability = max(0.0, 1.0 - 1.5 * dist_to_opt)
        return iou, stability, True

    proposals = calibrate_depth_along_camera_ray(
        cam, anchor, lambdas, _score, top_k=2, object_id="cup"
    )
    assert len(proposals) == 2
    assert all(p.feasible for p in proposals)
    assert all(p.ray_lambda > 0.0 for p in proposals)
    assert proposals[0].ray_lambda == pytest.approx(0.95)
    assert proposals[1].ray_lambda == pytest.approx(1.0)
    # Check ray equation p(lambda) = cam + lambda * (anchor - cam)
    expected_y = cam[1] + 0.95 * (anchor[1] - cam[1])
    assert proposals[0].position_m[1] == pytest.approx(expected_y)


def test_bridge_handover_window_with_and_without_predictor() -> None:
    window = HandoverWindow(
        window_id="win_release",
        object_ids=["apple_left"],
        carrier_id="knife",
        start_frame=10,
        end_frame=14,
    )
    cues = _make_active_cues()
    positions: list[Vec3] = [(0.0, 0.0, 0.1), (0.05, 0.0, 0.1), (0.10, 0.0, 0.1), (5.0, 0.0, 0.1)]
    timestamps = [0.0, 0.1, 0.2, 0.3]

    def _score(pos: Vec3) -> tuple[float, float, bool]:
        return (0.9, 0.85, True) if pos[2] >= 0.02 else (0.0, 0.0, False)

    # Without predictor: ray search + de-spiked velocity
    ray_props = bridge_handover_window(
        window,
        cues,
        camera_pos=(0.0, -1.0, 0.4),
        anchor_pos=(0.10, 0.0, 0.10),
        pre_release_positions=positions,
        timestamps=timestamps,
        score_fn=_score,
    )
    assert len(ray_props) == 2
    assert ray_props[0].source == "ray_search"
    assert ray_props[0].linear_vel_mps[0] == pytest.approx(0.5, abs=1e-6)

    # With predictor warm-start
    class _StubPredictor:
        def predict(
            self,
            window: HandoverWindow,
            cues: DynamicCueSummary,
            prior_pos: Vec3,
            prior_vel: Vec3,
            stiffness_tier: StiffnessTier,
        ) -> list[HandoverProposal]:
            assert cues.cutoff_frame == 20
            assert stiffness_tier == StiffnessTier.MEDIUM
            return [
                HandoverProposal(
                    object_id=window.object_ids[0],
                    position_m=(prior_pos[0], prior_pos[1], prior_pos[2] + 0.01),
                    linear_vel_mps=prior_vel,
                    source="flow_expert",
                )
            ]

    flow_props = bridge_handover_window(
        window,
        cues,
        camera_pos=(0.0, -1.0, 0.4),
        anchor_pos=(0.10, 0.0, 0.10),
        pre_release_positions=positions,
        timestamps=timestamps,
        score_fn=_score,
        predictor=_StubPredictor(),
        stiffness_tier=StiffnessTier.MEDIUM,
    )
    assert len(flow_props) == 1
    assert flow_props[0].source == "flow_expert"
    assert flow_props[0].input_view_iou == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# 4. step_clearance_gate
# ---------------------------------------------------------------------------


def test_clearance_gate_normal_clear_hysteresis_and_coincident_timeout() -> None:
    # Threshold = 0.006 + 0.004 = 0.010 m; crosses at step 2 (0.012) and confirms at step 3 (0.016).
    distances = [0.002, 0.007, 0.012, 0.016, 0.020]
    cleared, steps = step_clearance_gate(
        lambda idx: distances[idx],
        clearance_margin_m=0.006,
        max_steps=10,
        view_ray_uncertainty_m=0.004,
    )
    assert cleared is True
    assert steps == 4

    # Transient single-step spike must NOT clear prematurely; falls back to timeout.
    noisy = [0.002, 0.015, 0.003, 0.003, 0.003]
    cleared_noisy, steps_noisy = step_clearance_gate(
        lambda idx: noisy[idx],
        clearance_margin_m=0.006,
        max_steps=len(noisy),
        view_ray_uncertainty_m=0.004,
    )
    assert cleared_noisy is False
    assert steps_noisy == len(noisy)

    # Coincident cut faces descending together never exceed threshold -> explicit bounded timeout.
    cleared_coinc, steps_coinc = step_clearance_gate(
        lambda _idx: 0.0,
        clearance_margin_m=0.006,
        max_steps=12,
        view_ray_uncertainty_m=0.004,
    )
    assert cleared_coinc is False
    assert steps_coinc == 12


# ---------------------------------------------------------------------------
# 5. compile_router_output_to_plan
# ---------------------------------------------------------------------------


def test_compile_router_output_to_plan_all_structures() -> None:
    cues = _make_active_cues()
    base_objects = [
        _make_base_object("apple", pos=(0.0, 0.0, 0.06)),
        _make_base_object("cup", pos=(0.18, 0.0, 0.07), size_m=(0.055, 0.055, 0.065)),
        _make_base_object("cube", pos=(0.18, 0.0, 0.025), size_m=(0.02, 0.02, 0.02)),
        _make_base_object("lid", pos=(-0.18, 0.0, 0.08)),
        _make_base_object("ball", pos=(0.0, 0.18, 0.05), size_m=(0.045, 0.045, 0.045)),
    ]
    router_out = PhysicsRouterOutput(
        case_token="clip_multi",
        dominant_regime=PhysicalRegime.TOPOLOGICAL_SPLIT,
        ikg=_make_ikg(
            "clip_multi",
            PhysicalRegime.TOPOLOGICAL_SPLIT,
            ["apple_left", "apple_right", "cup", "cube", "lid", "ball"],
        ),
        object_decisions=[
            ObjectRoutingDecision(
                object_id="apple_left",
                lineage=LineageKind.PRE_BISECTED,
                mode=LayeredMode.L3_RIGID,
                split_parent_id="apple",
                carrier_id="knife",
            ),
            ObjectRoutingDecision(
                object_id="apple_right",
                lineage=LineageKind.PRE_BISECTED,
                mode=LayeredMode.L3_RIGID,
                split_parent_id="apple",
            ),
            ObjectRoutingDecision(
                object_id="cube",
                lineage=LineageKind.CONTAINMENT,
                mode=LayeredMode.L3_RIGID,
                container_id="cup",
            ),
            ObjectRoutingDecision(
                object_id="lid",
                lineage=LineageKind.ARTICULATED,
                mode=LayeredMode.L1_ARTICULATED,
            ),
            ObjectRoutingDecision(
                object_id="ball",
                lineage=LineageKind.FLEX_CAGE,
                mode=LayeredMode.L3_FLEX,
                stiffness_tier=StiffnessTier.SOFT,
            ),
        ],
    )

    plan = compile_router_output_to_plan(router_out, base_objects, cues, num_frames=24, fps=24.0)
    assert plan.abstained_ood is False
    assert {c.object_id for c in plan.carriers} == {"knife"}
    assert all(c.is_dynamic is False for c in plan.carriers)

    payload_ids = {o.object_id for o in plan.objects}
    assert {"apple_left", "apple_right", "cup", "cube", "lid", "ball"}.issubset(payload_ids)
    assert "apple" not in payload_ids  # Replaced by pre-bisected children

    kinds = [c.kind for c in plan.constraints]
    assert ConstraintKind.WELD in kinds
    assert ConstraintKind.HINGE in kinds
    assert any(c.is_carrier_weld and c.body_a == "knife" for c in plan.constraints)
    assert any(
        not c.is_carrier_weld and {c.body_a, c.body_b} == {"apple_left", "apple_right"}
        for c in plan.constraints
    )
    assert len(plan.cavities) == 1
    assert plan.cavities[0].container_id == "cup"
    assert plan.cavities[0].occupant_id == "cube"
    assert len(plan.flex_cages) == 1
    assert plan.flex_cages[0].object_id == "ball"
    assert plan.flex_cages[0].stiffness_tier == StiffnessTier.SOFT
    assert len(plan.handover_windows) >= 1


def test_compile_router_output_to_plan_all_ood_sets_abstained() -> None:
    router_out = PhysicsRouterOutput(
        case_token="clip_ood",
        dominant_regime=PhysicalRegime.MULTIPHYSICS_OOD,
        ikg=_make_ikg("clip_ood", PhysicalRegime.MULTIPHYSICS_OOD, ["flame"]),
        object_decisions=[
            ObjectRoutingDecision(
                object_id="flame",
                lineage=LineageKind.OOD_ABSTAIN,
                mode=LayeredMode.L0_OOD,
            )
        ],
    )
    plan = compile_router_output_to_plan(
        router_out, [_make_base_object("flame")], _make_active_cues(), num_frames=16
    )
    assert plan.abstained_ood is True
    assert [v.committed_mode for v in plan.verdicts] == [LayeredMode.L0_OOD]


# ---------------------------------------------------------------------------
# 6. run_layered_hybrid_rollout (OOD, prefix truncation, elastic fallback, legacy exports)
# ---------------------------------------------------------------------------


def test_rollout_ood_abstains_without_invoking_mujoco(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _make_dummy_case(tmp_path, regime=PhysicalRegime.MULTIPHYSICS_OOD)

    def _forbid_compile(*_args: Any, **_kwargs: Any) -> str:
        msg = "MuJoCo compiler must not be invoked when abstained_ood=True"
        raise AssertionError(msg)

    monkeypatch.setattr("real2sim_layered.agent.rollout._resolve_mjcf_compiler", _forbid_compile)

    class _OodRouter:
        def route(
            self,
            case: MvoikCase,
            cues: DynamicCueSummary,
            *,
            max_frames: int = 8,
        ) -> PhysicsRouterOutput:
            _ = (case, cues, max_frames)
            return PhysicsRouterOutput(
                case_token="clip_syringe",
                dominant_regime=PhysicalRegime.MULTIPHYSICS_OOD,
                ikg=_make_ikg("clip_syringe", PhysicalRegime.MULTIPHYSICS_OOD, ["cola"]),
                object_decisions=[
                    ObjectRoutingDecision(
                        object_id="cola",
                        lineage=LineageKind.OOD_ABSTAIN,
                        mode=LayeredMode.L0_OOD,
                    )
                ],
            )

    result = run_layered_hybrid_rollout(
        case,
        _OodRouter(),
        cues=_make_active_cues(),
        base_objects=[_make_base_object("cola")],
    )
    assert isinstance(result, LayeredRolloutResult)
    assert result.abstained_ood is True
    assert result.diagnostics is None
    assert result.mjcf_xml == ""
    assert result.committed_modes == {"cola": LayeredMode.L0_OOD}


def test_rollout_rigid_and_prefix_truncation_live(tmp_path: Path) -> None:
    case = _make_dummy_case(tmp_path, num_frames=20, regime=PhysicalRegime.RIGID)
    observed_in_router: dict[str, Any] = {}

    class _RigidRouter:
        def route(
            self,
            case: MvoikCase,
            cues: DynamicCueSummary,
            *,
            max_frames: int = 8,
        ) -> PhysicsRouterOutput:
            _ = max_frames
            observed_in_router["num_frames"] = case.num_frames
            observed_in_router["eval_views"] = dict(case.eval_views)
            observed_in_router["cutoff"] = cues.cutoff_frame
            return PhysicsRouterOutput(
                case_token="clip_brick",
                dominant_regime=PhysicalRegime.RIGID,
                ikg=_make_ikg("clip_brick", PhysicalRegime.RIGID, ["brick"]),
                object_decisions=[
                    ObjectRoutingDecision(
                        object_id="brick",
                        lineage=LineageKind.RIGID_FREE,
                        mode=LayeredMode.L3_RIGID,
                    )
                ],
            )

    result = run_layered_hybrid_rollout(
        case,
        _RigidRouter(),
        cues=_make_active_cues(),
        base_objects=[_make_base_object("brick", pos=(0.0, 0.0, 0.12))],
        num_steps=20,
        prefix_only=True,
    )
    assert observed_in_router["num_frames"] == 16
    assert observed_in_router["eval_views"] == {}
    assert observed_in_router["cutoff"] == 16
    assert result.abstained_ood is False
    assert result.diagnostics is not None
    assert result.diagnostics.stable is True
    assert result.elastic_fallback_used is False
    assert result.committed_modes["brick"] == LayeredMode.L3_RIGID
    assert "<mujoco" in result.mjcf_xml


def test_rollout_elastic_fallback_records_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _make_dummy_case(tmp_path, num_frames=16, regime=PhysicalRegime.DEFORMABLE)
    compile_flags: list[bool] = []

    def _fake_compile(
        _plan: Any,
        *,
        use_compliant_rigid_fallback: bool = False,
    ) -> str:
        compile_flags.append(use_compliant_rigid_fallback)
        return f"<mujoco fallback='{use_compliant_rigid_fallback}'/>"

    def _fake_step(
        mjcf_xml: str,
        _plan: Any,
        num_steps: int,
        elastic_fallback_used: bool,
    ) -> tuple[UnifiedPhysicsDiagnostics, set[str]]:
        if not elastic_fallback_used:
            return (
                UnifiedPhysicsDiagnostics(
                    num_steps=num_steps,
                    stable=False,
                    warning_flags={"mjWARN_BADQACC": 3},
                    elastic_fallback_used=False,
                ),
                set(),
            )
        assert "fallback='True'" in mjcf_xml
        return (
            UnifiedPhysicsDiagnostics(
                num_steps=num_steps,
                stable=True,
                warning_flags={},
                elastic_fallback_used=True,
            ),
            set(),
        )

    monkeypatch.setattr(
        "real2sim_layered.agent.rollout._resolve_mjcf_compiler", lambda: _fake_compile
    )
    monkeypatch.setattr("real2sim_layered.agent.rollout._step_unified_model", _fake_step)

    class _FlexRouter:
        def route(
            self,
            case: MvoikCase,
            cues: DynamicCueSummary,
            *,
            max_frames: int = 8,
        ) -> PhysicsRouterOutput:
            _ = (case, cues, max_frames)
            return PhysicsRouterOutput(
                case_token="clip_ball",
                dominant_regime=PhysicalRegime.DEFORMABLE,
                ikg=_make_ikg("clip_ball", PhysicalRegime.DEFORMABLE, ["ball"]),
                object_decisions=[
                    ObjectRoutingDecision(
                        object_id="ball",
                        lineage=LineageKind.FLEX_CAGE,
                        mode=LayeredMode.L3_FLEX,
                        stiffness_tier=StiffnessTier.SOFT,
                    )
                ],
            )

    result = run_layered_hybrid_rollout(
        case,
        _FlexRouter(),
        cues=_make_active_cues(),
        base_objects=[_make_base_object("ball", pos=(0.0, 0.0, 0.08))],
        num_steps=20,
    )
    assert compile_flags == [False, True]
    assert result.elastic_fallback_used is True
    assert result.diagnostics is not None
    assert result.diagnostics.elastic_fallback_used is True
    assert result.diagnostics.stable is True


def test_legacy_agent_exports_preserved() -> None:
    for symbol in (
        "Layer1Artifacts",
        "build_canonical_cameras",
        "materialize_layer1_scene",
        "synthesize_coarse_scene",
        "detect_escalation_windows",
        "run_global_rigid_physics",
        "run_layer2_escalation",
        "detect_and_apply_fallback",
    ):
        assert hasattr(agent_pkg, symbol), f"Missing legacy export: {symbol}"
