"""Causal hybrid rollout orchestration with OOD abstention, handover bridging, and elastic fallback."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import numpy as np
from pydantic import BaseModel, Field

from real2sim_layered import sim as sim_pkg
from real2sim_layered.agent.handover import bridge_handover_window, step_clearance_gate
from real2sim_layered.agent.layer1 import build_canonical_cameras
from real2sim_layered.agent.topology import compile_router_output_to_plan
from real2sim_layered.schemas import (
    CompiledTopologyPlan,
    DynamicCueSummary,
    HandoverPredictor,
    HandoverProposal,
    HandoverWindow,
    LayeredMode,
    LineageKind,
    MvoikCase,
    PhysicsRouter,
    SceneObjectSpec,
    StiffnessTier,
    UnifiedPhysicsDiagnostics,
    Vec3,
)
from real2sim_layered.sim import _mujoco as mj_compat
from real2sim_layered.sim.mujoco_builder import render_compiled_scene_mujoco

_DEFAULT_CAMERA_POS: Vec3 = (0.0, -1.2, 0.55)
_FALLBACK_CONTACT_MARGIN_M = 0.002


class LayeredRolloutResult(BaseModel):
    """Structured output of a single causal layered hybrid rollout."""

    plan: CompiledTopologyPlan
    committed_modes: dict[str, LayeredMode] = Field(default_factory=dict)
    handover_proposals: dict[str, list[HandoverProposal]] = Field(default_factory=dict)
    diagnostics: UnifiedPhysicsDiagnostics | None = None
    elastic_fallback_used: bool = False
    abstained_ood: bool = False
    router_tokens_used: int = 0
    mjcf_xml: str = ""
    split_child_ids: list[str] = Field(default_factory=list)


def render_layered_rollout(
    result: LayeredRolloutResult, frame_indices: list[int], views: list[str]
) -> dict[str, list[np.ndarray]]:
    """Render a compiled rollout from the requested canonical viewpoints."""
    cameras = [camera for camera in build_canonical_cameras() if camera.name in views]
    return render_compiled_scene_mujoco(result.mjcf_xml, result.plan, cameras, frame_indices)


def _truncate_cues_for_prefix(cues: DynamicCueSummary, cutoff_frame: int) -> DynamicCueSummary:
    """Restrict all cue sequences and detected event frames strictly to [0, cutoff_frame)."""
    keep_indices = [idx for idx, f_idx in enumerate(cues.frame_indices) if f_idx < cutoff_frame]

    def _filter_series(values: list[float]) -> list[float]:
        if not values:
            return []
        if cues.frame_indices and len(values) == len(cues.frame_indices):
            return [values[idx] for idx in keep_indices]
        return values[:cutoff_frame]

    split_frame = (
        cues.detected_split_frame
        if cues.detected_split_frame is not None and cues.detected_split_frame < cutoff_frame
        else None
    )
    comp_peak = (
        cues.detected_compression_peak
        if cues.detected_compression_peak is not None
        and cues.detected_compression_peak < cutoff_frame
        else None
    )
    return DynamicCueSummary(
        cutoff_frame=max(1, min(cutoff_frame, cues.cutoff_frame)),
        frame_indices=[cues.frame_indices[idx] for idx in keep_indices],
        mean_flow_mag=_filter_series(cues.mean_flow_mag),
        mask_area_delta=_filter_series(cues.mask_area_delta),
        contact_proximity_px=_filter_series(cues.contact_proximity_px),
        detected_split_frame=split_frame,
        detected_compression_peak=comp_peak,
    )


def _truncate_case_for_prefix(case: MvoikCase, cutoff_frame: int) -> MvoikCase:
    """Mask tail input frames and eval views from the router during strict prefix-only runs."""
    bounded = max(1, min(cutoff_frame, case.num_frames))
    return case.model_copy(
        update={
            "input_frames": case.input_frames[:bounded],
            "eval_views": {},
            "num_frames": bounded,
        }
    )


def _extract_pre_release_track(
    obj: SceneObjectSpec | None,
    window: HandoverWindow,
    fps: float,
    cutoff_frame: int | None,
) -> tuple[Vec3, list[Vec3], list[float]]:
    if obj is None or not obj.keyframes:
        return (0.0, 0.0, 0.08), [(0.0, 0.0, 0.08)], [0.0]

    upper = window.start_frame
    if cutoff_frame is not None:
        upper = min(upper, max(0, cutoff_frame - 1))

    pre_kfs = [kf for kf in obj.keyframes if kf.frame_idx <= upper] or [obj.keyframes[0]]
    positions = [kf.position for kf in pre_kfs]
    timestamps = [float(kf.frame_idx) / max(1.0, fps) for kf in pre_kfs]
    return positions[-1], positions, timestamps


def _make_input_view_score_fn(
    anchor_pos: Vec3,
    floor_z: float,
    half_height_m: float,
) -> Callable[[Vec3], tuple[float, float, bool]]:
    """Input-view-only deterministic feasibility + ray-proximity scorer (never reads eval_views)."""
    anchor = np.asarray(anchor_pos, dtype=np.float64)
    min_z = floor_z + half_height_m - _FALLBACK_CONTACT_MARGIN_M

    def _score(candidate_pos: Vec3) -> tuple[float, float, bool]:
        pos = np.asarray(candidate_pos, dtype=np.float64)
        if not np.all(np.isfinite(pos)) or float(pos[2]) < min_z:
            return 0.0, 0.0, False
        dist = float(np.linalg.norm(pos - anchor))
        iou_proxy = math.exp(-3.0 * dist)
        clearance = max(0.0, float(pos[2]) - (floor_z + half_height_m))
        contact_stab = math.exp(-4.0 * clearance)
        return iou_proxy, contact_stab, True

    return _score


def _resolve_mjcf_compiler() -> Callable[..., str]:
    compiler = getattr(sim_pkg, "compile_unified_topology_mjcf", None)
    if callable(compiler):
        return cast(Callable[..., str], compiler)
    from real2sim_layered.sim.topology_compiler import compile_unified_topology_mjcf

    return compile_unified_topology_mjcf


def _check_handover_clearance_gates(
    model: Any,
    data: Any,
    plan: CompiledTopologyPlan,
    steps: int,
) -> tuple[set[str], list[str]]:
    """Run timeout-bounded clearance gates on multi-body release windows without mutating state."""
    failed_objects: set[str] = set()
    notes: list[str] = []

    for win in plan.handover_windows:
        if len(win.object_ids) < 2:
            continue
        body_a = mj_compat.body_name_id(model, win.object_ids[0])
        body_b = mj_compat.body_name_id(model, win.object_ids[1])
        if body_a is None or body_b is None:
            continue
        snap = mj_compat.snapshot_mj_state(model, data)
        try:
            with mj_compat.ScopedContactFilter.mute(data, [(body_a, body_b)]):

                def _signed_dist(
                    _step: int,
                    _m: Any = model,
                    _d: Any = data,
                    _ba: int = body_a,
                    _bb: int = body_b,
                ) -> float:
                    mj_compat.mj_step(_m, _d)
                    return mj_compat.body_pair_min_distance(_m, _d, _ba, _bb)

                cleared, taken = step_clearance_gate(
                    _signed_dist,
                    clearance_margin_m=win.clearance_margin_m,
                    max_steps=min(win.max_clearance_steps, steps),
                )
        finally:
            mj_compat.restore_mj_state(model, data, snap)

        if not cleared:
            failed_objects.update(win.object_ids)
            notes.append(
                f"Handover window '{win.window_id}' clearance gate timed out after {taken} steps."
            )
    return failed_objects, notes


def _step_unified_model(
    mjcf_xml: str,
    plan: CompiledTopologyPlan,
    num_steps: int | None,
    elastic_fallback_used: bool,
) -> tuple[UnifiedPhysicsDiagnostics, set[str]]:
    """Run MuJoCo rollout on compiled MJCF, checking warning flags and handover clearance."""
    model = mj_compat.load_mjcf_model(mjcf_xml)
    data = mj_compat.new_mj_data(model)

    dt = float(model.opt.timestep)
    steps_per_frame = (
        1.0 / (plan.fps * dt) if num_steps is None else max(1, num_steps) / plan.num_frames
    )
    steps = math.ceil(plan.num_frames * steps_per_frame) if num_steps is None else max(1, num_steps)

    diagnostics = sim_pkg.evaluate_unified_rollout(
        model,
        data,
        num_steps=steps,
        release_schedule=mj_compat.build_weld_schedule(plan, steps_per_frame, steps),
        perturbation_spec=sim_pkg.PerturbationSpec(time_s=min(0.1, (steps - 1) * dt)),
        elastic_fallback_used=elastic_fallback_used,
    )
    failed_clearance_objects, gate_notes = _check_handover_clearance_gates(model, data, plan, steps)
    diagnostics.notes.extend(gate_notes)
    return diagnostics, failed_clearance_objects


def _compile_and_simulate(
    plan: CompiledTopologyPlan,
    num_steps: int | None,
) -> tuple[str, UnifiedPhysicsDiagnostics, bool, set[str]]:
    compile_fn = _resolve_mjcf_compiler()
    primary_xml = compile_fn(plan, use_compliant_rigid_fallback=False)

    try:
        diagnostics, failed_clearance = _step_unified_model(
            primary_xml, plan, num_steps=num_steps, elastic_fallback_used=False
        )
    except (RuntimeError, ValueError) as exc:
        if not plan.flex_cages:
            raise
        fallback_xml = compile_fn(plan, use_compliant_rigid_fallback=True)
        fallback_diag, fallback_failed = _step_unified_model(
            fallback_xml, plan, num_steps=num_steps, elastic_fallback_used=True
        )
        fallback_diag = fallback_diag.model_copy(
            update={
                "elastic_fallback_used": True,
                "notes": [
                    f"Elastic <flexcomp> raised {type(exc).__name__}; migrated to compliant-rigid fallback.",
                    *fallback_diag.notes,
                ],
            }
        )
        return fallback_xml, fallback_diag, True, fallback_failed

    needs_elastic_fallback = bool(plan.flex_cages) and (
        bool(diagnostics.warning_flags) or not diagnostics.stable
    )
    if needs_elastic_fallback:
        fallback_xml = compile_fn(plan, use_compliant_rigid_fallback=True)
        fallback_diag, fallback_failed = _step_unified_model(
            fallback_xml, plan, num_steps=num_steps, elastic_fallback_used=True
        )
        fallback_diag = fallback_diag.model_copy(
            update={
                "elastic_fallback_used": True,
                "notes": [
                    "Elastic <flexcomp> triggered MuJoCo warnings/instability; "
                    "recompiled to compliant-rigid fallback model.",
                    *fallback_diag.notes,
                ],
            }
        )
        return fallback_xml, fallback_diag, True, fallback_failed

    return primary_xml, diagnostics, False, failed_clearance


def run_layered_hybrid_rollout(
    case: MvoikCase,
    router: PhysicsRouter,
    *,
    cues: DynamicCueSummary,
    base_objects: list[SceneObjectSpec],
    predictor: HandoverPredictor | None = None,
    num_steps: int | None = 80,
    prefix_only: bool = False,
) -> LayeredRolloutResult:
    """Execute routing, topology compilation, handover bridging, and unified MuJoCo rollout."""
    cutoff: int | None = None
    effective_cues = cues
    routed_case = case
    if prefix_only:
        cutoff = max(1, min(cues.cutoff_frame, int(0.8 * case.num_frames)))
        effective_cues = _truncate_cues_for_prefix(cues, cutoff)
        routed_case = _truncate_case_for_prefix(case, cutoff)

    router_out = router.route(routed_case, effective_cues)
    plan = compile_router_output_to_plan(
        router_out,
        base_objects,
        effective_cues,
        num_frames=case.num_frames,
    )
    committed_modes = {verdict.object_id: verdict.committed_mode for verdict in plan.verdicts}

    if plan.abstained_ood:
        return LayeredRolloutResult(
            plan=plan,
            committed_modes=committed_modes,
            handover_proposals={},
            diagnostics=None,
            elastic_fallback_used=False,
            abstained_ood=True,
            router_tokens_used=router_out.tokens_used,
            mjcf_xml="",
        )

    object_by_id = {obj.object_id: obj for obj in plan.objects}
    stiffness_by_id = {dec.object_id: dec.stiffness_tier for dec in router_out.object_decisions}
    handover_proposals: dict[str, list[HandoverProposal]] = {}

    for window in plan.handover_windows:
        primary_id = window.object_ids[0]
        obj_spec = object_by_id.get(primary_id)
        anchor_pos, pre_positions, timestamps = _extract_pre_release_track(
            obj_spec, window, plan.fps, cutoff
        )
        half_z = obj_spec.size_m[2] if obj_spec is not None else 0.05
        score_fn = _make_input_view_score_fn(anchor_pos, plan.floor_z, half_z)
        proposals = bridge_handover_window(
            window,
            effective_cues,
            camera_pos=_DEFAULT_CAMERA_POS,
            anchor_pos=anchor_pos,
            pre_release_positions=pre_positions,
            timestamps=timestamps,
            score_fn=score_fn,
            predictor=predictor,
            stiffness_tier=stiffness_by_id.get(primary_id, StiffnessTier.STIFF),
        )
        handover_proposals[window.window_id] = proposals
        if not proposals:
            for oid in window.object_ids:
                committed_modes[oid] = LayeredMode.L0_INFEASIBLE

    mjcf_xml, diagnostics, elastic_fallback_used, failed_clearance = _compile_and_simulate(
        plan, num_steps=num_steps
    )
    for oid in failed_clearance:
        committed_modes[oid] = LayeredMode.L0_INFEASIBLE

    return LayeredRolloutResult(
        plan=plan,
        committed_modes=committed_modes,
        handover_proposals=handover_proposals,
        diagnostics=diagnostics,
        elastic_fallback_used=elastic_fallback_used,
        abstained_ood=False,
        router_tokens_used=router_out.tokens_used,
        mjcf_xml=mjcf_xml,
        split_child_ids=[
            decision.object_id
            for decision in router_out.object_decisions
            if decision.lineage == LineageKind.PRE_BISECTED
            and decision.split_parent_id is not None
            and decision.object_id in object_by_id
        ],
    )
