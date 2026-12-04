"""Layered Real2Sim agent modules (legacy Layer 1-3 plus unified topology, handover, rollout)."""

from __future__ import annotations

from real2sim_layered.agent.handover import (
    RayScoreFn,
    SignedDistFn,
    bridge_handover_window,
    calibrate_depth_along_camera_ray,
    compute_despiked_release_velocity,
    step_clearance_gate,
)
from real2sim_layered.agent.layer1 import (
    Layer1Artifacts,
    build_canonical_cameras,
    materialize_layer1_scene,
    synthesize_coarse_scene,
)
from real2sim_layered.agent.layer2 import (
    detect_escalation_windows,
    run_global_rigid_physics,
    run_layer2_escalation,
)
from real2sim_layered.agent.layer3 import detect_and_apply_fallback
from real2sim_layered.agent.rollout import (
    LayeredRolloutResult,
    render_layered_rollout,
    run_layered_hybrid_rollout,
)
from real2sim_layered.agent.topology import (
    compile_router_output_to_plan,
    evaluate_physics_worthiness,
)

__all__ = [
    "Layer1Artifacts",
    "LayeredRolloutResult",
    "RayScoreFn",
    "SignedDistFn",
    "bridge_handover_window",
    "build_canonical_cameras",
    "calibrate_depth_along_camera_ray",
    "compile_router_output_to_plan",
    "compute_despiked_release_velocity",
    "detect_and_apply_fallback",
    "detect_escalation_windows",
    "evaluate_physics_worthiness",
    "materialize_layer1_scene",
    "render_layered_rollout",
    "run_global_rigid_physics",
    "run_layer2_escalation",
    "run_layered_hybrid_rollout",
    "step_clearance_gate",
    "synthesize_coarse_scene",
]
