"""Behavioral Stage 1-5 decision engine, preflight gate, handover bridge, and refiner."""

from __future__ import annotations

from real2sim_layered.agent.handover import (
    bridge_handover_window,
    compute_despiked_release_velocity,
    observability_visual_weight,
    run_clearance_and_inject,
)
from real2sim_layered.agent.orchestrator import (
    SceneExecutionResult,
    build_committed_execution_ir,
    execute_factorized_scene,
    recheck_committed_execution,
)
from real2sim_layered.agent.preflight import (
    load_pipeline_profile,
    run_preflight_checks,
    verify_checkpoint_manifest,
)
from real2sim_layered.agent.ray_contact import (
    RayContactResolution,
    resolve_ray_consistent_contacts,
)
from real2sim_layered.agent.refiner import is_physically_consistent, run_diagnostic_refinement
from real2sim_layered.agent.worthiness import evaluate_entity_worthiness

__all__ = [
    "RayContactResolution",
    "SceneExecutionResult",
    "bridge_handover_window",
    "build_committed_execution_ir",
    "compute_despiked_release_velocity",
    "evaluate_entity_worthiness",
    "execute_factorized_scene",
    "is_physically_consistent",
    "load_pipeline_profile",
    "observability_visual_weight",
    "recheck_committed_execution",
    "resolve_ray_consistent_contacts",
    "run_clearance_and_inject",
    "run_diagnostic_refinement",
    "run_preflight_checks",
    "verify_checkpoint_manifest",
]
