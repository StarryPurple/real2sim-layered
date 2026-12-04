"""Physics simulation backends, builders, and deterministic verifiers (MuJoCo & Blender)."""

from __future__ import annotations

from real2sim_layered.sim._mujoco import (
    ScopedContactFilter,
    body_name_id,
    body_pair_min_distance,
    eq_name_id,
    read_warning_counts,
    restore_mj_state,
    set_equality_active,
    snapshot_mj_state,
)
from real2sim_layered.sim.blender_builder import (
    BLENDER_WORKER_PATH,
    build_blender_command,
    run_blender_scene,
)
from real2sim_layered.sim.cavity import build_hollow_container_boxes, carve_container_mesh_walls
from real2sim_layered.sim.decompose import bisect_mesh_by_plane, decompose_mesh_convex
from real2sim_layered.sim.diagnostics import (
    PerturbationSpec,
    evaluate_mujoco_scene,
    evaluate_unified_rollout,
)
from real2sim_layered.sim.mujoco_builder import (
    build_mjcf_xml,
    interpolate_object_pose,
    render_coarse_scene_mujoco,
    simulate_mujoco_keyframes,
)
from real2sim_layered.sim.topology_compiler import (
    build_archetype_plan,
    compile_unified_topology_mjcf,
    skin_render_vertices_barycentric,
)

__all__ = [
    "BLENDER_WORKER_PATH",
    "PerturbationSpec",
    "ScopedContactFilter",
    "bisect_mesh_by_plane",
    "body_name_id",
    "body_pair_min_distance",
    "build_archetype_plan",
    "build_blender_command",
    "build_hollow_container_boxes",
    "build_mjcf_xml",
    "carve_container_mesh_walls",
    "compile_unified_topology_mjcf",
    "decompose_mesh_convex",
    "eq_name_id",
    "evaluate_mujoco_scene",
    "evaluate_unified_rollout",
    "interpolate_object_pose",
    "read_warning_counts",
    "render_coarse_scene_mujoco",
    "restore_mj_state",
    "run_blender_scene",
    "set_equality_active",
    "simulate_mujoco_keyframes",
    "skin_render_vertices_barycentric",
    "snapshot_mj_state",
]
