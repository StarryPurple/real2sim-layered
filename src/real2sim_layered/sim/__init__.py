"""Physics backend registry, geometry decomposition, hollow shells, and diagnostics."""

from __future__ import annotations

from real2sim_layered.sim.backends import MuJoCoBackend, MuJoCoSession
from real2sim_layered.sim.cavity import build_hollow_container_boxes, carve_container_mesh_walls
from real2sim_layered.sim.decompose import bisect_mesh_by_plane, decompose_mesh_convex
from real2sim_layered.sim.diagnostics import PerturbationSpec, evaluate_mujoco_rollout
from real2sim_layered.sim.registry import (
    BackendRegistry,
    BackendSelectionError,
    CapabilityMismatchError,
)


def build_backend_registry() -> BackendRegistry:
    """Create a zero-default BackendRegistry populated with installed solver plugins."""
    registry = BackendRegistry()
    registry.register(MuJoCoBackend())
    return registry


__all__ = [
    "BackendRegistry",
    "BackendSelectionError",
    "CapabilityMismatchError",
    "MuJoCoBackend",
    "MuJoCoSession",
    "PerturbationSpec",
    "bisect_mesh_by_plane",
    "build_backend_registry",
    "build_hollow_container_boxes",
    "carve_container_mesh_walls",
    "decompose_mesh_convex",
    "evaluate_mujoco_rollout",
]
