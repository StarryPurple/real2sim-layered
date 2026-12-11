"""Solver-independent geometric, dynamical, and held-out verification package."""

from __future__ import annotations

from real2sim_layered.verify.heldout import compute_blocked_delta_phys
from real2sim_layered.verify.psi import compute_psi_diagnostics
from real2sim_layered.verify.sdf import (
    ConvexHalfSpace,
    PoseLike,
    entity_characteristic_length,
    entity_pair_penetration_m,
    entity_signed_distance,
    part_signed_distance,
    sample_entity_surface_points,
    sdf_box,
    sdf_capsule,
    sdf_cylinder,
    sdf_sphere,
)

__all__ = [
    "ConvexHalfSpace",
    "PoseLike",
    "compute_blocked_delta_phys",
    "compute_psi_diagnostics",
    "entity_characteristic_length",
    "entity_pair_penetration_m",
    "entity_signed_distance",
    "part_signed_distance",
    "sample_entity_surface_points",
    "sdf_box",
    "sdf_capsule",
    "sdf_cylinder",
    "sdf_sphere",
]
