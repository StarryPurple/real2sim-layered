"""Envelope-bounded collision geometry for open hollow-shell containers (H_cav)."""

from __future__ import annotations

import math

import numpy as np
import trimesh

from real2sim_layered.schemas import HollowShellSpec, Vec3
from real2sim_layered.sim.decompose import _slice_capped, decompose_mesh_convex


def build_hollow_container_boxes(spec: HollowShellSpec) -> list[tuple[str, Vec3, Vec3]]:
    """Return five wall names, local centers, and half-extents with a shared open face."""
    x, y, z = spec.outer_half_extents_m
    thickness = spec.wall_thickness_m
    if not all(math.isfinite(extent) and extent > thickness for extent in (x, y, 2 * z)):
        raise ValueError(f"Container {spec.container_part_id!r} has no positive cavity clearance")
    half_wall = thickness / 2
    cap_sign = 1 if spec.open_face == "-z" else -1
    side_z = -cap_sign * half_wall
    side_hz = z - half_wall
    return [
        ("wall_x_neg", (-x + half_wall, 0.0, side_z), (half_wall, y, side_hz)),
        ("wall_x_pos", (x - half_wall, 0.0, side_z), (half_wall, y, side_hz)),
        ("wall_y_neg", (0.0, -y + half_wall, side_z), (x - thickness, half_wall, side_hz)),
        ("wall_y_pos", (0.0, y - half_wall, side_z), (x - thickness, half_wall, side_hz)),
        ("wall_cap", (0.0, 0.0, cap_sign * side_hz), (x, y, half_wall)),
    ]


def carve_container_mesh_walls(
    mesh: trimesh.Trimesh, shell_spec: HollowShellSpec
) -> list[trimesh.Trimesh]:
    """Clip a local-space mesh to the wall volumes and decompose the retained material."""
    walls = []
    for _, center, size in build_hollow_container_boxes(shell_spec):
        lower = np.asarray(center) - size
        upper = np.asarray(center) + size
        wall = mesh
        for axis, direction in enumerate(np.eye(3)):
            wall = _slice_capped(wall, direction * lower[axis], direction)
            wall = _slice_capped(wall, direction * upper[axis], -direction)
        walls.extend(decompose_mesh_convex(wall))
    return walls
