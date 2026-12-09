"""Envelope-bounded collision geometry for open hollow-shell containers (H_cav)."""

from __future__ import annotations

import math

import numpy as np
import trimesh
from scipy.spatial import QhullError

from real2sim_layered.schemas import HollowShellSpec, Vec3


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
    """Thicken exterior surface patches inward, leaving the declared opening uncapped.

    Each triangular prism is convex and retains the mesh's tapered exterior;
    inline MJCF mesh assets can cache these hulls without filesystem side effects.
    Degenerate patches are discarded, including zero-area faces of open scans.
    """
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        return []
    opening = 1.0 if shell_spec.open_face == "+z" else -1.0
    thickness = shell_spec.wall_thickness_m
    lower, upper = np.asarray(mesh.bounds)
    center = (lower + upper) / 2
    base = lower[2] if opening > 0 else upper[2]
    envelope = np.asarray(shell_spec.outer_half_extents_m)
    lower, upper = np.maximum(lower, -envelope), np.minimum(upper, envelope)
    if np.any(upper <= lower):
        return []
    walls: list[trimesh.Trimesh] = []
    side_count = 0
    for triangle, normal in zip(mesh.triangles, mesh.face_normals, strict=True):
        if np.any(triangle.min(axis=0) > upper + 1e-9) or np.any(
            triangle.max(axis=0) < lower - 1e-9
        ):
            continue
        centroid = triangle.mean(axis=0)
        radial = centroid - center
        radial[2] = 0
        if abs(normal[2]) > 0.9:
            if abs(centroid[2] - base) > thickness:
                continue
            inward = np.array([0.0, 0.0, opening])
        else:
            dot = float(normal @ radial)
            if mesh.is_watertight and dot <= 0:
                continue
            inward = -normal if dot >= 0 else normal
        depth = min(thickness, 0.45 * float(np.min(upper - lower)))
        points = np.clip(np.vstack((triangle, triangle + depth * inward)), lower, upper)
        if np.linalg.matrix_rank(points - points[0], tol=1e-10) < 3:
            continue
        try:
            wall = trimesh.convex.convex_hull(points)
        except QhullError:
            continue
        if wall.is_volume and wall.volume > 1e-12:
            walls.append(wall)
            side_count += int(abs(normal[2]) <= 0.9)
    return walls if side_count else []
