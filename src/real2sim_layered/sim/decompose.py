"""Convex collision decomposition and plane-cut mesh pieces."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import trimesh

from real2sim_layered.schemas import Vec3


def decompose_mesh_convex(
    mesh: trimesh.Trimesh, max_hulls: int = 8, threshold: float = 0.08
) -> list[trimesh.Trimesh]:
    """Return capped-count convex pieces, using one hull when CoACD is unavailable."""
    if max_hulls < 1 or threshold <= 0:
        raise ValueError("Convex decomposition requires max_hulls >= 1 and threshold > 0")
    if mesh.is_empty:
        return []
    if mesh.is_convex:
        return [mesh.copy()]
    try:
        coacd = import_module("coacd")
    except ImportError:
        return [mesh.convex_hull]

    parts = coacd.run_coacd(
        coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold, max_convex_hull=max_hulls
    )
    pieces = [
        trimesh.Trimesh(vertices=vertices, faces=faces).convex_hull
        for vertices, faces in parts
        if len(vertices) >= 4 and len(faces) >= 4
    ]
    return pieces[:max_hulls] or [mesh.convex_hull]


def _clip_convex_hull(
    mesh: trimesh.Trimesh, origin: np.ndarray, normal: np.ndarray
) -> trimesh.Trimesh:
    offsets = (mesh.vertices - origin) @ normal
    if float(offsets.max()) <= 1e-9:
        return trimesh.Trimesh()
    vertices, faces, _ = trimesh.intersections.slice_faces_plane(
        mesh.vertices, mesh.faces, normal, origin
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces).convex_hull


def _slice_capped(mesh: trimesh.Trimesh, origin: np.ndarray, normal: np.ndarray) -> trimesh.Trimesh:
    if mesh.is_empty:
        return mesh.copy()

    offsets = (mesh.vertices - origin) @ normal
    if float(offsets.min()) >= -1e-9:
        return mesh.copy()
    if float(offsets.max()) <= 1e-9:
        return trimesh.Trimesh()

    try:
        cut = trimesh.intersections.slice_mesh_plane(mesh, normal, origin, cap=True)
    except ImportError:
        cut = None
    except ValueError as error:
        if "No available triangulation engine" not in str(error):
            raise
        cut = None
    if cut is not None and cut.is_watertight:
        return cut
    pieces = (
        _clip_convex_hull(piece, origin, normal) for piece in mesh.split(only_watertight=False)
    )
    combined = trimesh.util.concatenate([piece for piece in pieces if not piece.is_empty])
    assert isinstance(combined, trimesh.Trimesh)
    return combined


def bisect_mesh_by_plane(
    mesh: trimesh.Trimesh, plane_origin: Vec3, plane_normal: Vec3
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Return capped positive and negative pieces, using clipped hulls as the capping fallback."""
    origin = np.asarray(plane_origin, dtype=float)
    normal = np.asarray(plane_normal, dtype=float)
    length = float(np.linalg.norm(normal))
    if not np.isfinite(length) or length == 0 or not np.all(np.isfinite(origin)):
        raise ValueError("A cutting plane requires a finite origin and a finite nonzero normal")
    normal /= length
    return _slice_capped(mesh, origin, normal), _slice_capped(mesh, origin, -normal)
