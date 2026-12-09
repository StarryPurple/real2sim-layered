"""Envelope-bounded collision geometry for open hollow-shell containers (H_cav)."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal

import numpy as np
import trimesh
from scipy.spatial import QhullError

from real2sim_layered.schemas import CavityApproxPolicy, CavityCarveResult, HollowShellSpec, Vec3

_CAP_NORMAL_Z_MIN = 0.85
_MAX_INWARD_RADIAL_FRAC = 0.85
_MAX_BASE_CAP_HEIGHT_FRAC = 0.40
_BASE_CAP_DEPTH_HEIGHT_FRAC = 0.35
_PROBE_HEIGHT_FRACTIONS = (0.05, 0.10, 0.25, 0.40, 0.50)
_DEPTH_BACKOFF_FACTORS = (1.0, 0.5, 0.25)


@dataclass(frozen=True)
class CarvedContainerWalls:
    """Bounded hollow-container convex walls with volume-weighted mass fractions and report."""

    walls: tuple[trimesh.Trimesh, ...]
    mass_fractions: tuple[float, ...]
    report: CavityCarveResult


@dataclass(frozen=True)
class _CarveContext:
    lower: np.ndarray
    upper: np.ndarray
    center: np.ndarray
    opening: float
    base_z: float
    thickness: float
    depth: float
    probes: np.ndarray


_CAVITY_CACHE: OrderedDict[str, CarvedContainerWalls] = OrderedDict()


def clear_cavity_cache() -> None:
    """Clear the process-local immutable LRU cache of carved container walls."""
    _CAVITY_CACHE.clear()


def cavity_cache_size() -> int:
    """Return the current number of cached carved container wall entries."""
    return len(_CAVITY_CACHE)


def cavity_cache_key(
    mesh: trimesh.Trimesh,
    shell_spec: HollowShellSpec,
    policy: CavityApproxPolicy,
    *,
    mesh_digest: str | None = None,
) -> str:
    """Deterministic immutable geometry key excluding pose/session state."""
    if mesh_digest is None:
        hasher = hashlib.sha256()
        hasher.update(np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes())
        hasher.update(np.ascontiguousarray(mesh.faces, dtype=np.int64).tobytes())
        mesh_digest = hasher.hexdigest()
    payload = f"{mesh_digest}|{shell_spec.model_dump_json()}|{policy.model_dump_json()}".encode()
    return hashlib.sha256(payload).hexdigest()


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


def _failure_result(
    cache_key: str, policy: CavityApproxPolicy, reason: str
) -> CarvedContainerWalls:
    return CarvedContainerWalls(
        walls=(),
        mass_fractions=(),
        report=CavityCarveResult(
            cache_key=cache_key,
            policy_version=policy.policy_version,
            primitive_count=0,
            within_budget=False,
            opening_preserved=False,
            fallback_used=False,
            failure_reason=reason,
        ),
    )


def _store_cache(key: str, result: CarvedContainerWalls, max_entries: int) -> CarvedContainerWalls:
    _CAVITY_CACHE[key] = result
    _CAVITY_CACHE.move_to_end(key)
    while len(_CAVITY_CACHE) > max_entries:
        _CAVITY_CACHE.popitem(last=False)
    return result


def _resolve_sector_band_grid(
    radial_sectors: int, height_bands: int, side_budget: int
) -> tuple[int, int]:
    sectors = radial_sectors
    bands = height_bands
    while bands > 1 and sectors * bands > side_budget:
        bands -= 1
    if sectors * bands > side_budget:
        sectors = max(1, min(sectors, side_budget))
    return sectors, bands


def _opening_axis_probes(
    lower: np.ndarray, upper: np.ndarray, open_face: Literal["-z", "+z"]
) -> np.ndarray:
    cx = 0.5 * float(lower[0] + upper[0])
    cy = 0.5 * float(lower[1] + upper[1])
    z_min = float(lower[2])
    z_max = float(upper[2])
    height = z_max - z_min
    if open_face == "-z":
        zs = [z_min + frac * height for frac in _PROBE_HEIGHT_FRACTIONS]
    else:
        zs = [z_max - frac * height for frac in _PROBE_HEIGHT_FRACTIONS]
    return np.array([[cx, cy, z] for z in zs], dtype=np.float64)


def _hull_contains_any_point(hull: trimesh.Trimesh, probes: np.ndarray, tol: float = 1e-6) -> bool:
    normals = np.asarray(hull.face_normals, dtype=np.float64)
    origins = np.asarray(hull.triangles[:, 0, :], dtype=np.float64)
    interior = np.asarray(hull.vertices, dtype=np.float64).mean(axis=0)
    outward_dots = np.einsum("ij,ij->i", origins - interior[None, :], normals)
    normals = np.where(outward_dots[:, None] < 0.0, -normals, normals)
    offsets = np.einsum("ij,ij->i", origins, normals)
    signed = probes @ normals.T - offsets[None, :]
    return bool(np.any(np.max(signed, axis=1) <= tol))


def _build_convex_prism(points: np.ndarray) -> trimesh.Trimesh | None:
    if len(points) < 4:
        return None
    if np.linalg.matrix_rank(points - points[0], tol=1e-10) < 3:
        return None
    try:
        hull = trimesh.convex.convex_hull(points)
    except QhullError:
        return None
    if not hull.is_volume or float(hull.volume) <= 1e-12:
        return None
    return hull


def _classify_exterior_faces(
    mesh: trimesh.Trimesh, ctx: _CarveContext
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    triangles = vertices[faces]
    tri_min = triangles.min(axis=1)
    tri_max = triangles.max(axis=1)
    in_env = np.all(tri_min <= ctx.upper + 1e-9, axis=1) & np.all(
        tri_max >= ctx.lower - 1e-9, axis=1
    )
    if not np.any(in_env):
        empty_faces = np.empty((0, 3), dtype=np.int64)
        empty_pts = np.empty((0, 3), dtype=np.float64)
        return empty_faces, empty_pts, empty_faces

    active_faces = faces[in_env]
    active_tris = triangles[in_env]
    centroids = active_tris.mean(axis=1)
    normals = np.asarray(mesh.face_normals[in_env], dtype=np.float64)
    watertight = bool(mesh.is_watertight)
    if watertight and float(mesh.volume) < 0.0:
        normals = -normals

    height = float(ctx.upper[2] - ctx.lower[2])
    base_band = min(ctx.thickness, 0.45 * height)
    is_cap = np.abs(normals[:, 2]) > _CAP_NORMAL_Z_MIN
    base_mask = is_cap & (np.abs(centroids[:, 2] - ctx.base_z) <= base_band)
    if watertight:
        base_mask &= (normals[:, 2] * ctx.opening) < 0.0

    side_mask = ~is_cap
    if watertight:
        radial_xy = centroids[:, :2] - ctx.center[:2]
        side_mask &= np.einsum("ij,ij->i", normals[:, :2], radial_xy) > 0.0

    return active_faces[side_mask], centroids[side_mask], active_faces[base_mask]


def _thicken_side_sector(outer_pts: np.ndarray, ctx: _CarveContext) -> trimesh.Trimesh | None:
    clipped_outer = np.clip(outer_pts, ctx.lower, ctx.upper)
    radial_xy = clipped_outer[:, :2] - ctx.center[:2]
    radii = np.linalg.norm(radial_xy, axis=1)
    safe_radii = np.where(radii > 1e-9, radii, 1.0)
    unit_xy = np.where(radii[:, None] > 1e-9, radial_xy / safe_radii[:, None], 0.0)

    for scale in _DEPTH_BACKOFF_FACTORS:
        step = np.minimum(ctx.depth * scale, _MAX_INWARD_RADIAL_FRAC * radii)
        inner_pts = clipped_outer.copy()
        inner_pts[:, :2] = clipped_outer[:, :2] - step[:, None] * unit_xy
        combined = np.clip(np.vstack((clipped_outer, inner_pts)), ctx.lower, ctx.upper)
        hull = _build_convex_prism(combined)
        if hull is not None and not _hull_contains_any_point(hull, ctx.probes):
            return hull
    return None


def _carve_base_cap(
    vertices: np.ndarray, base_faces: np.ndarray, ctx: _CarveContext
) -> trimesh.Trimesh | None:
    if len(base_faces) == 0:
        return None
    v_idx = np.unique(base_faces.ravel())
    outer_pts = np.clip(vertices[v_idx], ctx.lower, ctx.upper)
    height = float(ctx.upper[2] - ctx.lower[2])
    cap_depth = min(ctx.thickness, _BASE_CAP_DEPTH_HEIGHT_FRAC * height)
    z_limit_span = _MAX_BASE_CAP_HEIGHT_FRAC * height
    if ctx.opening > 0.0:
        z_bound = float(ctx.lower[2]) + z_limit_span
        outer_pts[:, 2] = np.minimum(outer_pts[:, 2], z_bound)
        inner_pts = outer_pts.copy()
        inner_pts[:, 2] = np.minimum(outer_pts[:, 2] + cap_depth, z_bound)
    else:
        z_bound = float(ctx.upper[2]) - z_limit_span
        outer_pts[:, 2] = np.maximum(outer_pts[:, 2], z_bound)
        inner_pts = outer_pts.copy()
        inner_pts[:, 2] = np.maximum(outer_pts[:, 2] - cap_depth, z_bound)

    combined = np.clip(np.vstack((outer_pts, inner_pts)), ctx.lower, ctx.upper)
    hull = _build_convex_prism(combined)
    if hull is None or _hull_contains_any_point(hull, ctx.probes):
        return None
    return hull


def _carve_side_walls_for_phase(
    vertices: np.ndarray,
    side_faces: np.ndarray,
    side_centroids: np.ndarray,
    ctx: _CarveContext,
    grid: tuple[int, int],
    phase: float,
) -> tuple[list[trimesh.Trimesh], int]:
    sectors, bands = grid
    rel_xy = side_centroids[:, :2] - ctx.center[:2]
    angles = (np.arctan2(rel_xy[:, 1], rel_xy[:, 0]) + math.pi + phase) % (2.0 * math.pi)
    sector_idx = np.clip(
        np.floor(angles / (2.0 * math.pi) * sectors).astype(np.int64), 0, sectors - 1
    )
    height = float(ctx.upper[2] - ctx.lower[2])
    band_idx = np.clip(
        np.floor((side_centroids[:, 2] - ctx.lower[2]) / height * bands).astype(np.int64),
        0,
        bands - 1,
    )
    bin_ids = band_idx * sectors + sector_idx
    order = np.argsort(bin_ids, kind="stable")
    sorted_bins = bin_ids[order]
    _, split_starts = np.unique(sorted_bins, return_index=True)

    walls: list[trimesh.Trimesh] = []
    dropped = 0
    for idx, start in enumerate(split_starts):
        end = int(split_starts[idx + 1]) if idx + 1 < len(split_starts) else len(order)
        tri_indices = order[int(start) : end]
        v_idx = np.unique(side_faces[tri_indices].ravel())
        hull = _thicken_side_sector(vertices[v_idx], ctx)
        if hull is not None:
            walls.append(hull)
        else:
            dropped += 1
    return walls, dropped


def _carve_side_walls(
    vertices: np.ndarray,
    side_faces: np.ndarray,
    side_centroids: np.ndarray,
    ctx: _CarveContext,
    grid: tuple[int, int],
) -> list[trimesh.Trimesh]:
    walls, dropped = _carve_side_walls_for_phase(
        vertices, side_faces, side_centroids, ctx, grid, phase=0.0
    )
    sectors = grid[0]
    if dropped > 0 and sectors <= 6:
        shifted_walls, shifted_dropped = _carve_side_walls_for_phase(
            vertices, side_faces, side_centroids, ctx, grid, phase=math.pi / sectors
        )
        if len(shifted_walls) > len(walls) or (
            len(shifted_walls) == len(walls) and shifted_dropped < dropped
        ):
            return shifted_walls
    return walls


def _prepare_context(mesh: trimesh.Trimesh, shell_spec: HollowShellSpec) -> _CarveContext | str:
    if (
        mesh.is_empty
        or len(mesh.vertices) == 0
        or len(mesh.faces) == 0
        or not np.isfinite(mesh.vertices).all()
    ):
        return "empty or non-finite container mesh"

    mesh_lower, mesh_upper = np.asarray(mesh.bounds, dtype=np.float64)
    envelope = np.asarray(shell_spec.outer_half_extents_m, dtype=np.float64)
    lower = np.maximum(mesh_lower, -envelope)
    upper = np.minimum(mesh_upper, envelope)
    if np.any(upper <= lower):
        return "container mesh outside declared outer_half_extents_m"

    center = 0.5 * (lower + upper)
    opening = 1.0 if shell_spec.open_face == "+z" else -1.0
    base_z = float(lower[2] if opening > 0.0 else upper[2])
    min_xy_span = float(min(upper[0] - lower[0], upper[1] - lower[1]))
    depth = min(float(shell_spec.wall_thickness_m), 0.45 * min_xy_span)
    probes = _opening_axis_probes(lower, upper, shell_spec.open_face)
    return _CarveContext(
        lower=lower,
        upper=upper,
        center=center,
        opening=opening,
        base_z=base_z,
        thickness=float(shell_spec.wall_thickness_m),
        depth=depth,
        probes=probes,
    )


def carve_container_mesh_walls_bounded(
    mesh: trimesh.Trimesh,
    shell_spec: HollowShellSpec,
    *,
    policy: CavityApproxPolicy | None = None,
    mesh_digest: str | None = None,
) -> CarvedContainerWalls:
    """Bounded, LRU-cached radial-sector and height-band convex wall carving."""
    active_policy = policy or CavityApproxPolicy()
    key = cavity_cache_key(mesh, shell_spec, active_policy, mesh_digest=mesh_digest)
    cached = _CAVITY_CACHE.get(key)
    if cached is not None:
        _CAVITY_CACHE.move_to_end(key)
        return cached

    ctx = _prepare_context(mesh, shell_spec)
    if isinstance(ctx, str):
        return _store_cache(
            key, _failure_result(key, active_policy, ctx), active_policy.max_cache_entries
        )

    side_faces, side_centroids, base_faces = _classify_exterior_faces(mesh, ctx)
    if len(side_faces) == 0:
        return _store_cache(
            key,
            _failure_result(key, active_policy, "no valid exterior side walls within envelope"),
            active_policy.max_cache_entries,
        )

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    base_cap = _carve_base_cap(vertices, base_faces, ctx)
    side_budget = active_policy.max_wall_primitives - int(base_cap is not None)
    grid = _resolve_sector_band_grid(
        active_policy.radial_sectors, active_policy.height_bands, side_budget
    )
    side_walls = _carve_side_walls(vertices, side_faces, side_centroids, ctx, grid)
    if not side_walls:
        return _store_cache(
            key,
            _failure_result(key, active_policy, "no non-degenerate side walls preserved opening"),
            active_policy.max_cache_entries,
        )

    walls = [*side_walls, base_cap] if base_cap is not None else side_walls
    opening_ok = all(not _hull_contains_any_point(wall, ctx.probes) for wall in walls)
    if not opening_ok:
        return _store_cache(
            key,
            _failure_result(key, active_policy, "carved walls invaded container opening axis"),
            active_policy.max_cache_entries,
        )

    volumes = np.array([float(wall.volume) for wall in walls], dtype=np.float64)
    total_vol = float(volumes.sum())
    fractions = tuple(float(v / total_vol) for v in volumes)
    within = 0 < len(walls) <= active_policy.max_wall_primitives
    report = CavityCarveResult(
        cache_key=key,
        policy_version=active_policy.policy_version,
        primitive_count=len(walls),
        within_budget=within,
        opening_preserved=True,
        fallback_used=False,
        failure_reason="" if within else "exceeded max_wall_primitives",
    )
    result = CarvedContainerWalls(
        walls=tuple(walls),
        mass_fractions=fractions,
        report=report,
    )
    return _store_cache(key, result, active_policy.max_cache_entries)


def carve_container_mesh_walls(
    mesh: trimesh.Trimesh, shell_spec: HollowShellSpec
) -> list[trimesh.Trimesh]:
    """Thicken exterior surface patches inward using bounded sector/band convex prisms.

    Delegates to :func:`carve_container_mesh_walls_bounded` and returns the carved walls
    only when both the primitive budget and opening preservation checks succeed.
    """
    result = carve_container_mesh_walls_bounded(mesh, shell_spec)
    if result.report.within_budget and result.report.opening_preserved:
        return list(result.walls)
    return []
