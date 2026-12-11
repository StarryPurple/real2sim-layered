"""Vectorized solver-independent signed distance fields for primitives and convex meshes."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import EntitySpec, PartSpec
from real2sim_layered.sim.cavity import build_hollow_container_boxes

PoseLike = tuple[np.ndarray | Sequence[float], np.ndarray | Sequence[float] | Rotation]

_HALFSPACE_CACHE_MAX = 64
_HALFSPACE_CACHE: OrderedDict[tuple[str, int, int], tuple[ConvexHalfSpace, ...]] = OrderedDict()


@dataclass(frozen=True)
class ConvexHalfSpace:
    """Half-space SDF representation of one convex polyhedron: phi(x) = max_f (n_f . x - d_f)."""

    normals: np.ndarray
    offsets: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    volume_m3: float

    @classmethod
    def from_mesh(cls, mesh: trimesh.Trimesh) -> ConvexHalfSpace:
        """Build outward face normals and plane offsets from a convex mesh piece."""
        hull = cast(trimesh.Trimesh, mesh.convex_hull) if len(mesh.vertices) >= 4 else mesh
        vertices = np.asarray(hull.vertices, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(hull.faces, dtype=np.int64).reshape(-1, 3)
        if len(faces) == 0:
            raise ValueError("Convex mesh has no faces for half-space SDF")
        v0 = vertices[faces[:, 0]]
        raw_normals = np.cross(vertices[faces[:, 1]] - v0, vertices[faces[:, 2]] - v0)
        norms = np.linalg.norm(raw_normals, axis=1)
        valid = norms > 1e-12
        if not np.any(valid):
            raise ValueError("Convex mesh has only degenerate faces")
        normals = raw_normals[valid] / norms[valid, None]
        v0 = v0[valid]
        centroid = np.mean(vertices, axis=0)
        flip = np.einsum("ij,ij->i", normals, v0 - centroid[None, :]) < 0.0
        normals[flip] *= -1.0
        offsets = np.einsum("ij,ij->i", normals, v0)
        raw_vol = float(hull.volume)
        vol = abs(raw_vol) if math.isfinite(raw_vol) else 0.0
        return cls(
            normals=normals,
            offsets=offsets,
            vertices=vertices,
            faces=faces[valid],
            volume_m3=vol,
        )

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Evaluate vectorized half-space SDF at points of shape (N, 3)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return np.empty(0, dtype=np.float64)
        return np.max(pts @ self.normals.T - self.offsets[None, :], axis=1)


def parse_pose(pose: PoseLike) -> tuple[np.ndarray, Rotation]:
    """Normalize a pose tuple (position, quat_wxyz | rot_matrix | Rotation)."""
    pos = np.asarray(pose[0], dtype=np.float64).reshape(3)
    orient = pose[1]
    if isinstance(orient, Rotation):
        return pos, orient
    arr = np.asarray(orient, dtype=np.float64)
    if arr.shape == (3, 3):
        return pos, Rotation.from_matrix(arr)
    if arr.size == 4:
        quat = arr.reshape(4)
        norm = float(np.linalg.norm(quat))
        rot = (
            Rotation.from_quat(quat / norm, scalar_first=True)
            if norm > 1e-12
            else Rotation.identity()
        )
        return pos, rot
    raise ValueError(f"Unsupported orientation shape: {arr.shape}")


def sdf_box(points: np.ndarray, half_extents: np.ndarray | Sequence[float]) -> np.ndarray:
    """Exact signed distance to an origin-centered axis-aligned box."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    half = np.asarray(half_extents, dtype=np.float64).reshape(3)
    q = np.abs(pts) - half[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return outside + inside


def sdf_sphere(points: np.ndarray, radius: float) -> np.ndarray:
    """Exact signed distance to an origin-centered sphere."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    return np.linalg.norm(pts, axis=1) - float(radius)


def sdf_cylinder(points: np.ndarray, radius: float, half_height: float) -> np.ndarray:
    """Exact signed distance to an origin-centered Z-aligned cylinder."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    radial = np.hypot(pts[:, 0], pts[:, 1]) - float(radius)
    axial = np.abs(pts[:, 2]) - float(half_height)
    outside = np.hypot(np.maximum(radial, 0.0), np.maximum(axial, 0.0))
    inside = np.minimum(np.maximum(radial, axial), 0.0)
    return outside + inside


def sdf_capsule(points: np.ndarray, radius: float, half_length: float) -> np.ndarray:
    """Exact signed distance to an origin-centered Z-aligned capsule."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    z_clamped = np.clip(pts[:, 2], -float(half_length), float(half_length))
    dz = pts[:, 2] - z_clamped
    return np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2 + dz**2) - float(radius)


def _load_mesh_pieces(path: Path) -> tuple[ConvexHalfSpace, ...]:
    resolved = path.resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    cached = _HALFSPACE_CACHE.get(key)
    if cached is not None:
        _HALFSPACE_CACHE.move_to_end(key)
        return cached
    loaded = trimesh.load(resolved)
    if isinstance(loaded, trimesh.Scene):
        meshes = [
            geom for geom in loaded.dump() if isinstance(geom, trimesh.Trimesh) and len(geom.faces)
        ]
    elif isinstance(loaded, trimesh.Trimesh):
        meshes = [loaded] if len(loaded.faces) else []
    else:
        raise ValueError(f"Unsupported mesh asset at {resolved}: {type(loaded).__name__}")
    pieces = tuple(ConvexHalfSpace.from_mesh(mesh) for mesh in meshes)
    _HALFSPACE_CACHE[key] = pieces
    _HALFSPACE_CACHE.move_to_end(key)
    while len(_HALFSPACE_CACHE) > _HALFSPACE_CACHE_MAX:
        _HALFSPACE_CACHE.popitem(last=False)
    return pieces


def _part_convex_pieces(part: PartSpec) -> tuple[ConvexHalfSpace, ...]:
    if part.collision_mesh_paths:
        pieces: list[ConvexHalfSpace] = []
        for path in part.collision_mesh_paths:
            if path.is_file():
                pieces.extend(_load_mesh_pieces(path))
        if pieces:
            return tuple(pieces)
    if part.hollow_shell is None and part.mesh_path is not None and part.mesh_path.is_file():
        return _load_mesh_pieces(part.mesh_path)
    return ()


def _primitive_signed_distance(part: PartSpec, pts: np.ndarray) -> np.ndarray:
    half = np.asarray(part.size_m, dtype=np.float64) / 2.0
    if part.primitive == "box":
        return sdf_box(pts, half)
    if part.primitive == "sphere":
        return sdf_sphere(pts, float(half[0]))
    if part.primitive == "cylinder":
        return sdf_cylinder(pts, float(half[0]), float(half[2]))
    return sdf_capsule(pts, float(half[0]), float(half[2]))


def part_signed_distance(part: PartSpec, points_part: np.ndarray) -> np.ndarray:
    """Evaluate vectorized SDF of a single part in part-local coordinates."""
    pts = np.asarray(points_part, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    pieces = _part_convex_pieces(part)
    if pieces:
        min_phi = pieces[0].signed_distance(pts)
        for piece in pieces[1:]:
            min_phi = np.minimum(min_phi, piece.signed_distance(pts))
        return min_phi
    if part.hollow_shell is not None:
        walls = build_hollow_container_boxes(part.hollow_shell)
        min_phi = np.full(len(pts), np.inf, dtype=np.float64)
        for _, center, half_ext in walls:
            shifted = pts - np.asarray(center, dtype=np.float64)[None, :]
            min_phi = np.minimum(min_phi, sdf_box(shifted, half_ext))
        return min_phi
    return _primitive_signed_distance(part, pts)


def entity_signed_distance(
    entity: EntitySpec,
    pose: PoseLike,
    points_world: np.ndarray,
) -> np.ndarray:
    """Evaluate vectorized SDF of an entity at world-frame points (N, 3)."""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    pos, rot = parse_pose(pose)
    pts_entity = rot.inv().apply(pts - pos[None, :])
    min_phi = np.full(len(pts), np.inf, dtype=np.float64)
    for part in entity.parts:
        offset = np.asarray(part.local_offset_m, dtype=np.float64)
        phi = part_signed_distance(part, pts_entity - offset[None, :])
        min_phi = np.minimum(min_phi, phi)
    return min_phi


def _part_volume_m3(part: PartSpec) -> float:
    pieces = _part_convex_pieces(part)
    if pieces:
        vol = sum(piece.volume_m3 for piece in pieces)
        if vol > 0.0:
            return vol
    if part.hollow_shell is not None:
        return sum(
            8.0 * hx * hy * hz
            for _, _, (hx, hy, hz) in build_hollow_container_boxes(part.hollow_shell)
        )
    sx, sy, sz = (float(v) for v in part.size_m)
    if part.primitive == "box":
        return sx * sy * sz
    r = 0.5 * sx
    if part.primitive == "sphere":
        return (4.0 / 3.0) * math.pi * r**3
    if part.primitive == "cylinder":
        return math.pi * r**2 * sz
    return math.pi * r**2 * (sz + (4.0 / 3.0) * r)


def entity_characteristic_length(entity: EntitySpec) -> float:
    """Return volume-equivalent characteristic length l_i = Vol_i^(1/3)."""
    total_vol = sum(_part_volume_m3(part) for part in entity.parts)
    return max(total_vol ** (1.0 / 3.0), 1e-6)


def _part_inertia_diag_per_mass(part: PartSpec) -> np.ndarray:
    if part.hollow_shell is not None:
        walls = build_hollow_container_boxes(part.hollow_shell)
        total_v = 0.0
        inertia = np.zeros(3, dtype=np.float64)
        for _, center, (hx, hy, hz) in walls:
            vol = 8.0 * hx * hy * hz
            sx, sy, sz = 2.0 * hx, 2.0 * hy, 2.0 * hz
            local_i = np.array([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2]) / 12.0
            cx, cy, cz = center
            shift_i = np.array([cy**2 + cz**2, cx**2 + cz**2, cx**2 + cy**2])
            inertia += vol * (local_i + shift_i)
            total_v += vol
        if total_v > 0.0:
            return inertia / total_v
    sx, sy, sz = (float(v) for v in part.size_m)
    if part.primitive == "sphere":
        val = 0.4 * (0.5 * sx) ** 2
        return np.array([val, val, val], dtype=np.float64)
    if part.primitive in ("cylinder", "capsule"):
        r = 0.5 * sx
        h = sz if part.primitive == "cylinder" else sz + sx
        i_xy = (3.0 * r**2 + h**2) / 12.0
        return np.array([i_xy, i_xy, 0.5 * r**2], dtype=np.float64)
    return np.array([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2], dtype=np.float64) / 12.0


def entity_inertia_per_mass(entity: EntitySpec) -> np.ndarray:
    """Return mass-normalized 3x3 body-frame inertia tensor I_bar = I / m."""
    weights = np.asarray([float(part.mass_kg) for part in entity.parts], dtype=np.float64)
    total_w = float(np.sum(weights))
    offsets = np.asarray([part.local_offset_m for part in entity.parts], dtype=np.float64)
    com = np.sum(weights[:, None] * offsets, axis=0) / total_w
    eye3 = np.eye(3, dtype=np.float64)
    tensor = np.zeros((3, 3), dtype=np.float64)
    for part, weight, offset in zip(entity.parts, weights, offsets, strict=True):
        rel = offset - com
        part_i = np.diag(_part_inertia_diag_per_mass(part))
        parallel = float(np.dot(rel, rel)) * eye3 - np.outer(rel, rel)
        tensor += (weight / total_w) * (part_i + parallel)
    return tensor


def _allocate_counts(weights: Sequence[float], total: int) -> list[int]:
    if total <= 0 or not weights:
        return [0] * len(weights)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    raw = w / np.sum(w) * total
    counts = np.floor(raw).astype(int)
    remainder = total - int(np.sum(counts))
    if remainder > 0:
        order = np.argsort(-(raw - counts), kind="mergesort")
        for idx in order[:remainder]:
            counts[int(idx)] += 1
    return [int(c) for c in counts]


def _sample_box_points(half: np.ndarray, n_points: int) -> np.ndarray:
    hx, hy, hz = float(half[0]), float(half[1]), float(half[2])
    corners = np.array(
        [
            [sx * hx, sy * hy, sz * hz]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    centers = np.array(
        [
            [hx, 0.0, 0.0],
            [-hx, 0.0, 0.0],
            [0.0, hy, 0.0],
            [0.0, -hy, 0.0],
            [0.0, 0.0, hz],
            [0.0, 0.0, -hz],
        ],
        dtype=np.float64,
    )
    base = np.vstack((centers, corners))
    if n_points <= len(base):
        return base[:n_points]
    rem = n_points - len(base)
    areas = [hy * hz, hy * hz, hx * hz, hx * hz, hx * hy, hx * hy]
    face_counts = _allocate_counts(areas, rem)
    chunks = [base]
    face_specs = (
        (0, hx, 1, hy, 2, hz),
        (0, -hx, 1, hy, 2, hz),
        (1, hy, 0, hx, 2, hz),
        (1, -hy, 0, hx, 2, hz),
        (2, hz, 0, hx, 1, hy),
        (2, -hz, 0, hx, 1, hy),
    )
    for count, (axis, fixed_val, u_ax, u_ext, v_ax, v_ext) in zip(
        face_counts, face_specs, strict=True
    ):
        if count <= 0:
            continue
        side = max(1, math.ceil(math.sqrt(count)))
        grid_1d = (np.arange(side, dtype=np.float64) + 0.5) / side * 2.0 - 1.0
        uu, vv = np.meshgrid(grid_1d, grid_1d, indexing="ij")
        pts = np.zeros((count, 3), dtype=np.float64)
        pts[:, axis] = fixed_val
        pts[:, u_ax] = uu.ravel()[:count] * u_ext
        pts[:, v_ax] = vv.ravel()[:count] * v_ext
        chunks.append(pts)
    return np.vstack(chunks)[:n_points]


def _sample_sphere_points(radius: float, n_points: int) -> np.ndarray:
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * idx / n_points
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = math.pi * (3.0 - math.sqrt(5.0)) * idx
    return float(radius) * np.column_stack((r_xy * np.cos(phi), r_xy * np.sin(phi), z))


def _sample_cylinder_points(radius: float, half_height: float, n_points: int) -> np.ndarray:
    side_area = 4.0 * math.pi * radius * half_height
    cap_area = math.pi * radius**2
    n_side, n_top, n_bot = _allocate_counts((side_area, cap_area, cap_area), n_points)
    chunks: list[np.ndarray] = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    if n_side > 0:
        idx = np.arange(n_side, dtype=np.float64)
        t = (idx + 0.5) / n_side if n_side > 1 else np.array([0.5])
        z = (2.0 * t - 1.0) * half_height
        theta = golden * idx
        chunks.append(np.column_stack((radius * np.cos(theta), radius * np.sin(theta), z)))
    for count, z_val in ((n_top, half_height), (n_bot, -half_height)):
        if count <= 0:
            continue
        idx = np.arange(count, dtype=np.float64)
        rad = radius * np.sqrt(idx / max(count, 1))
        theta = golden * idx
        chunks.append(
            np.column_stack((rad * np.cos(theta), rad * np.sin(theta), np.full(count, z_val)))
        )
    return np.vstack(chunks)[:n_points]


def _sample_capsule_points(radius: float, half_length: float, n_points: int) -> np.ndarray:
    barrel_area = 4.0 * math.pi * radius * half_length
    caps_area = 4.0 * math.pi * radius**2
    n_barrel, n_caps = _allocate_counts((barrel_area, caps_area), n_points)
    chunks: list[np.ndarray] = []
    if n_barrel > 0:
        idx = np.arange(n_barrel, dtype=np.float64)
        z = ((idx + 0.5) / n_barrel * 2.0 - 1.0) * half_length
        theta = math.pi * (3.0 - math.sqrt(5.0)) * idx
        chunks.append(np.column_stack((radius * np.cos(theta), radius * np.sin(theta), z)))
    if n_caps > 0:
        sphere = _sample_sphere_points(radius, n_caps)
        sphere[:, 2] += np.where(sphere[:, 2] >= 0.0, half_length, -half_length)
        chunks.append(sphere)
    return np.vstack(chunks)[:n_points]


def _sample_convex_pieces_points(pieces: Sequence[ConvexHalfSpace], n_points: int) -> np.ndarray:
    weights = [max(piece.volume_m3 ** (2.0 / 3.0), 1e-9) for piece in pieces]
    counts = _allocate_counts(weights, n_points)
    rng = np.random.default_rng(0)
    chunks: list[np.ndarray] = []
    for piece, count in zip(pieces, counts, strict=True):
        if count <= 0:
            continue
        verts = piece.vertices
        n_verts = min(len(verts), max(1, count // 2))
        stride = max(1, len(verts) // n_verts)
        selected_verts = verts[::stride][:n_verts]
        rem = count - len(selected_verts)
        chunks.append(selected_verts)
        if rem > 0 and len(piece.faces) > 0:
            tris = piece.vertices[piece.faces]
            areas = 0.5 * np.linalg.norm(
                np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
            )
            probs = areas / np.sum(areas)
            tri_idx = rng.choice(len(tris), size=rem, p=probs)
            r1 = np.sqrt(rng.random(rem))
            r2 = rng.random(rem)
            chosen = tris[tri_idx]
            pts = (
                (1.0 - r1)[:, None] * chosen[:, 0]
                + (r1 * (1.0 - r2))[:, None] * chosen[:, 1]
                + (r1 * r2)[:, None] * chosen[:, 2]
            )
            chunks.append(pts)
    return np.vstack(chunks)[:n_points]


def _sample_primitive_points(part: PartSpec, n_points: int) -> np.ndarray:
    half = np.asarray(part.size_m, dtype=np.float64) / 2.0
    if part.primitive == "box":
        return _sample_box_points(half, n_points)
    if part.primitive == "sphere":
        return _sample_sphere_points(float(half[0]), n_points)
    if part.primitive == "cylinder":
        return _sample_cylinder_points(float(half[0]), float(half[2]), n_points)
    return _sample_capsule_points(float(half[0]), float(half[2]), n_points)


def _sample_part_local_points(part: PartSpec, n_points: int) -> np.ndarray:
    if n_points <= 0:
        return np.empty((0, 3), dtype=np.float64)
    pieces = _part_convex_pieces(part)
    if pieces:
        return _sample_convex_pieces_points(pieces, n_points)
    if part.hollow_shell is not None:
        walls = build_hollow_container_boxes(part.hollow_shell)
        areas = [8.0 * (hx * hy + hy * hz + hx * hz) for _, _, (hx, hy, hz) in walls]
        counts = _allocate_counts(areas, n_points)
        chunks = [
            _sample_box_points(np.asarray(half_ext, dtype=np.float64), count)
            + np.asarray(center, dtype=np.float64)[None, :]
            for (_, center, half_ext), count in zip(walls, counts, strict=True)
            if count > 0
        ]
        return np.vstack(chunks)[:n_points]
    return _sample_primitive_points(part, n_points)


def sample_entity_surface_points(
    entity: EntitySpec,
    pose: PoseLike,
    n_points: int = 128,
) -> np.ndarray:
    """Deterministically sample world-frame surface points on an entity."""
    if n_points <= 0:
        return np.empty((0, 3), dtype=np.float64)
    pos, rot = parse_pose(pose)
    part_weights = [max(_part_volume_m3(part) ** (2.0 / 3.0), 1e-9) for part in entity.parts]
    counts = _allocate_counts(part_weights, n_points)
    chunks: list[np.ndarray] = []
    for part, count in zip(entity.parts, counts, strict=True):
        if count <= 0:
            continue
        local_pts = _sample_part_local_points(part, count)
        offset = np.asarray(part.local_offset_m, dtype=np.float64)
        world_pts = pos[None, :] + rot.apply(local_pts + offset[None, :])
        chunks.append(world_pts)
    return np.vstack(chunks) if chunks else np.empty((0, 3), dtype=np.float64)


def entity_pair_penetration_m(
    ent_a: EntitySpec,
    pose_a: PoseLike,
    ent_b: EntitySpec,
    pose_b: PoseLike,
    *,
    n_points: int = 128,
) -> float:
    """Return symmetric maximum interpenetration depth (meters) between two posed entities."""
    pts_a = sample_entity_surface_points(ent_a, pose_a, n_points=n_points)
    pts_b = sample_entity_surface_points(ent_b, pose_b, n_points=n_points)
    sdf_a_in_b = entity_signed_distance(ent_b, pose_b, pts_a)
    sdf_b_in_a = entity_signed_distance(ent_a, pose_a, pts_b)
    pen_a = float(np.max(np.maximum(0.0, -sdf_a_in_b))) if len(sdf_a_in_b) else 0.0
    pen_b = float(np.max(np.maximum(0.0, -sdf_b_in_a))) if len(sdf_b_in_a) else 0.0
    return max(pen_a, pen_b)
