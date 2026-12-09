"""Depth/camera estimators, 3D asset lifters, and multi-granularity part decomposers."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import re
import sys
import tempfile
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from trimesh.visual.texture import TextureVisuals

from real2sim_layered.schemas import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    LiftedAssetBundle,
    LiftedAssetRecord,
    MultiGranularityPartGraph,
    MvoikCase,
    PartGeometryNode,
    SlotCapabilitySpec,
    StageCacheManifest,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.tools.mvoik4d import anonymize_case_token
from real2sim_layered.tools.trackers import _component_crop, _regions


def _vertex_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    visual = mesh.visual
    if visual is None:
        return np.tile([115, 140, 166, 255], (len(mesh.vertices), 1))
    if isinstance(visual, TextureVisuals):
        visual = visual.to_color()
    return np.asarray(visual.vertex_colors)


_ASSET_CACHE_VERSION = "canonical_zup_v2_lab_despill"
_RAW_ASSET_CACHE_VERSION = "raw_zup_unit_v1"
_CANONICAL_AXES_TAG = "z_up_canonical"
_LAB_RAYLEIGH_MEDIAN = 1.1774100225154747  # sqrt(2 * ln(2))
_DESPILL_CHROMA_FLOOR = 18.0
_DESPILL_SIGMA_MULT = 3.0


def _atomic_write_text(path: Path, text: str) -> None:
    """Publish UTF-8 text atomically via a unique same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Publish binary content atomically via a unique same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            mode="wb",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _raw_generation_digest(
    clean_crop: np.ndarray,
    *,
    model_variant: str,
    enable_paint: bool,
    octree_resolution: int,
    num_inference_steps: int,
) -> str:
    """Content-addressed digest for Layer 1 raw 3D generation (strictly excludes target_size_m)."""
    digest = hashlib.sha256(
        repr(
            (
                _RAW_ASSET_CACHE_VERSION,
                clean_crop.shape,
                str(clean_crop.dtype),
                model_variant,
                enable_paint,
                octree_resolution,
                num_inference_steps,
            )
        ).encode("utf-8")
    )
    digest.update(np.ascontiguousarray(clean_crop).tobytes())
    return digest.hexdigest()


def _lifting_fingerprint(raw_generation_sha256: str, target_size_m: Vec3) -> str:
    """Layer 2 canonical export fingerprint combining raw mesh identity with metric target size."""
    return hashlib.sha256(
        repr((_ASSET_CACHE_VERSION, raw_generation_sha256, target_size_m)).encode("utf-8")
    ).hexdigest()


def _canonicalize_raw_mesh_zup_unit(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Convert raw Y-up Hunyuan3D mesh into a centered unit-extent Z-up canonical mesh."""
    result = mesh.copy()
    if result.is_empty or not np.isfinite(result.vertices).all():
        raise ValueError("Raw generated mesh must contain finite vertices and faces")
    result.vertices = np.asarray(result.vertices, dtype=np.float64)[:, [0, 2, 1]] * [1, -1, 1]
    extents = np.asarray(result.extents, dtype=np.float64)
    max_extent = float(np.max(extents))
    if max_extent <= 0.0 or not np.isfinite(max_extent):
        raise ValueError("Raw generated mesh extents must be positive and finite")
    result.apply_translation(-np.asarray(result.bounds, dtype=np.float64).mean(axis=0))
    result.apply_scale(1.0 / max_extent)
    return result


def _load_raw_mesh(path: Path) -> trimesh.Trimesh | None:
    if not path.is_file():
        return None
    try:
        loaded = trimesh.load(path, file_type="glb", force="mesh")
    except Exception:
        return None
    if not isinstance(loaded, trimesh.Trimesh) or loaded.is_empty:
        return None
    return loaded


def _asset_digest(mesh: trimesh.Trimesh, crop: np.ndarray | None, options: tuple) -> str:
    digest = hashlib.sha256(repr((_ASSET_CACHE_VERSION, options)).encode())
    for array in (mesh.vertices, mesh.faces, _vertex_colors(mesh), crop):
        if array is not None:
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _cached_asset(path: Path, fingerprint: str) -> LiftedAssetRecord | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("fingerprint") != fingerprint:
            return None
        record = LiftedAssetRecord.model_validate(payload["asset"])
    except Exception:
        return None
    paths: list[Path | None] = [record.mesh_path, record.texture_path, *record.collision_mesh_paths]
    if record.raw_mesh_path is not None:
        paths.append(record.raw_mesh_path)
    return record if all(p is not None and p.is_file() for p in paths) else None


def _repair_mesh_watertightness(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, bool]:
    """Attempt lightweight manifold/hole repair when a mesh is not watertight."""
    if mesh.is_watertight:
        return mesh, True
    repaired = mesh.copy()
    try:
        repaired.merge_vertices()
        nondegenerate = repaired.nondegenerate_faces()
        if np.any(nondegenerate):
            repaired.update_faces(nondegenerate)
        trimesh.repair.fill_holes(repaired)
        trimesh.repair.fix_normals(repaired)
    except Exception:
        return mesh, bool(mesh.is_watertight)
    if repaired.is_empty or not np.isfinite(repaired.vertices).all():
        return mesh, bool(mesh.is_watertight)
    if repaired.is_watertight and repaired.volume < 0:
        repaired.invert()
    return repaired, bool(repaired.is_watertight)


def _isotropic_mesh_scale(extents: np.ndarray, target_size: Vec3) -> float:
    """Compute isotropic scale preserving true 3D aspect ratio without thin-Y collapse."""
    sx, sy, sz = (float(target_size[0]), float(target_size[1]), float(target_size[2]))
    ex, ey, ez = (float(extents[0]), float(extents[1]), float(extents[2]))
    if sy < min(sx, sz):
        # Monocular front-surface depth underestimates Y thickness; scale from image-plane (X, Z).
        scale_xz_area = math.sqrt((sx * sz) / (ex * ez))
        max_diag_scale = math.hypot(sx, sz) / max(ex, ez)
        return min(scale_xz_area, max_diag_scale)
    return min(sx / ex, sy / ey, sz / ez)


def _front_surface_offset_m(mesh: trimesh.Trimesh) -> float:
    """Geometric distance from canonical origin (0, 0, 0) to front-most surface along -Y."""
    if mesh.is_empty or len(mesh.vertices) == 0:
        return 0.0
    front_y = float(np.asarray(mesh.bounds, dtype=np.float64)[0, 1])
    return max(0.0, -front_y)


def _normalized_mesh(mesh: trimesh.Trimesh, size: Vec3, align: bool) -> trimesh.Trimesh:
    result = mesh.copy()
    if result.is_empty or not np.isfinite(result.vertices).all():
        raise ValueError("Mesh must contain finite vertices and faces")
    if align:
        result.vertices = np.asarray(result.vertices)[:, [0, 2, 1]] * [1, -1, 1]
    result, _ = _repair_mesh_watertightness(result)
    result.fix_normals(multibody=True)
    if result.volume < 0:
        result.invert()
    extents = np.asarray(result.extents, dtype=np.float64)
    if np.any(extents <= 0) or not np.isfinite(size).all() or min(size) <= 0:
        raise ValueError("Mesh extents and target size must be positive and finite")
    result.apply_translation(-np.asarray(result.bounds, dtype=np.float64).mean(axis=0))
    result.apply_scale(_isotropic_mesh_scale(extents, size))
    return result


def _interior_core_mask(fg: np.ndarray) -> np.ndarray:
    """Compute an eroded interior foreground core with safe fallback on thin structures."""
    h, w = fg.shape
    radius = max(2, round(min(h, w) * 0.06))
    interior = np.asarray(binary_erosion(fg, iterations=radius), dtype=bool)
    if int(interior.sum()) >= 16:
        return interior
    eroded_once = np.asarray(binary_erosion(fg, iterations=1), dtype=bool)
    if int(eroded_once.sum()) >= 8:
        return eroded_once
    distances = np.asarray(distance_transform_edt(fg), dtype=np.float64)
    max_dist = float(distances.max())
    if max_dist <= 0.0:
        return np.zeros_like(fg, dtype=bool)
    return fg & (distances >= max(1.0, max_dist * 0.5))


def _despill_crop_border(crop_rgba: np.ndarray) -> np.ndarray:
    """Remove outer-ring background chroma spill in CIE Lab while preserving interior colors."""
    arr = np.asarray(crop_rgba)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("Chroma despill requires an RGBA crop")
    if np.issubdtype(arr.dtype, np.floating):
        rgba = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    else:
        rgba = arr.astype(np.uint8, copy=True)
    fg = rgba[..., 3] >= 128
    if not fg.any():
        return rgba
    interior = _interior_core_mask(fg)
    ring = fg & ~interior
    if not interior.any() or not ring.any():
        return rgba

    rgb_f32 = rgba[..., :3].astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2LAB)
    ab = lab[..., 1:3].astype(np.float64)

    int_ab = ab[interior]
    med_ab = np.median(int_ab, axis=0)
    d_int = np.linalg.norm(int_ab - med_ab, axis=1)
    robust_sigma = float(np.median(d_int)) / _LAB_RAYLEIGH_MEDIAN
    threshold = max(_DESPILL_CHROMA_FLOOR, _DESPILL_SIGMA_MULT * robust_sigma)

    ring_rows, ring_cols = np.where(ring)
    ring_ab = ab[ring_rows, ring_cols]
    d_ring = np.linalg.norm(ring_ab - med_ab, axis=1)
    outlier_idx = np.flatnonzero(d_ring > threshold)
    if outlier_idx.size == 0:
        return rgba

    step = max(1, len(int_ab) // 2048)
    nearest_int_dist, _ = KDTree(int_ab[::step]).query(ring_ab[outlier_idx])
    confirmed = outlier_idx[np.asarray(nearest_int_dist) >= _DESPILL_CHROMA_FLOOR]
    if confirmed.size == 0:
        return rgba

    spilled = np.zeros_like(fg)
    spilled[ring_rows[confirmed], ring_cols[confirmed]] = True
    nearest = np.asarray(
        distance_transform_edt(~interior, return_distances=False, return_indices=True), dtype=int
    )
    rgba[spilled, :3] = rgba[nearest[0][spilled], nearest[1][spilled], :3]
    return rgba


def _photo_texture(mesh: trimesh.Trimesh, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if crop.ndim != 3 or crop.shape[2] != 4:
        raise ValueError("Photo texture requires an RGBA crop")
    rgba = np.asarray(crop)
    if np.issubdtype(rgba.dtype, np.floating):
        rgba = np.clip(rgba * 255, 0, 255).astype(np.uint8)
    mask = rgba[..., 3] >= 128
    if not mask.any():
        raise ValueError("Photo texture requires visible foreground")
    rgba = _despill_crop_border(rgba)
    eroded = np.asarray(
        binary_erosion(mask, iterations=max(2, round(min(mask.shape) * 0.02))), dtype=bool
    )
    if not eroded.any():
        distances = np.asarray(distance_transform_edt(mask))
        eroded = distances == distances.max()
    nearest = np.asarray(
        distance_transform_edt(~eroded, return_distances=False, return_indices=True), dtype=int
    )
    texture = rgba[..., :3][tuple(nearest)].astype(np.uint8)
    rows, columns = np.where(mask)
    uv = (mesh.vertices[:, [0, 2]] - mesh.bounds[0, [0, 2]]) / mesh.extents[[0, 2]]
    uv[:, 0] = (columns.min() + uv[:, 0] * np.ptp(columns)) / max(1, mask.shape[1] - 1)
    uv[:, 1] = 1 - (rows.max() - uv[:, 1] * np.ptp(rows)) / max(1, mask.shape[0] - 1)
    return texture, uv


def _vertex_texture(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh.vertices)
    radius = np.maximum(np.linalg.norm(vertices, axis=1), 1e-12)
    uv = np.column_stack(
        (
            np.arctan2(vertices[:, 1], vertices[:, 0]) / (2 * np.pi) + 0.5,
            np.arcsin(np.clip(vertices[:, 2] / radius, -1, 1)) / np.pi + 0.5,
        )
    )
    colors = _vertex_colors(mesh)[:, :3]
    horizontal, vertical = np.meshgrid(np.linspace(0, 1, 256), np.linspace(1, 0, 128))
    tiled_uv = np.concatenate((uv - np.array([1, 0]), uv, uv + np.array([1, 0])))
    _, indices = KDTree(tiled_uv).query(np.column_stack((horizontal.ravel(), vertical.ravel())))
    return colors[indices % len(colors)].reshape(128, 256, 3), uv


def _write_visual(mesh: trimesh.Trimesh, uv: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as stream:
            for vertex in mesh.vertices:
                stream.write("v " + " ".join(map(str, vertex)) + "\n")
            for coordinate in uv:
                stream.write("vt " + " ".join(map(str, coordinate)) + "\n")
            for face in mesh.faces:
                stream.write("f " + " ".join(f"{index + 1}/{index + 1}" for index in face) + "\n")
            tmp_path = Path(stream.name)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _collision_hulls(mesh: trimesh.Trimesh, threshold: float, limit: int) -> list[trimesh.Trimesh]:
    if not mesh.is_watertight:
        warnings.warn(
            "Non-watertight mesh: using a single convex hull for collision",
            RuntimeWarning,
            stacklevel=2,
        )
        return [mesh.convex_hull]
    try:
        import coacd
    except ImportError:
        warnings.warn("CoACD unavailable: using a single convex hull", RuntimeWarning, stacklevel=2)
        return [mesh.convex_hull]
    try:
        decomposed = coacd.run_coacd(
            coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold, max_convex_hull=limit
        )
    except Exception as exc:
        warnings.warn(
            f"CoACD failed ({exc}); using a single convex hull",
            RuntimeWarning,
            stacklevel=2,
        )
        return [mesh.convex_hull]
    if not decomposed:
        warnings.warn(
            "CoACD returned no collision hulls; using a single convex hull",
            RuntimeWarning,
            stacklevel=2,
        )
        return [mesh.convex_hull]
    return [
        trimesh.Trimesh(vertices=vertices, faces=faces).convex_hull
        for vertices, faces in decomposed
    ]


def _extract_existing_texture(
    mesh: trimesh.Trimesh,
) -> tuple[np.ndarray, np.ndarray] | None:
    visual = mesh.visual
    if not isinstance(visual, TextureVisuals):
        return None
    uv = getattr(visual, "uv", None)
    material = getattr(visual, "material", None)
    image = getattr(material, "image", None) if material is not None else None
    if image is None and material is not None:
        image = getattr(material, "baseColorTexture", None)
    if uv is None or image is None:
        return None
    uv_arr = np.asarray(uv, dtype=np.float32)
    if uv_arr.shape != (len(mesh.vertices), 2) or not np.isfinite(uv_arr).all():
        return None
    tex = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return tex, uv_arr


def _raster_xz_mask(
    points: np.ndarray, lo: np.ndarray, hi: np.ndarray, grid: int = 40
) -> np.ndarray:
    span = np.maximum(hi - lo, 1e-4)
    u = np.clip(((points[:, 0] - lo[0]) / span[0] * (grid - 1)).astype(int), 0, grid - 1)
    v = np.clip(((points[:, 2] - lo[2]) / span[2] * (grid - 1)).astype(int), 0, grid - 1)
    canvas = np.zeros((grid, grid), dtype=bool)
    canvas[v, u] = True
    return canvas


def align_mesh_orientation_to_pointcloud(
    mesh: trimesh.Trimesh, obs_points_world: np.ndarray
) -> trimesh.Trimesh:
    """Align mesh rotation in MuJoCo z-up coords to observed front-facing MoGe-2 point cloud."""
    if len(obs_points_world) < 16 or mesh.is_empty:
        return mesh
    centered_obs = obs_points_world - np.median(obs_points_world, axis=0, keepdims=True)
    obs_lo = np.percentile(centered_obs, 3.0, axis=0)
    obs_hi = np.percentile(centered_obs, 97.0, axis=0)
    obs_span = np.maximum(obs_hi - obs_lo, 0.02)
    obs_mask = _raster_xz_mask(centered_obs, obs_lo, obs_hi)

    sampled = trimesh.sample.sample_surface(mesh, 1500, seed=0)[0]
    sample_v = np.asarray(sampled, dtype=np.float64)
    sample_v = sample_v - sample_v.mean(axis=0, keepdims=True)

    best_score = float("inf")
    best_rot = np.eye(3, dtype=np.float64)
    for yaw_deg in range(0, 360, 15):
        for pitch_deg in (-15, 0, 15):
            rot = Rotation.from_euler("zx", [yaw_deg, pitch_deg], degrees=True).as_matrix()
            rv = sample_v @ rot.T
            rv_lo = rv.min(axis=0)
            rv_hi = rv.max(axis=0)
            rv_span = np.maximum(rv_hi - rv_lo, 1e-4)
            scale = float(np.median(obs_span[[0, 2]] / rv_span[[0, 2]]))
            rv_scaled = rv * scale
            # Front-facing hemisphere along camera viewing direction (+Y_w from -Y_w camera).
            y_cut = float(np.percentile(rv_scaled[:, 1], 55.0))
            front = rv_scaled[rv_scaled[:, 1] <= y_cut]
            if len(front) < 16:
                continue
            dists, _ = KDTree(front).query(centered_obs)
            chamfer = float(np.mean(dists)) / max(0.03, float(np.max(obs_span)))
            pred_mask = _raster_xz_mask(front, obs_lo, obs_hi)
            inter = float(np.logical_and(obs_mask, pred_mask).sum())
            union = float(np.logical_or(obs_mask, pred_mask).sum())
            iou_loss = 1.0 - (inter / max(1.0, union))
            score = chamfer + 0.65 * iou_loss
            if score < best_score:
                best_score = score
                best_rot = rot

    aligned = mesh.copy()
    aligned.vertices = np.asarray(aligned.vertices, dtype=np.float64) @ best_rot.T
    return aligned


def decompose_and_export_mesh(
    raw_mesh: trimesh.Trimesh,
    target_size_m: Vec3,
    out_dir: Path,
    asset_id: str,
    *,
    align_yup_to_zup: bool = False,
    source_rgba_crop: np.ndarray | None = None,
    coacd_threshold: float = 0.08,
    max_convex_hulls: int = 6,
) -> LiftedAssetRecord:
    """Export centered metric visual geometry, photo/painted UVs and convex collision assets."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", asset_id):
        raise ValueError("asset_id must be a nonempty filesystem-safe identifier")
    if max_convex_hulls < 1 or not np.isfinite(coacd_threshold) or coacd_threshold <= 0:
        raise ValueError("CoACD threshold and hull limit must be positive")
    options = (target_size_m, align_yup_to_zup, coacd_threshold, max_convex_hulls)
    fingerprint = _asset_digest(raw_mesh, source_rgba_crop, options)
    out_dir = out_dir.resolve()
    meta_path = out_dir / f"{asset_id}_meta.json"
    cached = _cached_asset(meta_path, fingerprint)
    if cached is not None:
        return cached
    mesh = _normalized_mesh(raw_mesh, target_size_m, align_yup_to_zup)
    existing_tex = _extract_existing_texture(mesh)
    if existing_tex is not None:
        texture, uv = existing_tex
    elif source_rgba_crop is not None:
        texture, uv = _photo_texture(mesh, source_rgba_crop)
    else:
        texture, uv = _vertex_texture(mesh)
    hulls = _collision_hulls(mesh, coacd_threshold, max_convex_hulls)
    out_dir.mkdir(parents=True, exist_ok=True)
    texture_path = out_dir / f"{asset_id}_texture.png"
    mesh_path = out_dir / f"{asset_id}_visual.obj"
    texture_buf = io.BytesIO()
    Image.fromarray(texture).save(texture_buf, format="PNG")
    _atomic_write_bytes(texture_path, texture_buf.getvalue())
    _write_visual(mesh, uv, mesh_path)
    hull_paths = []
    for index, hull in enumerate(hulls):
        path = out_dir / f"{asset_id}_hull_{index}.obj"
        _atomic_write_text(path, cast(str, hull.export(file_type="obj")))
        hull_paths.append(path)
    color = texture.reshape(-1, 3).mean(axis=0) / 255
    record = LiftedAssetRecord(
        entity_id=asset_id,
        mesh_path=mesh_path,
        texture_path=texture_path,
        collision_mesh_paths=hull_paths,
        size_m=cast(Vec3, tuple(map(float, mesh.extents))),
        front_surface_offset_m=_front_surface_offset_m(mesh),
        mesh_is_watertight=bool(mesh.is_watertight),
        canonical_axes_tag=_CANONICAL_AXES_TAG,
        mean_rgba=(float(color[0]), float(color[1]), float(color[2]), 1.0),
    )
    _atomic_write_text(
        meta_path,
        json.dumps({"fingerprint": fingerprint, "asset": record.model_dump(mode="json")}),
    )
    return record


# ---------------------------------------------------------------------------
# Depth & Camera Estimators
# ---------------------------------------------------------------------------


@dataclass
class CanonicalFloorDepthEstimator:
    """Deterministic canonical floor/camera estimator for offline CPU smoke tests."""

    floor_z_m: float = 0.0

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="canonical_floor",
            slot="depth_camera",
            metric_scale=True,
        )

    def estimate(self, case: MvoikCase, *, cutoff_frame: int | None = None) -> CameraDepthBundle:
        _ = (case, cutoff_frame)
        return CameraDepthBundle(
            estimator_id=self.capability.plugin_id,
            metric_scale=True,
            floor_z_m=self.floor_z_m,
            camera=CameraSpec(name="input", position=(0.0, -1.2, 0.55)),
        )


@dataclass
class MoGeMetricDepthEstimator:
    """Capability-declared metric depth & intrinsics estimator (MoGe / Depth Anything)."""

    checkpoint_path: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="moge_metric",
            slot="depth_camera",
            metric_scale=True,
        )

    def estimate(self, case: MvoikCase, *, cutoff_frame: int | None = None) -> CameraDepthBundle:
        _ = (case, cutoff_frame)
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            raise RuntimeError("MoGe metric depth estimator requires a bound checkpoint path.")
        raise NotImplementedError("GPU MoGe inference executes on the cluster worker node.")


# ---------------------------------------------------------------------------
# 3D Asset Lifters (Generic Slot: Procedural / Hunyuan3D-2 / SAM 3D Objects)
# ---------------------------------------------------------------------------


@dataclass
class ProceduralProxyLifter:
    """Lightweight offline primitive proxy lifter with canonical placement."""

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="procedural_proxy",
            slot="asset_lifter",
            provides_scene_pose=False,
            provides_parts=False,
            handles_occlusion=False,
        )

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle:
        _ = case
        floor_z = depth.floor_z_m if depth is not None else 0.0
        ids = tracks.instance_ids or ["entity_0"]
        assets: dict[str, LiftedAssetRecord] = {}
        for idx, entity_id in enumerate(ids):
            x_off = (idx - 0.5 * (len(ids) - 1)) * 0.14
            assets[entity_id] = LiftedAssetRecord(
                entity_id=entity_id,
                primitive_fallback="box",
                size_m=(0.05, 0.05, 0.05),
                front_surface_offset_m=0.025,
                mesh_is_watertight=True,
                canonical_axes_tag=_CANONICAL_AXES_TAG,
                scene_position=(x_off, 0.0, floor_z + 0.06),
                scene_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            )
        return LiftedAssetBundle(
            lifter_id=self.capability.plugin_id,
            provides_scene_pose=False,
            provides_parts=False,
            assets=assets,
        )


def _remap_dino_state(state: dict[str, Any], prefix: str) -> None:
    replacements = {
        ".attention.attention.query.": ".attention.q_proj.",
        ".attention.attention.key.": ".attention.k_proj.",
        ".attention.attention.value.": ".attention.v_proj.",
        ".attention.output.dense.": ".attention.o_proj.",
        ".mlp.weights_out.": ".mlp.down_proj.",
    }
    for key in list(state):
        if not key.startswith(prefix):
            continue
        if ".mlp.weights_in." in key:
            gate, up = state.pop(key).chunk(2, dim=0)
            state[key.replace(".mlp.weights_in.", ".mlp.gate_proj.")] = gate
            state[key.replace(".mlp.weights_in.", ".mlp.up_proj.")] = up
            continue
        for old, new in replacements.items():
            if old in key:
                state[key.replace(old, new)] = state.pop(key)
                break


class _UnavailableMeshFilter:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError(
            "Optional pymeshlab filters are unavailable; use trimesh/CoACD processing"
        )


def _rgba_only_remove(image: Image.Image, **_kwargs: Any) -> Image.Image:
    if image.mode != "RGBA" or image.getchannel("A").getextrema()[0] == 255:
        raise ValueError("Background removal requires a pre-segmented RGBA input")
    return image


@contextmanager
def _hunyuan_import_shims() -> Iterator[None]:
    from transformers import Dinov2Model

    model_class = cast(Any, Dinov2Model)
    original = model_class._load_from_state_dict
    diff_cls: Any = None
    orig_from_pretrained: Any = None
    if importlib.util.find_spec("diffusers") is not None:
        diff_cls = cast(Any, importlib.import_module("diffusers").DiffusionPipeline)
        orig_from_pretrained = diff_cls.from_pretrained.__func__

    def load(model: Any, state: dict[str, Any], prefix: str, *args: Any, **kwargs: Any) -> Any:
        if any(".attention.q_proj." in name for name in model.state_dict()):
            _remap_dino_state(state, prefix)
        return original(model, state, prefix, *args, **kwargs)

    def trust_local_custom(cls: Any, *args: Any, **kwargs: Any) -> Any:
        if "custom_pipeline" in kwargs:
            kwargs.setdefault("trust_remote_code", True)
        return orig_from_pretrained(cls, *args, **kwargs)

    replacements = {
        "pymeshlab": {"MeshSet": _UnavailableMeshFilter, "Mesh": _UnavailableMeshFilter},
        "rembg": {"remove": _rgba_only_remove, "new_session": _UnavailableMeshFilter},
    }
    installed = []
    model_class._load_from_state_dict = load
    if diff_cls is not None:
        diff_cls.from_pretrained = classmethod(trust_local_custom)
    try:
        for name, attributes in replacements.items():
            if name not in sys.modules:
                module = ModuleType(name)
                module.__dict__.update(attributes)
                sys.modules[name] = module
                installed.append(name)
        yield
    finally:
        model_class._load_from_state_dict = original
        if diff_cls is not None and orig_from_pretrained is not None:
            diff_cls.from_pretrained = classmethod(orig_from_pretrained)
        for name in installed:
            del sys.modules[name]


def _entity_crop(case: MvoikCase, tracks: InstanceTrackBundle, entity_id: str) -> np.ndarray:
    path = tracks.cropped_rgba_paths.get(entity_id)
    if path is None and not case.input_frames:
        raise ValueError("Lifting requires an RGBA crop or an input frame")
    with Image.open(path if path is not None else case.input_frames[0]) as image:
        rgba = image.convert("RGBA")
        bounds = rgba.getchannel("A").getbbox()
        if bounds is None:
            raise ValueError(f"No visible foreground for {entity_id}")
        if path is None and (
            len(tracks.instance_ids) > 1 or tracks.centroids_px_by_instance.get(entity_id)
        ):
            return _isolated_crop(np.array(rgba), tracks, entity_id)
        if path is None:
            rgba = rgba.crop(bounds)
        return np.array(rgba)


def _isolated_crop(rgba: np.ndarray, tracks: InstanceTrackBundle, entity_id: str) -> np.ndarray:
    _, labels, _, centers = _regions(rgba)
    centroids = tracks.centroids_px_by_instance.get(entity_id)
    if not labels or not centroids:
        raise ValueError(
            f"Multi-instance lifting requires a crop or initial centroid for {entity_id}"
        )
    distances = np.linalg.norm(centers[labels] - np.asarray(centroids[0]), axis=1)
    return _component_crop(rgba, labels[int(np.argmin(distances))])


def _lift_position(
    case: MvoikCase, tracks: InstanceTrackBundle, entity_id: str, floor_z: float, size: Vec3
) -> Vec3:
    centers = tracks.centroids_px_by_instance.get(entity_id)
    if centers:
        horizontal, vertical = centers[0]
        return (
            (horizontal / case.width - 0.5) * 0.6,
            0.0,
            floor_z + size[2] / 2 + (1 - vertical / case.height) * 0.3,
        )
    index = tracks.instance_ids.index(entity_id) if entity_id in tracks.instance_ids else 0
    return ((index - (len(tracks.instance_ids) - 1) / 2) * 0.14, 0.0, floor_z + size[2] / 2 + 0.02)


def _prepare_rgba_square_pil(rgba_crop: np.ndarray, foreground_ratio: float = 0.85) -> Image.Image:
    """Pad a segmented RGBA crop onto a transparent square canvas for Hunyuan3D-2mini."""
    h, w, _ = rgba_crop.shape
    side = max(64, round(max(h, w) / max(0.2, foreground_ratio)))
    canvas = np.zeros((side, side, 4), dtype=np.uint8)
    oy = (side - h) // 2
    ox = (side - w) // 2
    canvas[oy : oy + h, ox : ox + w] = rgba_crop
    return Image.fromarray(canvas, mode="RGBA")


@dataclass
class Hunyuan3DLifter:
    """3D mesh + optional 360-deg texture lifter supporting mini-turbo and full Hunyuan3D-2."""

    repo_dir: Path | None = None
    out_dir: Path | None = None
    raw_cache_dir: Path | None = None
    device: str | None = None
    model_variant: str = "mini"
    enable_paint: bool = False
    octree_resolution: int = 160
    num_inference_steps: int = 5
    _pipeline: Any = field(default=None, init=False, repr=False)
    _paint_pipeline: Any = field(default=None, init=False, repr=False)

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        import torch
        from huggingface_hub import snapshot_download

        if self.repo_dir is None:
            raise RuntimeError("Hunyuan3D requires a source checkout")
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.model_variant == "full":
            repo_id = "tencent/Hunyuan3D-2"
            dit_sub = "hunyuan3d-dit-v2-0"
            vae_sub = "hunyuan3d-vae-v2-0"
            allow_patterns = [
                "config.json",
                f"{dit_sub}/*",
                f"{vae_sub}/*",
            ]
        else:
            repo_id = "tencent/Hunyuan3D-2mini"
            dit_sub = "hunyuan3d-dit-v2-mini-turbo"
            vae_sub = "hunyuan3d-vae-v2-mini-turbo"
            allow_patterns = [
                "config.json",
                f"{dit_sub}/*.yaml",
                f"{dit_sub}/*.safetensors",
                f"{vae_sub}/*.yaml",
                f"{vae_sub}/*.safetensors",
            ]
        try:
            checkpoint = snapshot_download(
                repo_id,
                allow_patterns=allow_patterns,
                local_files_only=True,
            )
        except Exception:
            checkpoint = snapshot_download(
                repo_id,
                allow_patterns=allow_patterns,
            )
        checkout = str(self.repo_dir.resolve())
        sys.path.insert(0, checkout)
        try:
            with _hunyuan_import_shims():
                pipeline_class = importlib.import_module(
                    "hy3dgen.shapegen"
                ).Hunyuan3DDiTFlowMatchingPipeline
                pipeline = pipeline_class.from_pretrained(
                    checkpoint,
                    subfolder=dit_sub,
                    use_safetensors=True,
                    device=device,
                    dtype=torch.float32 if device == "cpu" else torch.float16,
                )
                pipeline.vae = type(pipeline.vae).from_pretrained(
                    checkpoint,
                    subfolder=vae_sub,
                    use_safetensors=True,
                    device=device,
                    dtype=torch.float32 if device == "cpu" else torch.float16,
                )
                if hasattr(pipeline, "enable_flashvdm") and self.model_variant != "full":
                    pipeline.enable_flashvdm()
                self._pipeline = pipeline
        finally:
            sys.path.remove(checkout)
        return self._pipeline

    def _try_paint_mesh(self, raw_mesh: trimesh.Trimesh, crop_pil: Image.Image) -> trimesh.Trimesh:
        if not self.enable_paint or self.repo_dir is None:
            return raw_mesh
        if importlib.util.find_spec("custom_rasterizer") is None:
            return raw_mesh
        checkout = str(self.repo_dir.resolve())
        sys.path.insert(0, checkout)
        try:
            with _hunyuan_import_shims():
                if self._paint_pipeline is None:
                    paint_cls = importlib.import_module("hy3dgen.texgen").Hunyuan3DPaintPipeline
                    self._paint_pipeline = paint_cls.from_pretrained("tencent/Hunyuan3D-2")
                painted = self._paint_pipeline(raw_mesh, image=crop_pil)
                if isinstance(painted, trimesh.Trimesh):
                    return painted
        except Exception as exc:
            warnings.warn(
                f"Hunyuan3D paint skipped ({exc}); falling back to photo UV texture",
                RuntimeWarning,
                stacklevel=2,
            )
        finally:
            if checkout in sys.path:
                sys.path.remove(checkout)
        return raw_mesh

    def _run_shape_pipeline(self, clean_crop: np.ndarray) -> tuple[trimesh.Trimesh, bool]:
        pipeline = self._load_pipeline()
        meshes: list[Any] = []
        last_error: RuntimeError | None = None
        used_pil = _prepare_rgba_square_pil(clean_crop, foreground_ratio=0.85)
        for ratio, octree_res in (
            (0.85, self.octree_resolution),
            (0.70, min(128, self.octree_resolution)),
        ):
            used_pil = _prepare_rgba_square_pil(clean_crop, foreground_ratio=ratio)
            try:
                meshes = pipeline(
                    image=used_pil,
                    num_inference_steps=self.num_inference_steps,
                    octree_resolution=octree_res,
                    output_type="trimesh",
                )
            except RuntimeError as exc:
                last_error = exc
                continue
            if meshes and isinstance(meshes[0], trimesh.Trimesh):
                break
        if not meshes or not isinstance(meshes[0], trimesh.Trimesh):
            if last_error is None:
                raise RuntimeError("Hunyuan3D did not return a triangle mesh")
            return trimesh.creation.box(extents=(0.08, 0.08, 0.08)), True
        raw_mesh = meshes[0]
        if len(raw_mesh.faces) > 12000:
            try:
                raw_mesh = raw_mesh.simplify_quadric_decimation(face_count=8000)
            except Exception as exc:
                warnings.warn(f"Mesh decimation skipped ({exc})", RuntimeWarning, stacklevel=2)
        return self._try_paint_mesh(raw_mesh, used_pil), False

    def _load_or_generate_raw_mesh(
        self,
        clean_crop: np.ndarray,
        directory: Path,
        raw_sha: str,
    ) -> tuple[trimesh.Trimesh, Path | None]:
        """Layer 1 content-addressed raw Z-up unit mesh cache (independent of target_size_m)."""
        raw_root = (self.raw_cache_dir or (directory / "raw_generation")).resolve()
        raw_dir = raw_root / raw_sha[:16]
        raw_mesh_path = raw_dir / "raw_mesh.glb"
        raw_meta_path = raw_dir / "raw_meta.json"
        if raw_meta_path.is_file() and raw_mesh_path.is_file():
            try:
                manifest = StageCacheManifest.model_validate_json(
                    raw_meta_path.read_text(encoding="utf-8")
                )
                if manifest.stage == "raw_generation" and manifest.input_digest == raw_sha:
                    cached_mesh = _load_raw_mesh(raw_mesh_path)
                    if cached_mesh is not None:
                        return cached_mesh, raw_mesh_path
            except (OSError, ValueError, KeyError) as exc:
                warnings.warn(
                    f"Ignoring unreadable raw generation cache at {raw_meta_path}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        raw_mesh, is_fallback = self._run_shape_pipeline(clean_crop)
        canonical_unit = _canonicalize_raw_mesh_zup_unit(raw_mesh)
        if is_fallback:
            # Never overwrite the shared content-addressed raw cache slot with a fallback proxy.
            return canonical_unit, None
        glb_bytes = cast(bytes, canonical_unit.export(file_type="glb"))
        _atomic_write_bytes(raw_mesh_path, glb_bytes)
        manifest = StageCacheManifest(
            stage="raw_generation",
            input_digest=raw_sha,
            algo_version=(
                f"{_RAW_ASSET_CACHE_VERSION}:{self.model_variant}"
                f":paint={int(self.enable_paint)}"
                f":oct={self.octree_resolution}"
                f":steps={self.num_inference_steps}"
            ),
            artifacts={"raw_mesh": str(raw_mesh_path)},
        )
        _atomic_write_text(raw_meta_path, manifest.model_dump_json(indent=2))
        reloaded = _load_raw_mesh(raw_mesh_path)
        return (reloaded if reloaded is not None else canonical_unit), raw_mesh_path

    def _lift_crop(
        self,
        crop: np.ndarray,
        directory: Path,
        entity_id: str,
        *,
        target_size_m: Vec3 = (0.12, 0.12, 0.12),
        obs_points_world: np.ndarray | None = None,
    ) -> LiftedAssetRecord:
        # Canonical asset geometry never bakes observation-frame rotations; world 6-DoF pose
        # is owned exclusively by PoseTrack / Stage 2.5.
        _ = obs_points_world
        clean_crop = _despill_crop_border(crop)
        raw_sha = _raw_generation_digest(
            clean_crop,
            model_variant=self.model_variant,
            enable_paint=self.enable_paint,
            octree_resolution=self.octree_resolution,
            num_inference_steps=self.num_inference_steps,
        )
        signature = _lifting_fingerprint(raw_sha, target_size_m)
        directory = directory.resolve()
        meta_path = directory / f"{entity_id}_meta.json"
        if meta_path.is_file():
            try:
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
                if payload.get("lifting_fingerprint") == signature:
                    cached = _cached_asset(meta_path, payload["fingerprint"])
                    if cached is not None and cached.raw_generation_sha256 == raw_sha:
                        return cached
            except (OSError, ValueError, KeyError) as exc:
                warnings.warn(
                    f"Ignoring unreadable canonical asset metadata at {meta_path}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        unit_mesh, raw_mesh_path = self._load_or_generate_raw_mesh(clean_crop, directory, raw_sha)
        asset = decompose_and_export_mesh(
            unit_mesh,
            target_size_m,
            directory,
            entity_id,
            align_yup_to_zup=False,
            source_rgba_crop=clean_crop,
        )
        asset = asset.model_copy(
            update={
                "raw_mesh_path": raw_mesh_path,
                "raw_generation_sha256": raw_sha if raw_mesh_path is not None else None,
            }
        )
        if raw_mesh_path is not None:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            payload["lifting_fingerprint"] = signature
            payload["raw_generation_sha256"] = raw_sha
            payload["asset"] = asset.model_dump(mode="json")
            _atomic_write_text(meta_path, json.dumps(payload))
        return asset

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="hunyuan3d_2_full" if self.model_variant == "full" else "hunyuan3d_2",
            slot="asset_lifter",
            provides_scene_pose=self.model_variant == "full",
            provides_parts=False,
            handles_occlusion=False,
        )

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle:
        if depth is None:
            raise ValueError(
                "hunyuan3d_2 requires a CameraDepthBundle for 3D pose/scale alignment."
            )
        if self.repo_dir is None or not self.repo_dir.exists():
            raise RuntimeError("hunyuan3d_2 requires a bound HUNYUAN3D_DIR checkout.")
        if self.octree_resolution < 1 or self.num_inference_steps < 1:
            raise ValueError("Hunyuan3D resolution and inference steps must be positive")
        directory = (self.out_dir or Path("outputs/lifted_assets")) / anonymize_case_token(
            case.case_id
        )
        assets = {}
        has_metric_poses = bool(depth.positions_3d_by_instance)
        for entity_id in tracks.instance_ids or ["entity_0"]:
            crop = _entity_crop(case, tracks, entity_id)
            target_size = depth.sizes_3d_by_instance.get(entity_id, (0.12, 0.12, 0.12))
            asset = self._lift_crop(
                crop,
                directory,
                entity_id,
                target_size_m=target_size,
            )
            traj = depth.positions_3d_by_instance.get(entity_id)
            scene_pos = (
                traj[0][1]
                if traj
                else _lift_position(case, tracks, entity_id, depth.floor_z_m, asset.size_m)
            )
            assets[entity_id] = asset.model_copy(
                update={
                    "scene_position": scene_pos,
                    "scene_quat_wxyz": (1.0, 0.0, 0.0, 0.0),
                }
            )
        return LiftedAssetBundle(
            lifter_id=self.capability.plugin_id,
            provides_scene_pose=has_metric_poses,
            assets=assets,
        )


@dataclass
class Sam3DObjectsLifter:
    """Scene-contextual 3D lifter (provides_scene_pose=True; skips heuristic pose aligner)."""

    checkpoint_dir: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="sam3d_objects",
            slot="asset_lifter",
            provides_scene_pose=True,
            provides_parts=False,
            handles_occlusion=True,
        )

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle:
        _ = (case, tracks, depth)
        if self.checkpoint_dir is None or not self.checkpoint_dir.exists():
            raise RuntimeError(
                "sam3d_objects requires a bound SAM 3D Objects checkpoint directory."
            )
        raise NotImplementedError("GPU SAM 3D Objects lifting executes on the cluster worker node.")


# ---------------------------------------------------------------------------
# Multi-Granularity Part Decomposers (Passthrough / PartField)
# ---------------------------------------------------------------------------


@dataclass
class PassthroughPartDecomposer:
    """Maps each lifted entity (or pre-segmented parts) directly into a PartGraph."""

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="passthrough",
            slot="part_decomposer",
            provides_parts=True,
        )

    def decompose(self, assets: LiftedAssetBundle) -> MultiGranularityPartGraph:
        parts_by_entity: dict[str, list[PartGeometryNode]] = {}
        adjacency: list[tuple[str, str]] = []
        for entity_id, rec in assets.assets.items():
            if rec.pre_segmented_part_paths:
                nodes = [
                    PartGeometryNode(
                        part_id=f"{entity_id}_{name}",
                        entity_id=entity_id,
                        label=name,
                        mesh_path=mesh_path,
                        texture_path=rec.texture_path,
                        collision_mesh_paths=rec.collision_mesh_paths,
                        mean_rgba=rec.mean_rgba,
                        primitive=rec.primitive_fallback,
                        size_m=rec.size_m,
                    )
                    for name, mesh_path in sorted(rec.pre_segmented_part_paths.items())
                ]
                parts_by_entity[entity_id] = nodes
                adjacency.extend((nodes[0].part_id, node.part_id) for node in nodes[1:])
            else:
                parts_by_entity[entity_id] = [
                    PartGeometryNode(
                        part_id=f"{entity_id}_body",
                        entity_id=entity_id,
                        label=entity_id,
                        mesh_path=rec.mesh_path,
                        texture_path=rec.texture_path,
                        collision_mesh_paths=rec.collision_mesh_paths,
                        mean_rgba=rec.mean_rgba,
                        primitive=rec.primitive_fallback,
                        size_m=rec.size_m,
                    )
                ]
        return MultiGranularityPartGraph(
            decomposer_id=self.capability.plugin_id,
            parts_by_entity=parts_by_entity,
            internal_adjacency=adjacency,
        )


@dataclass
class PartFieldDecomposer:
    """Feedforward 3D feature-field multi-granularity decomposer (NVIDIA PartField)."""

    checkpoint_path: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="partfield",
            slot="part_decomposer",
            provides_parts=True,
        )

    def decompose(self, assets: LiftedAssetBundle) -> MultiGranularityPartGraph:
        _ = assets
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            raise RuntimeError("partfield requires a bound PartField checkpoint path.")
        raise NotImplementedError(
            "GPU PartField decomposition executes on the cluster worker node."
        )
