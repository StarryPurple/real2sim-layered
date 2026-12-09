"""Metric monocular 3D point-cloud, camera FOV, and trajectory estimation via MoGe-2."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

from real2sim_layered.schemas import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    MvoikCase,
    SlotCapabilitySpec,
    SupportEvidence,
    SupportState,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.tools.mvoik4d import sample_frame_indices

_TABLE_INLIER_THRESH_M = 0.015
_MIN_TABLE_INLIERS = 40
_MIN_TABLE_INLIER_RATIO = 0.25
_MIN_VERIFIED_FLOOR_CONF = 0.25
_MIN_BEST_FRAME_POINTS = 16
_SUPPORT_TABLE_CONF_MIN = 0.4
_SUPPORT_TABLE_Z_LO_M = -0.04
_SUPPORT_TABLE_Z_HI_M = 0.035
_SUPPORT_ENTITY_Z_TOL_M = 0.035
_SUPPORT_LOCAL_BG_MIN_INLIERS = 30
_SUPPORT_LOCAL_BG_Z_TOL_M = 0.035
_SUPPORT_LOCAL_BG_MAD_MAX_M = 0.015
_SUPPORT_LOCAL_BG_MIN_NZ = 0.75
_SUPPORT_LOCAL_BG_MAX_FRAMES = 3
_SUPPORT_FREE_FALL_MED_AZ_MPS2 = -5.0
_SUPPORT_FREE_FALL_SEG_AZ_MPS2 = -3.0
_SUPPORT_FREE_FALL_DROP_MIN_M = 0.04
_SUPPORT_FREE_FALL_SPAN_MIN_M = 0.01


@dataclass(frozen=True)
class _TabletopPlane:
    pitch_rad: float
    z_floor: float | None
    confidence: float
    inlier_count: int
    inlier_ratio: float
    median_residual_m: float


@dataclass(frozen=True)
class _WorldCalibration:
    z_ref: float
    z_floor: float
    depth_lo: float
    depth_hi: float
    pitch_rad: float
    cam_pos: Vec3
    fov_y_deg: float
    floor_confidence: float = 0.0
    floor_verified: bool = False
    floor_inlier_count: int = 0
    floor_inlier_ratio: float = 0.0
    floor_residual_m: float = 0.0


@dataclass
class _FrameData:
    points_cam: np.ndarray
    valid: np.ndarray
    fg: np.ndarray
    normals_cam: np.ndarray
    fov_y_deg: float
    has_real_bg: bool


def _has_real_background(rgba: np.ndarray) -> bool:
    """Detect whether alpha==0 pixels preserve real photographed room/table RGB."""
    bg = rgba[rgba[..., 3] < 16, :3]
    return bg.size >= 64 and float(bg.std()) > 5.0


def _estimate_normals_from_points(points_cam: np.ndarray) -> np.ndarray:
    """Estimate finite-difference unit surface normals in camera coords (+X right, +Y down, +Z fwd)."""
    height, width = points_cam.shape[:2]
    default = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    if height < 2 or width < 2:
        return np.broadcast_to(default, (height, width, 3)).copy()
    finite = np.asarray(np.isfinite(points_cam).all(axis=-1), dtype=bool)
    safe_pts = np.where(finite[..., None], points_cam.astype(np.float32, copy=False), 0.0)
    dp_dy = np.gradient(safe_pts, axis=0)
    dp_dx = np.gradient(safe_pts, axis=1)
    normals = np.cross(dp_dy, dp_dx)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    good = np.asarray(
        finite & np.isfinite(normals).all(axis=-1) & (norms[..., 0] > 1e-8), dtype=bool
    )
    safe_norms = np.where(good[..., None], norms, 1.0)
    unit = np.where(good[..., None], normals / safe_norms, default)
    return unit.astype(np.float32)


def _sanitize_unit_normals(normals: np.ndarray, points_cam: np.ndarray) -> np.ndarray:
    """Normalize model-predicted surface normals to finite (H, W, 3) float32 unit vectors."""
    arr = np.asarray(normals, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[1:] == points_cam.shape[:2]:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape != points_cam.shape:
        return _estimate_normals_from_points(points_cam)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    good = np.isfinite(arr).all(axis=-1) & (norms[..., 0] > 1e-8)
    if not good.any():
        return _estimate_normals_from_points(points_cam)
    default = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    safe_norms = np.where(good[..., None], norms, 1.0)
    return np.where(good[..., None], arr / safe_norms, default).astype(np.float32)


def _camera_to_world_normals(normals_cam: np.ndarray, pitch_rad: float) -> np.ndarray:
    """Rotate camera-frame unit normals into MuJoCo z-up world coordinates."""
    cos_p = math.cos(pitch_rad)
    sin_p = math.sin(pitch_rad)
    world = np.empty_like(normals_cam, dtype=np.float32)
    world[..., 0] = normals_cam[..., 0]
    world[..., 1] = -normals_cam[..., 1] * sin_p + normals_cam[..., 2] * cos_p
    world[..., 2] = -normals_cam[..., 1] * cos_p - normals_cam[..., 2] * sin_p
    norms = np.linalg.norm(world, axis=-1, keepdims=True)
    good = np.isfinite(world).all(axis=-1) & (norms[..., 0] > 1e-8)
    default = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    safe_norms = np.where(good[..., None], norms, 1.0)
    return np.where(good[..., None], world / safe_norms, default).astype(np.float32)


def _tabletop_candidate_points(
    points_cam: np.ndarray, valid: np.ndarray, fg: np.ndarray
) -> np.ndarray:
    """Collect verified non-foreground background points around/below the object footprint."""
    height, width = fg.shape
    finite = valid & np.isfinite(points_cam).all(axis=-1) & (points_cam[..., 2] > 1e-3)
    dilated_fg = np.asarray(binary_dilation(fg, iterations=2), dtype=bool)
    bg_strict = (~dilated_fg) & finite
    bg_raw = (~fg) & finite
    bg_mask = bg_strict if int(bg_strict.sum()) >= 60 else bg_raw

    if fg.any():
        ys, xs = np.nonzero(fg)
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        band = np.zeros_like(fg, dtype=bool)
        by0 = max(0, int(0.45 * y_min + 0.55 * y_max))
        by1 = min(height, y_max + max(16, int(0.32 * height)))
        bx0 = max(0, x_min - int(0.25 * width))
        bx1 = min(width, x_max + int(0.25 * width))
        band[by0:by1, bx0:bx1] = True
        mask = band & bg_mask
        if int(mask.sum()) < 60:
            mask = bg_mask
    else:
        mask = bg_mask

    pts = points_cam[mask].astype(np.float64, copy=False)
    if len(pts) > 4000:
        pts = pts[:: max(1, len(pts) // 4000)]
    return pts


def _is_horizontal_table_normal(normal: np.ndarray) -> bool:
    """Verify small roll, strong upward component (-Y_cam), and plausible downward camera pitch."""
    if abs(float(normal[0])) > 0.35 or abs(float(normal[1])) < 0.55:
        return False
    pitch = math.atan2(-float(normal[2]), -float(normal[1]))
    return -0.08 <= pitch <= math.radians(45.0)


def _refine_plane_svd(
    pts: np.ndarray, inliers: np.ndarray, inlier_thresh_m: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Iteratively refine a horizontal plane hypothesis on its inlier subset via SVD."""
    normal = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    for _ in range(2):
        inlier_pts = pts[inliers]
        if len(inlier_pts) < _MIN_TABLE_INLIERS:
            return None
        centroid = np.mean(inlier_pts, axis=0)
        _, _, vh = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
        normal = vh[-1]
        if normal[1] > 0.0:
            normal = -normal
        dists = np.abs((pts - centroid) @ normal)
        inliers = dists <= inlier_thresh_m
    if int(inliers.sum()) < _MIN_TABLE_INLIERS or not _is_horizontal_table_normal(normal):
        return None
    return normal, inliers


def _ransac_horizontal_plane(
    pts: np.ndarray, inlier_thresh_m: float = _TABLE_INLIER_THRESH_M
) -> tuple[np.ndarray, np.ndarray] | None:
    """Run deterministic RANSAC + iterative SVD plane fit restricted to near-horizontal planes."""
    if len(pts) < 60:
        return None
    rng = np.random.default_rng(0)
    triplets = rng.integers(0, len(pts), size=(180, 3))
    p0 = pts[triplets[:, 0]]
    normals = np.cross(pts[triplets[:, 1]] - p0, pts[triplets[:, 2]] - p0)
    norms = np.linalg.norm(normals, axis=1)

    best_inliers: np.ndarray | None = None
    best_count = 0
    best_med_res = float("inf")
    for k in range(len(triplets)):
        if norms[k] < 1e-7:
            continue
        n = normals[k] / norms[k]
        if n[1] > 0.0:
            n = -n
        if not _is_horizontal_table_normal(n):
            continue
        dists = np.abs((pts - p0[k]) @ n)
        inliers = dists <= inlier_thresh_m
        count = int(inliers.sum())
        if count < _MIN_TABLE_INLIERS:
            continue
        med_res = float(np.median(dists[inliers]))
        if count > best_count or (count == best_count and med_res < best_med_res):
            best_count = count
            best_med_res = med_res
            best_inliers = inliers

    if best_inliers is None:
        return None
    return _refine_plane_svd(pts, best_inliers, inlier_thresh_m)


def _estimate_tabletop_plane(
    points_cam: np.ndarray, valid: np.ndarray, fg: np.ndarray, has_real_bg: bool
) -> _TabletopPlane:
    """Estimate verified background tabletop pitch, z_floor, and confidence strictly from ~fg."""
    empty = _TabletopPlane(0.0, None, 0.0, 0, 0.0, float("inf"))
    if not has_real_bg:
        return empty
    pts = _tabletop_candidate_points(points_cam, valid, fg)
    fit = _ransac_horizontal_plane(pts, _TABLE_INLIER_THRESH_M)
    if fit is None:
        return empty
    normal, inliers = fit
    inlier_pts = pts[inliers]
    inlier_count = len(inlier_pts)
    inlier_ratio = float(inlier_count / max(1, len(pts)))
    if inlier_ratio < _MIN_TABLE_INLIER_RATIO:
        return _TabletopPlane(0.0, None, 0.0, inlier_count, inlier_ratio, float("inf"))

    pitch = float(
        np.clip(math.atan2(-float(normal[2]), -float(normal[1])), 0.0, math.radians(42.0))
    )
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    z_table_vals = -inlier_pts[:, 1] * cos_p - inlier_pts[:, 2] * sin_p
    z_floor = float(np.median(z_table_vals))
    med_resid = float(np.median(np.abs(z_table_vals - z_floor)))

    count_score = min(1.0, inlier_count / 150.0)
    frac_score = min(1.0, inlier_ratio / 0.60)
    resid_score = float(np.clip(1.0 - (med_resid / _TABLE_INLIER_THRESH_M) * 0.5, 0.2, 1.0))
    confidence = float(np.clip(count_score * frac_score * resid_score, 0.0, 1.0))
    return _TabletopPlane(pitch, z_floor, confidence, inlier_count, inlier_ratio, med_resid)


def _estimate_table_pitch_rad(
    points_cam: np.ndarray, valid: np.ndarray, fg: np.ndarray, has_real_bg: bool
) -> float:
    """Estimate downward camera pitch angle (radians) from verified tabletop background points."""
    return _estimate_tabletop_plane(points_cam, valid, fg, has_real_bg).pitch_rad


def _camera_to_world_points(
    points_cam: np.ndarray, z_ref: float, z_floor: float, pitch_rad: float = 0.0
) -> np.ndarray:
    """Map MoGe camera coords (+X right, +Y down, +Z forward) to MuJoCo z-up tabletop coords."""
    cos_p = math.cos(pitch_rad)
    sin_p = math.sin(pitch_rad)
    world = np.empty_like(points_cam, dtype=np.float32)
    world[..., 0] = points_cam[..., 0]
    world[..., 1] = -points_cam[..., 1] * sin_p + points_cam[..., 2] * cos_p - z_ref * cos_p
    world[..., 2] = -points_cam[..., 1] * cos_p - points_cam[..., 2] * sin_p - z_floor
    return world


def _ray_slide_to_y(point: Vec3, cam_pos: Vec3, target_y: float) -> tuple[Vec3, float]:
    """Slide a 3D point along its exact pinhole camera ray to match a target world Y depth."""
    dy = float(point[1]) - float(cam_pos[1])
    if abs(dy) < 1e-4:
        return point, 1.0
    lam = float(np.clip((target_y - float(cam_pos[1])) / dy, 0.55, 1.8))
    shifted = (
        float(cam_pos[0]) + lam * (float(point[0]) - float(cam_pos[0])),
        float(cam_pos[1]) + lam * (float(point[1]) - float(cam_pos[1])),
        float(cam_pos[2]) + lam * (float(point[2]) - float(cam_pos[2])),
    )
    return shifted, lam


def _smooth_trajectory(
    entries: list[tuple[int, Vec3]], cam_pos: Vec3 | None = None
) -> list[tuple[int, Vec3]]:
    """Smooth optical depth across frames while keeping every 3D center strictly on its camera ray."""
    if len(entries) < 3:
        return entries
    pts = np.asarray([p for _, p in entries], dtype=float)
    if cam_pos is None:
        smoothed = pts.copy()
        for i in range(1, len(pts) - 1):
            smoothed[i] = 0.25 * pts[i - 1] + 0.5 * pts[i] + 0.25 * pts[i + 1]
        return [
            (entries[i][0], (float(smoothed[i, 0]), float(smoothed[i, 1]), float(smoothed[i, 2])))
            for i in range(len(entries))
        ]
    smoothed_y = pts[:, 1].copy()
    for i in range(1, len(pts) - 1):
        smoothed_y[i] = 0.25 * pts[i - 1, 1] + 0.5 * pts[i, 1] + 0.25 * pts[i + 1, 1]
    result: list[tuple[int, Vec3]] = [entries[0]]
    for i in range(1, len(entries) - 1):
        slid, _ = _ray_slide_to_y(entries[i][1], cam_pos, float(smoothed_y[i]))
        result.append((entries[i][0], slid))
    result.append(entries[-1])
    return result


def _adaptive_foreground_mask(inst_mask: np.ndarray) -> np.ndarray:
    """Erode solid masks lightly to avoid mixed silhouette edges while preserving sparse wireframes."""
    ys, xs = np.nonzero(inst_mask)
    pixel_count = int(ys.size)
    if pixel_count < 25:
        return inst_mask
    bbox_area = max(1, int(ys.max() - ys.min() + 1) * int(xs.max() - xs.min() + 1))
    fill_ratio = pixel_count / bbox_area
    if fill_ratio < 0.15:
        return inst_mask
    eroded2 = np.asarray(binary_erosion(inst_mask, iterations=2), dtype=bool)
    if int(eroded2.sum()) >= max(25, int(0.35 * pixel_count)):
        return eroded2
    eroded1 = np.asarray(binary_erosion(inst_mask, iterations=1), dtype=bool)
    if int(eroded1.sum()) >= max(25, int(0.45 * pixel_count)):
        return eroded1
    return inst_mask


def _find_histogram_valley(z_vals: np.ndarray) -> tuple[float, float] | None:
    """Detect a genuine interior histogram valley separating two modes by >= max(0.08, 0.12*med)."""
    if z_vals.size < 16:
        return None
    median_depth = float(np.median(z_vals))
    min_gap = max(0.08, 0.12 * median_depth)
    z_lo, z_hi = np.percentile(z_vals, [0.5, 99.5])
    if float(z_hi - z_lo) < min_gap:
        return None
    n_bins = int(np.clip(round(math.sqrt(float(z_vals.size))), 16, 48))
    counts, edges = np.histogram(z_vals, bins=n_bins, range=(float(z_lo), float(z_hi)))
    centers = 0.5 * (edges[:-1] + edges[1:])
    padded = np.pad(counts.astype(np.float64), 1, mode="edge")
    smooth = 0.2 * padded[:-2] + 0.6 * padded[1:-1] + 0.2 * padded[2:]

    min_near = max(8, int(0.05 * z_vals.size))
    min_far = max(5, int(0.04 * z_vals.size))
    cum_counts = np.cumsum(counts)
    total = int(cum_counts[-1])
    candidates: list[tuple[float, float, float]] = []
    for v in range(1, n_bins - 1):
        i_left = int(np.argmax(smooth[:v]))
        i_right = v + 1 + int(np.argmax(smooth[v + 1 :]))
        p_left, p_right = float(smooth[i_left]), float(smooth[i_right])
        min_peak = min(p_left, p_right)
        if min_peak <= 0.0:
            continue
        gap = float(centers[i_right] - centers[i_left])
        valley_ratio = float(smooth[v] / min_peak)
        near_cnt = int(cum_counts[v])
        far_cnt = total - near_cnt
        if gap >= min_gap and valley_ratio < 0.35 and near_cnt >= min_near and far_cnt >= min_far:
            midpoint = 0.5 * (float(centers[i_left]) + float(centers[i_right]))
            candidates.append((valley_ratio, abs(float(centers[v]) - midpoint), float(centers[v])))
    if not candidates:
        return None
    best_ratio = min(c[0] for c in candidates)
    near_best = [c for c in candidates if c[0] <= best_ratio + 0.02]
    chosen = min(near_best, key=lambda c: c[1])
    return chosen[2], min_gap


def _boundary_depth_and_normal_jumps(
    z_map: np.ndarray,
    near_mask: np.ndarray,
    far_mask: np.ndarray,
    normal_map: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute depth and normal discontinuities across adjacent near/far mask boundaries."""
    jumps: list[np.ndarray] = []
    normal_diffs: list[np.ndarray] = []
    for step in (1, 2):
        if step >= z_map.shape[0] or step >= z_map.shape[1]:
            continue
        h_pair = (near_mask[:, :-step] & far_mask[:, step:]) | (
            far_mask[:, :-step] & near_mask[:, step:]
        )
        v_pair = (near_mask[:-step, :] & far_mask[step:, :]) | (
            far_mask[:-step, :] & near_mask[step:, :]
        )
        if h_pair.any():
            jumps.append(np.abs(z_map[:, step:] - z_map[:, :-step])[h_pair])
            if normal_map is not None:
                cos_h = np.sum(normal_map[:, step:] * normal_map[:, :-step], axis=-1)[h_pair]
                normal_diffs.append(1.0 - np.clip(cos_h, -1.0, 1.0))
        if v_pair.any():
            jumps.append(np.abs(z_map[step:, :] - z_map[:-step, :])[v_pair])
            if normal_map is not None:
                cos_v = np.sum(normal_map[step:, :] * normal_map[:-step, :], axis=-1)[v_pair]
                normal_diffs.append(1.0 - np.clip(cos_v, -1.0, 1.0))
        if jumps:
            break
    all_jumps = np.concatenate(jumps) if jumps else np.zeros((0,), dtype=np.float32)
    all_ndiffs = np.concatenate(normal_diffs) if normal_diffs else np.zeros((0,), dtype=np.float32)
    return all_jumps, all_ndiffs


def _has_spatial_discontinuity(
    points_cam: np.ndarray,
    near_mask: np.ndarray,
    far_mask: np.ndarray,
    min_gap: float,
    normal_map: np.ndarray | None = None,
) -> bool:
    """Confirm spatially coherent near cluster plus sharp depth/normal jump across mode boundary."""
    if int(near_mask.sum()) < 8:
        return False
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    nbr_count = cv2.filter2D(near_mask.astype(np.uint8), cv2.CV_16S, kernel)
    coherence = float((nbr_count[near_mask] >= 1).mean())
    if coherence < 0.40:
        return False

    z_map = points_cam[..., 2]
    jumps, normal_diffs = _boundary_depth_and_normal_jumps(z_map, near_mask, far_mask, normal_map)
    if jumps.size == 0:
        # No cross-cluster boundary samples (e.g. continuous slope split by an occluder):
        # treat evidence as insufficient and retain both sides.
        return False

    int_h = near_mask[:, :-1] & near_mask[:, 1:]
    int_v = near_mask[:-1, :] & near_mask[1:, :]
    int_grads: list[np.ndarray] = []
    if int_h.any():
        int_grads.append(np.abs(z_map[:, 1:] - z_map[:, :-1])[int_h])
    if int_v.any():
        int_grads.append(np.abs(z_map[1:, :] - z_map[:-1, :])[int_v])
    med_int_grad = float(np.median(np.concatenate(int_grads))) if int_grads else 0.0

    med_jump = float(np.median(jumps))
    p75_jump = float(np.percentile(jumps, 75.0))
    depth_cliff = med_jump >= max(0.04, 0.40 * min_gap) and med_jump >= max(
        0.04, 2.5 * med_int_grad
    )
    normal_cliff = (
        normal_diffs.size > 0
        and float(np.median(normal_diffs)) >= 0.25
        and p75_jump >= max(0.03, 0.25 * min_gap)
    )
    return depth_cliff or normal_cliff


def _find_bimodal_depth_threshold(
    points_cam: np.ndarray,
    base_mask: np.ndarray,
    normal_map: np.ndarray | None = None,
) -> float | None:
    """Return foreground/background split depth only when valley AND spatial discontinuity hold."""
    z_vals = points_cam[base_mask, 2]
    valley = _find_histogram_valley(z_vals)
    if valley is None:
        return None
    z_thresh, min_gap = valley
    near_mask = base_mask & (points_cam[..., 2] <= z_thresh)
    far_mask = base_mask & (points_cam[..., 2] > z_thresh)
    if _has_spatial_discontinuity(points_cam, near_mask, far_mask, min_gap, normal_map):
        return z_thresh
    return None


def _filter_foreground_depth(
    points_cam: np.ndarray,
    valid_mask: np.ndarray,
    inst_mask: np.ndarray,
    normal_map: np.ndarray | None = None,
) -> np.ndarray:
    """Filter background depth bleed via bimodal valley + discontinuity, then mild [p05, p95] trim."""
    base_mask = (
        inst_mask & valid_mask & np.isfinite(points_cam).all(axis=-1) & (points_cam[..., 2] > 1e-3)
    )
    if int(base_mask.sum()) < 12:
        return base_mask
    z_thresh = _find_bimodal_depth_threshold(points_cam, base_mask, normal_map)
    mode_mask = (
        (base_mask & (points_cam[..., 2] <= z_thresh)) if z_thresh is not None else base_mask
    )
    z_mode = points_cam[mode_mask, 2]
    if z_mode.size < 12:
        return mode_mask
    lo, hi = np.percentile(z_mode, [5.0, 95.0])
    trimmed = mode_mask & (points_cam[..., 2] >= lo) & (points_cam[..., 2] <= hi)
    return trimmed if int(trimmed.sum()) >= 5 else mode_mask


def _extract_masked_points(
    points_world: np.ndarray,
    points_cam: np.ndarray,
    valid_mask: np.ndarray,
    inst_mask: np.ndarray,
    normal_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract filtered foreground world points, foreground depth-inlier mask, and bbox mask."""
    base_mask = (
        inst_mask & valid_mask & np.isfinite(points_cam).all(axis=-1) & (points_cam[..., 2] > 1e-3)
    )
    if not base_mask.any():
        return np.zeros((0, 3), dtype=np.float32), base_mask, inst_mask
    z_thresh = _find_bimodal_depth_threshold(points_cam, base_mask, normal_map)
    mode_mask = (
        (base_mask & (points_cam[..., 2] <= z_thresh)) if z_thresh is not None else base_mask
    )
    bbox_mask = mode_mask if z_thresh is not None else inst_mask

    core_mask = _adaptive_foreground_mask(mode_mask) & mode_mask
    inlier_mask = _filter_foreground_depth(points_cam, valid_mask, core_mask, normal_map)
    pts = points_world[inlier_mask]
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32), inlier_mask, bbox_mask
    finite = np.isfinite(pts).all(axis=1)
    return pts[finite].astype(np.float32, copy=False), inlier_mask, bbox_mask


def _robust_extents(pts: np.ndarray) -> Vec3:
    if len(pts) < 5:
        return (0.08, 0.08, 0.08)
    lo = np.percentile(pts, 4.0, axis=0)
    hi = np.percentile(pts, 96.0, axis=0)
    span = np.clip(hi - lo, 0.025, 0.55)
    # Single-view depth only sees the front face; ensure thickness along viewing ray Y_w is plausible.
    min_depth = max(0.025, min(float(span[0]), float(span[2])) * 0.65)
    span[1] = max(float(span[1]), min_depth)
    return (float(span[0]), float(span[1]), float(span[2]))


def _mask_bbox_3d(
    mask: np.ndarray,
    z_cam: float,
    fov_y_deg: float,
    calib: _WorldCalibration,
    pc_y_span: float,
) -> tuple[Vec3, Vec3] | None:
    """Back-project 2D mask bbox strictly onto the calibrated pinhole camera ray."""
    ys, xs = np.nonzero(mask)
    if ys.size < 5 or not math.isfinite(z_cam) or z_cam <= 1e-3:
        return None
    height, width = mask.shape
    fy_px = height / max(1e-6, 2.0 * math.tan(math.radians(fov_y_deg) * 0.5))
    x0, x1 = float(xs.min()), float(xs.max() + 1)
    y0, y1 = float(ys.min()), float(ys.max() + 1)
    cx_cam = ((x0 + x1) * 0.5 - width * 0.5) * z_cam / fy_px
    cy_cam = ((y0 + y1) * 0.5 - height * 0.5) * z_cam / fy_px
    w_m = float(np.clip((x1 - x0) * z_cam / fy_px, 0.02, 0.55))
    h_m = float(np.clip((y1 - y0) * z_cam / fy_px, 0.02, 0.55))
    # Single-view depth sees only the front face; grant full 3D thickness so mesh scaling matches (w, h).
    d_m = float(np.clip(max(pc_y_span * 1.8, max(w_m, h_m)), 0.025, 0.55))
    pt_cam = np.array([[[cx_cam, cy_cam, z_cam]]], dtype=np.float32)
    pt_w = _camera_to_world_points(pt_cam, calib.z_ref, calib.z_floor, calib.pitch_rad)[0, 0]
    center: Vec3 = (float(pt_w[0]), float(pt_w[1]), float(pt_w[2]))
    return center, (w_m, d_m, h_m)


def _tabletop_support_evidence(
    valid_traj: list[tuple[int, Vec3]],
    extents: Vec3,
    calib: _WorldCalibration,
) -> SupportEvidence | None:
    if not calib.floor_verified or calib.floor_confidence < _SUPPORT_TABLE_CONF_MIN:
        return None
    half_z = 0.5 * float(extents[2])
    supported = sum(
        1
        for _, pos in valid_traj
        if _SUPPORT_TABLE_Z_LO_M <= (pos[2] - half_z) <= _SUPPORT_TABLE_Z_HI_M
    )
    if supported * 2 < len(valid_traj):
        return None
    return SupportEvidence(
        state=SupportState.OBSERVED,
        source="tabletop_plane",
        confidence=float(np.clip(calib.floor_confidence, 0.0, 1.0)),
        surface_z_m=0.0,
    )


def _entity_pair_support_stats(
    valid_traj: list[tuple[int, Vec3]],
    extents: Vec3,
    other_traj: list[tuple[int, Vec3]],
    other_extents: Vec3,
) -> tuple[float, float, float] | None:
    other_by_frame = {
        fidx: pos for fidx, pos in other_traj if all(math.isfinite(val) for val in pos)
    }
    if not other_by_frame:
        return None
    hx, hy, hz = 0.5 * float(extents[0]), 0.5 * float(extents[1]), 0.5 * float(extents[2])
    ohx, ohy, ohz = (
        0.5 * float(other_extents[0]),
        0.5 * float(other_extents[1]),
        0.5 * float(other_extents[2]),
    )
    common = 0
    matched_tops: list[float] = []
    matched_gaps: list[float] = []
    for fidx, pos in valid_traj:
        o_pos = other_by_frame.get(fidx)
        if o_pos is None:
            continue
        common += 1
        z_bottom = pos[2] - hz
        o_top = o_pos[2] + ohz
        gap = abs(o_top - z_bottom)
        xy_overlap = (
            o_pos[0] + ohx >= pos[0] - hx
            and pos[0] + hx >= o_pos[0] - ohx
            and o_pos[1] + ohy >= pos[1] - hy
            and pos[1] + hy >= o_pos[1] - ohy
        )
        if o_pos[2] < pos[2] and gap <= _SUPPORT_ENTITY_Z_TOL_M and xy_overlap:
            matched_tops.append(o_top)
            matched_gaps.append(gap)
    if common == 0 or len(matched_tops) * 2 < common:
        return None
    return (
        len(matched_tops) / common,
        float(np.median(matched_gaps)),
        float(np.median(matched_tops)),
    )


def _tracked_entity_support_evidence(
    eid: str,
    valid_traj: list[tuple[int, Vec3]],
    extents: Vec3,
    all_trajs: Mapping[str, list[tuple[int, Vec3]]],
    all_extents: Mapping[str, Vec3],
) -> SupportEvidence | None:
    best: tuple[float, float, str, float] | None = None
    for other_id, other_traj in all_trajs.items():
        if other_id == eid or not other_traj or other_id not in all_extents:
            continue
        stats = _entity_pair_support_stats(valid_traj, extents, other_traj, all_extents[other_id])
        if stats is None:
            continue
        ratio, med_gap, med_top = stats
        candidate = (ratio, -med_gap, other_id, med_top)
        if best is None or (candidate[0], candidate[1], other_id < best[2]) > (
            best[0],
            best[1],
            False,
        ):
            best = candidate
    if best is None:
        return None
    return SupportEvidence(
        state=SupportState.OBSERVED,
        source="tracked_entity_support",
        confidence=0.8,
        supporting_entity_id=best[2],
        surface_z_m=best[3],
    )


def _local_bg_neighborhood_z(
    fr: _FrameData,
    pos: Vec3,
    extents: Vec3,
    calib: _WorldCalibration,
) -> np.ndarray | None:
    if not fr.has_real_bg:
        return None
    height, width = fr.fg.shape
    step = max(1, math.isqrt((height * width) // 70_000))
    pts_view = fr.points_cam[::step, ::step]
    norm_view = fr.normals_cam[::step, ::step]
    bg_x = (~fr.fg[::step, ::step]) & fr.valid[::step, ::step]
    radius = max(float(extents[0]), float(extents[1])) * 0.75 + 0.03
    x_mask = bg_x & (np.abs(pts_view[..., 0] - float(pos[0])) <= radius)
    ys, xs = np.nonzero(x_mask)
    if ys.size < _SUPPORT_LOCAL_BG_MIN_INLIERS:
        return None

    pts_cand = pts_view[ys, xs]
    cos_p = math.cos(calib.pitch_rad)
    sin_p = math.sin(calib.pitch_rad)
    wy = -pts_cand[:, 1] * sin_p + pts_cand[:, 2] * cos_p - calib.z_ref * cos_p
    dx = pts_cand[:, 0] - float(pos[0])
    dy = wy - float(pos[1])
    in_xy = (dx * dx + dy * dy) <= (radius * radius)
    if int(in_xy.sum()) < _SUPPORT_LOCAL_BG_MIN_INLIERS:
        return None

    pts_xy = pts_cand[in_xy]
    norms_xy = norm_view[ys[in_xy], xs[in_xy]]
    finite = (
        np.isfinite(pts_xy).all(axis=1) & (pts_xy[:, 2] > 1e-3) & np.isfinite(norms_xy).all(axis=1)
    )
    if int(finite.sum()) < _SUPPORT_LOCAL_BG_MIN_INLIERS:
        return None
    pts_xy = pts_xy[finite]
    norms_xy = norms_xy[finite]

    n_sq = np.sum(norms_xy * norms_xy, axis=1)
    world_nz = -norms_xy[:, 1] * cos_p - norms_xy[:, 2] * sin_p
    upward = (n_sq > 1e-16) & ((world_nz * world_nz) >= (_SUPPORT_LOCAL_BG_MIN_NZ**2) * n_sq)
    if int(upward.sum()) < _SUPPORT_LOCAL_BG_MIN_INLIERS:
        return None
    pts_up = pts_xy[upward]
    return -pts_up[:, 1] * cos_p - pts_up[:, 2] * sin_p - calib.z_floor


def _query_local_bg_plane(
    fr: _FrameData,
    pos: Vec3,
    extents: Vec3,
    calib: _WorldCalibration,
) -> tuple[float, int, float] | None:
    z_nbr = _local_bg_neighborhood_z(fr, pos, extents, calib)
    if z_nbr is None:
        return None
    z_bottom = float(pos[2]) - 0.5 * float(extents[2])
    subsets = [z_nbr]
    if z_bottom > _SUPPORT_TABLE_Z_HI_M and calib.floor_verified:
        z_elev = z_nbr[z_nbr > 0.025]
        if z_elev.size >= _SUPPORT_LOCAL_BG_MIN_INLIERS:
            subsets.append(z_elev)
    for z_vals in subsets:
        local_z = float(np.median(z_vals))
        mad = float(np.median(np.abs(z_vals - local_z)))
        if (
            abs(local_z - z_bottom) <= _SUPPORT_LOCAL_BG_Z_TOL_M
            and mad <= _SUPPORT_LOCAL_BG_MAD_MAX_M
        ):
            return local_z, int(z_vals.size), mad
    return None


def _local_background_support_evidence(
    valid_traj: list[tuple[int, Vec3]],
    extents: Vec3,
    frames: Mapping[int, _FrameData],
    calib: _WorldCalibration,
) -> SupportEvidence | None:
    real_bg_entries = [
        (fidx, pos) for fidx, pos in valid_traj if fidx in frames and frames[fidx].has_real_bg
    ]
    if not real_bg_entries:
        return None
    if len(real_bg_entries) <= _SUPPORT_LOCAL_BG_MAX_FRAMES:
        sampled = real_bg_entries
    else:
        sampled = [
            real_bg_entries[0],
            real_bg_entries[len(real_bg_entries) // 2],
            real_bg_entries[-1],
        ]

    matches: list[tuple[float, int, float]] = []
    for fidx, pos in sampled:
        hit = _query_local_bg_plane(frames[fidx], pos, extents, calib)
        if hit is not None:
            matches.append(hit)
    if not matches or len(matches) * 2 < len(sampled):
        return None

    med_z = float(np.median([m[0] for m in matches]))
    med_count = float(np.median([m[1] for m in matches]))
    med_mad = float(np.median([m[2] for m in matches]))
    count_term = min(1.0, med_count / 120.0)
    resid_term = float(np.clip(1.0 - med_mad / _SUPPORT_LOCAL_BG_MAD_MAX_M, 0.0, 1.0))
    frame_term = float(len(matches)) / float(len(sampled))
    confidence = float(
        np.clip(0.50 + 0.20 * count_term + 0.15 * resid_term + 0.10 * frame_term, 0.50, 0.95)
    )
    return SupportEvidence(
        state=SupportState.OBSERVED,
        source="local_background_surface",
        confidence=confidence,
        surface_z_m=med_z,
        notes=f"inliers={round(med_count)},mad={med_mad:.4f}m",
    )


def _sustained_downward_fall_accel(
    zs: np.ndarray,
    z_bottoms: np.ndarray,
    velocities: np.ndarray,
    accels: np.ndarray,
) -> float | None:
    n = int(zs.size)
    idx = 0
    best_az: float | None = None
    while idx < n - 1:
        if zs[idx + 1] >= zs[idx]:
            idx += 1
            continue
        start = idx
        while idx < n - 1 and zs[idx + 1] < zs[idx]:
            idx += 1
        end = idx
        sub_ends = [end]
        if end - start >= 3 and z_bottoms[end] <= _SUPPORT_TABLE_Z_HI_M:
            sub_ends.append(end - 1)
        for cand_end in sub_ends:
            if (
                cand_end - start < 2
                or float(zs[cand_end] - zs[start]) > -_SUPPORT_FREE_FALL_DROP_MIN_M
                or not bool(np.any(z_bottoms[start : cand_end + 1] > _SUPPORT_TABLE_Z_HI_M))
            ):
                continue
            seg_med_az = float(np.median(accels[start : cand_end - 1]))
            if seg_med_az <= _SUPPORT_FREE_FALL_SEG_AZ_MPS2 and float(
                velocities[cand_end - 1]
            ) < float(velocities[start]):
                best_az = seg_med_az if best_az is None else min(best_az, seg_med_az)
    return best_az


def _free_fall_support_evidence(
    valid_traj: list[tuple[int, Vec3]],
    extents: Vec3,
    fps: float,
) -> SupportEvidence | None:
    ordered = sorted(
        {fidx: pos for fidx, pos in valid_traj}.items(),
        key=lambda item: item[0],
    )
    if len(ordered) < 3 or fps <= 0.0:
        return None
    half_z = 0.5 * float(extents[2])
    times = np.asarray([fidx / fps for fidx, _ in ordered], dtype=np.float64)
    zs = np.asarray([pos[2] for _, pos in ordered], dtype=np.float64)
    z_bottoms = zs - half_z
    if not bool(np.any(z_bottoms > _SUPPORT_TABLE_Z_HI_M)):
        return None
    dt = np.diff(times)
    if bool(np.any(dt <= 0.0)):
        return None
    velocities = np.diff(zs) / dt
    accels = np.diff(velocities) / ((times[2:] - times[:-2]) * 0.5)
    median_az = float(np.median(accels))
    z_span = float(np.max(zs) - np.min(zs))
    if median_az <= _SUPPORT_FREE_FALL_MED_AZ_MPS2 and z_span >= _SUPPORT_FREE_FALL_SPAN_MIN_M:
        return SupportEvidence(
            state=SupportState.DISPROVED,
            source="observed_free_fall",
            confidence=0.85,
            notes=f"median_az={median_az:.2f}mps2",
        )
    seg_az = _sustained_downward_fall_accel(zs, z_bottoms, velocities, accels)
    if seg_az is None and (
        float(zs[-1] - zs[0]) <= -_SUPPORT_FREE_FALL_DROP_MIN_M
        and median_az <= _SUPPORT_FREE_FALL_SEG_AZ_MPS2
        and float(velocities[-1]) < float(velocities[0])
    ):
        seg_az = median_az
    if seg_az is not None:
        return SupportEvidence(
            state=SupportState.DISPROVED,
            source="observed_free_fall",
            confidence=0.85,
            notes=f"sustained_fall_az={seg_az:.2f}mps2",
        )
    return None


def _estimate_instance_support_evidence(
    eid: str,
    traj: list[tuple[int, Vec3]],
    extents: Vec3,
    all_trajs: Mapping[str, list[tuple[int, Vec3]]],
    all_extents: Mapping[str, Vec3],
    frames: Mapping[int, _FrameData],
    calib: _WorldCalibration,
    fps: float = 10.0,
) -> SupportEvidence:
    """Extract observation-backed tri-state support evidence without modifying 3D trajectories."""
    valid_traj = [(fidx, pos) for fidx, pos in traj if all(math.isfinite(val) for val in pos)]
    if not valid_traj:
        return SupportEvidence(
            state=SupportState.UNKNOWN,
            source="unobserved_support_region",
            confidence=0.0,
            notes="no_3d_observations",
        )

    free_fall = _free_fall_support_evidence(valid_traj, extents, fps)
    if free_fall is not None:
        return free_fall

    tabletop = _tabletop_support_evidence(valid_traj, extents, calib)
    if tabletop is not None:
        return tabletop

    entity_sup = _tracked_entity_support_evidence(eid, valid_traj, extents, all_trajs, all_extents)
    if entity_sup is not None:
        return entity_sup

    local_bg = _local_background_support_evidence(valid_traj, extents, frames, calib)
    if local_bg is not None:
        return local_bg

    has_bg = any(frames[fidx].has_real_bg for fidx, _ in valid_traj if fidx in frames)
    med_z_bottom = float(np.median([pos[2] - 0.5 * float(extents[2]) for _, pos in valid_traj]))
    note = (
        "no_real_background_observation"
        if not has_bg
        else f"elevated_z_bottom={med_z_bottom:.3f}m_unobserved_support"
    )
    return SupportEvidence(
        state=SupportState.UNKNOWN,
        source="unobserved_support_region",
        confidence=0.0,
        notes=note,
    )


@dataclass
class MoGe2DepthEstimator:
    """Metric 3D point-cloud, intrinsics, floor-plane, and trajectory estimator using MoGe-2."""

    model_id: str = "Ruicheng/moge-2-vitl-normal"
    device: str = "cuda:0"
    pointcloud_out_dir: Path | None = None
    maps_out_dir: Path | None = None
    _model: Any = field(default=None, init=False, repr=False)

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="moge2_metric",
            slot="depth_camera",
            metric_scale=True,
        )

    def _resolve_maps_out_dir(self) -> Path | None:
        if self.maps_out_dir is not None:
            return self.maps_out_dir
        if self.pointcloud_out_dir is not None:
            return self.pointcloud_out_dir.parent / "depth_maps"
        return None

    def _load_model(self) -> Any:
        if self._model is None:
            moge_cls = importlib.import_module("moge.model.v2").MoGeModel
            self._model = moge_cls.from_pretrained(self.model_id).to(self.device)
            self._model.eval()
        return self._model

    def _infer_frame(self, rgba_path: Path) -> _FrameData:
        import torch

        with Image.open(rgba_path) as img:
            rgba = np.asarray(img.convert("RGBA"))
        fg = rgba[..., 3] >= 100
        has_real_bg = _has_real_background(rgba)
        rgb = rgba[..., :3].astype(np.float32) / 255.0
        if has_real_bg:
            # Feed the complete natural photograph (tabletop, room, hands) for metric depth stability.
            comp = rgb
        else:
            alpha = rgba[..., 3:4].astype(np.float32) / 255.0
            comp = rgb * alpha + 0.92 * (1.0 - alpha)
        tensor = torch.from_numpy(comp.transpose(2, 0, 1)).to(self.device, dtype=torch.float32)
        model = self._load_model()
        with torch.no_grad():
            output = model.infer(tensor)
        points = output["points"].detach().cpu().float().numpy()  # (H, W, 3)
        valid = output["mask"].detach().cpu().numpy().astype(bool)
        intrinsics = output["intrinsics"].detach().cpu().float().numpy()  # (3, 3) normalized
        fy = (
            float(intrinsics[1, 1])
            if intrinsics.shape == (3, 3) and intrinsics[1, 1] > 1e-4
            else 1.09
        )
        fov_y_deg = float(np.clip(2.0 * math.degrees(math.atan(0.5 / fy)), 20.0, 95.0))
        normal_raw = output.get("normal") if isinstance(output, dict) else None
        normals_cam = (
            _sanitize_unit_normals(normal_raw.detach().cpu().float().numpy(), points)
            if normal_raw is not None
            else _estimate_normals_from_points(points)
        )
        return _FrameData(
            points_cam=points,
            valid=valid,
            fg=fg,
            normals_cam=normals_cam,
            fov_y_deg=fov_y_deg,
            has_real_bg=has_real_bg,
        )

    @staticmethod
    def _anchor_and_scale_points(
        indices: list[int],
        idx0: int,
        m0: np.ndarray,
        frames: dict[int, _FrameData],
    ) -> float:
        fr0 = frames[idx0]
        clean_m0 = _filter_foreground_depth(fr0.points_cam, fr0.valid, fr0.fg, fr0.normals_cam)
        scale_mask = clean_m0 if int(clean_m0.sum()) >= 12 else m0
        z_ref_0 = float(np.median(fr0.points_cam[scale_mask, 2]))
        if not math.isfinite(z_ref_0) or z_ref_0 <= 1e-3:
            z_ref_0 = 0.85
        for idx in indices:
            if idx == idx0:
                continue
            fr = frames[idx]
            mi = fr.fg & fr.valid & np.isfinite(fr.points_cam).all(axis=-1)
            if mi.any():
                z_med_i = float(np.median(fr.points_cam[mi, 2]))
                if math.isfinite(z_med_i) and z_med_i > 1e-3:
                    fr.points_cam = fr.points_cam * float(np.clip(z_ref_0 / z_med_i, 0.72, 1.40))
        fg0_pts = fr0.points_cam[scale_mask]
        span_0 = float(
            np.max(np.percentile(fg0_pts, 96.0, axis=0) - np.percentile(fg0_pts, 4.0, axis=0))
        )
        scene_scale = (
            0.34 / span_0 if span_0 > 0.65 else (0.16 / max(span_0, 1e-3) if span_0 < 0.06 else 1.0)
        )
        if z_ref_0 * scene_scale > 2.6:
            scene_scale = 1.6 / z_ref_0
        if abs(scene_scale - 1.0) > 1e-4:
            for idx in indices:
                frames[idx].points_cam = frames[idx].points_cam * scene_scale
            z_ref_0 *= scene_scale
        return z_ref_0

    def _select_tabletop_plane(
        self, indices: list[int], idx0: int, frames: dict[int, _FrameData], has_real_bg: bool
    ) -> _TabletopPlane:
        """Fit tabletop plane on anchor frame first, probing other frames if anchor lacks inliers."""
        if not has_real_bg:
            return _TabletopPlane(0.0, None, 0.0, 0, 0.0, float("inf"))
        order = [idx0, *(idx for idx in indices if idx != idx0)]
        best = _TabletopPlane(0.0, None, 0.0, 0, 0.0, float("inf"))
        for idx in order:
            fr = frames[idx]
            plane = _estimate_tabletop_plane(fr.points_cam, fr.valid, fr.fg, fr.has_real_bg)
            if plane.confidence > best.confidence:
                best = plane
            if plane.z_floor is not None and plane.confidence >= 0.50:
                return plane
        return best

    def _calibrate_world_frame(
        self,
        indices: list[int],
        frames: dict[int, _FrameData],
        has_real_bg: bool,
        fov_y_deg: float,
    ) -> _WorldCalibration:
        """Anchor cross-frame depth, normalize tabletop scale, and fit verified tabletop plane."""
        anchor = next(
            (
                (idx, m)
                for idx in indices
                if (
                    m := frames[idx].fg
                    & frames[idx].valid
                    & np.isfinite(frames[idx].points_cam).all(axis=-1)
                ).any()
            ),
            None,
        )
        if anchor is None:
            return _WorldCalibration(0.85, -0.10, 0.5, 1.2, 0.0, (0.0, -0.85, 0.10), fov_y_deg)
        idx0, m0 = anchor
        z_ref_0 = self._anchor_and_scale_points(indices, idx0, m0, frames)
        plane = self._select_tabletop_plane(indices, idx0, frames, has_real_bg)

        all_z_cam = [
            frames[idx].points_cam[m, 2]
            for idx in indices
            if (
                m := frames[idx].fg
                & frames[idx].valid
                & np.isfinite(frames[idx].points_cam).all(axis=-1)
            ).any()
        ]
        z_cat = np.concatenate(all_z_cam)

        if plane.z_floor is not None and plane.confidence >= _MIN_VERIFIED_FLOOR_CONF:
            pitch_rad = plane.pitch_rad
            z_floor = plane.z_floor
            floor_confidence = plane.confidence
            floor_verified = True
            floor_residual = plane.median_residual_m
        else:
            # No verified tabletop plane: fall back to filtered foreground base with low confidence.
            pitch_rad = 0.0
            fr0 = frames[idx0]
            fg_clean = _filter_foreground_depth(fr0.points_cam, fr0.valid, fr0.fg, fr0.normals_cam)
            pts0 = fr0.points_cam[fg_clean if fg_clean.any() else m0]
            z_floor = float(np.percentile(-pts0[:, 1], 5.0))
            floor_confidence = min(0.15, plane.confidence) if has_real_bg else 0.0
            floor_verified = False
            floor_residual = 0.0

        cos_p = math.cos(pitch_rad)
        return _WorldCalibration(
            z_ref=z_ref_0,
            z_floor=z_floor,
            depth_lo=float(np.percentile(z_cat, 5.0)),
            depth_hi=float(np.percentile(z_cat, 95.0)),
            pitch_rad=pitch_rad,
            cam_pos=(0.0, -z_ref_0 * cos_p, float(-z_floor)),
            fov_y_deg=fov_y_deg,
            floor_confidence=floor_confidence,
            floor_verified=floor_verified,
            floor_inlier_count=plane.inlier_count,
            floor_inlier_ratio=plane.inlier_ratio,
            floor_residual_m=floor_residual,
        )

    def _save_frame_maps(
        self,
        indices: list[int],
        frames: dict[int, _FrameData],
        calib: _WorldCalibration,
    ) -> tuple[dict[int, Path], dict[int, Path]]:
        """Persist calibrated per-frame float32 depth maps and world-frame unit normal maps."""
        out_dir = self._resolve_maps_out_dir()
        if out_dir is None:
            return {}, {}
        out_dir.mkdir(parents=True, exist_ok=True)
        depth_paths: dict[int, Path] = {}
        normal_paths: dict[int, Path] = {}
        for idx in indices:
            fr = frames[idx]
            z_raw = fr.points_cam[..., 2]
            depth_finite = np.where(
                fr.valid & np.isfinite(z_raw) & (z_raw > 0.0), z_raw, 0.0
            ).astype(np.float32)
            normals_world = _camera_to_world_normals(fr.normals_cam, calib.pitch_rad)
            depth_path = out_dir / f"depth_{idx:05d}.npy"
            normal_path = out_dir / f"normal_{idx:05d}.npy"
            np.save(depth_path, depth_finite)
            np.save(normal_path, normals_world)
            depth_paths[idx] = depth_path
            normal_paths[idx] = normal_path
        return depth_paths, normal_paths

    def _load_instance_mask(
        self,
        mpath: Path | None,
        shape: tuple[int, int],
        fallback: np.ndarray,
        *,
        visible: float = 1.0,
        allow_fallback: bool = True,
    ) -> np.ndarray:
        """Load per-instance mask, returning an empty mask (never union fg) on occluded frames."""
        if visible <= 0.0:
            return np.zeros(shape, dtype=bool)
        if mpath is not None and mpath.is_file():
            with Image.open(mpath) as mimg:
                m_arr = np.asarray(mimg.convert("L")) >= 128
            if m_arr.shape != shape:
                m_arr = (
                    cv2.resize(
                        m_arr.astype(np.uint8),
                        (shape[1], shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
            return m_arr
        if not allow_fallback:
            return np.zeros(shape, dtype=bool)
        return fallback

    @staticmethod
    def _stabilize_optical_depth(
        pos: Vec3, last_good_y: float | None, ratio: float, cam_pos: Vec3
    ) -> tuple[Vec3, float]:
        """Stabilize frame-to-frame optical depth strictly along the calibrated pinhole camera ray."""
        if last_good_y is None:
            return pos, pos[1]
        if ratio < 0.45:
            slid, _ = _ray_slide_to_y(pos, cam_pos, last_good_y)
            return slid, last_good_y
        if abs(pos[1] - last_good_y) > 0.055:
            clamped_y = last_good_y + float(np.clip(pos[1] - last_good_y, -0.055, 0.055))
            slid, _ = _ray_slide_to_y(pos, cam_pos, clamped_y)
            return slid, slid[1]
        return pos, pos[1]

    def _extract_instance_3d(
        self,
        eid: str,
        indices: list[int],
        tracks: InstanceTrackBundle,
        frames: dict[int, _FrameData],
        calib: _WorldCalibration,
    ) -> tuple[list[tuple[int, Vec3]], Vec3, Path | None]:
        mask_map = tracks.mask_paths_by_instance.get(eid, {})
        has_explicit_masks = bool(mask_map)
        best_frame = tracks.best_frame_by_instance.get(eid, indices[0])
        area_ratios = tracks.area_ratio_by_instance.get(eid, [])
        ratio_by_frame = {
            fidx: area_ratios[k]
            for k, fidx in enumerate(tracks.frame_indices)
            if k < len(area_ratios)
        }
        vis_list = tracks.visibility_by_instance.get(eid, [])
        vis_by_frame = {
            fidx: vis_list[k] for k, fidx in enumerate(tracks.frame_indices) if k < len(vis_list)
        }

        traj: list[tuple[int, Vec3]] = []
        designated_best_pts: np.ndarray | None = None
        designated_best_extents: Vec3 | None = None
        fallback_best_pts = np.zeros((0, 3), dtype=np.float32)
        fallback_best_extents: Vec3 | None = None
        last_good_y: float | None = None

        for idx in indices:
            fr = frames[idx]
            pts_world = _camera_to_world_points(
                fr.points_cam, calib.z_ref, calib.z_floor, calib.pitch_rad
            )
            m_arr = self._load_instance_mask(
                mask_map.get(idx),
                (pts_world.shape[0], pts_world.shape[1]),
                fr.fg,
                visible=vis_by_frame.get(idx, 1.0),
                allow_fallback=not has_explicit_masks,
            )
            if not m_arr.any():
                continue
            inst_pts, inlier_mask, bbox_mask = _extract_masked_points(
                pts_world, fr.points_cam, fr.valid, m_arr, fr.normals_cam
            )
            if len(inst_pts) < 5:
                continue
            z_cam_pts = fr.points_cam[inlier_mask, 2]
            z_cam_med = float(np.median(z_cam_pts)) if z_cam_pts.size >= 5 else calib.z_ref
            pc_y_span = float(
                np.percentile(inst_pts[:, 1], 95.0) - np.percentile(inst_pts[:, 1], 5.0)
            )
            bbox_3d = _mask_bbox_3d(bbox_mask, z_cam_med, calib.fov_y_deg, calib, pc_y_span)
            if bbox_3d is not None:
                pos, extents = bbox_3d
            else:
                med = np.median(inst_pts, axis=0)
                pos = (float(med[0]), float(med[1]), float(med[2]))
                extents = _robust_extents(inst_pts)
            pos, last_good_y = self._stabilize_optical_depth(
                pos, last_good_y, ratio_by_frame.get(idx, 1.0), calib.cam_pos
            )
            traj.append((idx, pos))
            if idx == best_frame:
                designated_best_pts = inst_pts
                designated_best_extents = extents
            if len(inst_pts) > len(fallback_best_pts):
                fallback_best_pts = inst_pts
                fallback_best_extents = extents

        if designated_best_pts is not None and len(designated_best_pts) >= _MIN_BEST_FRAME_POINTS:
            best_pts = designated_best_pts
            best_extents = designated_best_extents
        else:
            best_pts = fallback_best_pts
            best_extents = fallback_best_extents

        pc_path = self._save_instance_pointcloud(eid, best_pts)
        smoothed = _smooth_trajectory(traj, cam_pos=calib.cam_pos)
        return smoothed, best_extents or _robust_extents(best_pts), pc_path

    def _save_instance_pointcloud(self, eid: str, best_pts: np.ndarray) -> Path | None:
        if self.pointcloud_out_dir is None or len(best_pts) < _MIN_BEST_FRAME_POINTS:
            return None
        self.pointcloud_out_dir.mkdir(parents=True, exist_ok=True)
        centered = best_pts - np.median(best_pts, axis=0, keepdims=True)
        if len(centered) > 2048:
            centered = centered[:: max(1, len(centered) // 2048)][:2048]
        pc_path = self.pointcloud_out_dir / f"{eid}_pc.npy"
        np.save(pc_path, centered.astype(np.float32))
        return pc_path

    def estimate(
        self,
        case: MvoikCase,
        *,
        cutoff_frame: int | None = None,
        tracks: InstanceTrackBundle | None = None,
    ) -> CameraDepthBundle:
        """Estimate metric world coordinates, calibrated input camera, and per-instance 3D tracks."""
        visible = (
            case.input_frames[:cutoff_frame] if cutoff_frame is not None else case.input_frames
        )
        if not visible:
            raise ValueError("MvoikCase has no visible input frames within cutoff_frame.")
        indices = (
            list(tracks.frame_indices)
            if tracks is not None and tracks.frame_indices
            else sample_frame_indices(len(visible), max_frames=8)
        )
        indices = [idx for idx in indices if 0 <= idx < len(visible)] or [0]

        frames: dict[int, _FrameData] = {}
        fovs: list[float] = []
        has_real_bg = False
        for idx in indices:
            fr = self._infer_frame(visible[idx])
            frames[idx] = fr
            fovs.append(fr.fov_y_deg)
            has_real_bg = has_real_bg or fr.has_real_bg

        fov_med = float(np.median(fovs))
        calib = self._calibrate_world_frame(indices, frames, has_real_bg, fov_med)
        depth_map_paths, normal_map_paths = self._save_frame_maps(indices, frames, calib)

        cam_target = (0.0, 0.0, calib.cam_pos[2] - calib.z_ref * math.sin(calib.pitch_rad))
        width = min(640, case.width)
        height = max(32, round(case.height * (width / max(1, case.width))))
        camera = CameraSpec(
            name="input",
            position=calib.cam_pos,
            target=cam_target,
            up=(0.0, 0.0, 1.0),
            fov_deg=fov_med,
            width=width,
            height=height,
        )

        positions_by_inst: dict[str, list[tuple[int, Vec3]]] = {}
        sizes_by_inst: dict[str, Vec3] = {}
        pc_paths_by_inst: dict[str, Path] = {}
        support_evidence_by_inst: dict[str, SupportEvidence] = {}
        if tracks is not None and tracks.instance_ids:
            for eid in tracks.instance_ids:
                traj, extents, pc_path = self._extract_instance_3d(
                    eid, indices, tracks, frames, calib
                )
                if traj:
                    positions_by_inst[eid] = traj
                sizes_by_inst[eid] = extents
                if pc_path is not None:
                    pc_paths_by_inst[eid] = pc_path
            for eid in tracks.instance_ids:
                support_evidence_by_inst[eid] = _estimate_instance_support_evidence(
                    eid,
                    positions_by_inst.get(eid, []),
                    sizes_by_inst[eid],
                    positions_by_inst,
                    sizes_by_inst,
                    frames,
                    calib,
                    fps=case.fps,
                )

        return CameraDepthBundle(
            estimator_id=self.capability.plugin_id,
            metric_scale=True,
            floor_z_m=0.0,
            floor_normal=(0.0, 0.0, 1.0),
            floor_confidence=calib.floor_confidence,
            camera=camera,
            depth_stats_m={
                "foreground_z_cam_p05_p95": (calib.depth_lo, calib.depth_hi),
                "camera_pitch_deg": (
                    math.degrees(calib.pitch_rad),
                    math.degrees(calib.pitch_rad),
                ),
                "tabletop_verified_and_confidence": (
                    1.0 if calib.floor_verified else 0.0,
                    calib.floor_confidence,
                ),
                "tabletop_inlier_count_and_ratio": (
                    float(calib.floor_inlier_count),
                    calib.floor_inlier_ratio,
                ),
                "tabletop_z_floor_and_residual_m": (calib.z_floor, calib.floor_residual_m),
            },
            positions_3d_by_instance=positions_by_inst,
            sizes_3d_by_instance=cast(dict[str, Vec3], sizes_by_inst),
            pointcloud_paths_by_instance=pc_paths_by_inst,
            depth_map_paths_by_frame=depth_map_paths,
            normal_map_paths_by_frame=normal_map_paths,
            support_evidence_by_instance=support_evidence_by_inst,
        )
