"""Post-inference frame-0-locked held-out camera calibration (zero inference leakage)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

from real2sim_layered.eval.metrics import compute_frame_visual_metrics
from real2sim_layered.schemas import CameraSpec

_ALPHA_THRESHOLD = 0.5
_MIN_ELEVATION_RAD = -math.radians(80.0)
_MAX_ELEVATION_RAD = math.radians(80.0)
_MIN_RADIUS_SCALE = 0.35
_MAX_RADIUS_SCALE = 3.0
_MIN_FOV_SCALE = 0.4
_MAX_FOV_SCALE = 2.2
_MIN_FOV_DEG = 8.0
_MAX_FOV_DEG = 140.0


@dataclass(frozen=True)
class _OrbitFrame:
    """Orthonormal spherical orbit parameterization around a fixed camera target."""

    base_camera: CameraSpec
    target: np.ndarray
    u_axis: np.ndarray
    v_axis: np.ndarray
    w_axis: np.ndarray
    base_radius: float
    base_az: float
    base_el: float

    @classmethod
    def from_camera(cls, camera: CameraSpec) -> _OrbitFrame:
        target = np.asarray(camera.target, dtype=np.float64)
        position = np.asarray(camera.position, dtype=np.float64)
        up = np.asarray(camera.up, dtype=np.float64)
        up_norm = float(np.linalg.norm(up))
        w_axis = up / up_norm if up_norm > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if w_axis[2] > 0.999:
            u_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            v_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            w_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            ref = (
                np.array([1.0, 0.0, 0.0], dtype=np.float64)
                if abs(float(w_axis[0])) < 0.9
                else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            )
            u_raw = ref - float(np.dot(ref, w_axis)) * w_axis
            u_axis = u_raw / max(float(np.linalg.norm(u_raw)), 1e-8)
            v_axis = np.cross(w_axis, u_axis)
        offset = position - target
        base_radius = max(float(np.linalg.norm(offset)), 0.1)
        x_loc = float(np.dot(offset, u_axis))
        y_loc = float(np.dot(offset, v_axis))
        z_loc = float(np.dot(offset, w_axis))
        base_az = math.atan2(y_loc, x_loc)
        base_el = math.asin(float(np.clip(z_loc / base_radius, -1.0, 1.0)))
        return cls(
            base_camera=camera,
            target=target,
            u_axis=u_axis,
            v_axis=v_axis,
            w_axis=w_axis,
            base_radius=base_radius,
            base_az=base_az,
            base_el=base_el,
        )

    def build_camera(
        self, azimuth_rad: float, elevation_rad: float, radius_scale: float, fov_scale: float
    ) -> CameraSpec:
        el = float(np.clip(elevation_rad, _MIN_ELEVATION_RAD, _MAX_ELEVATION_RAD))
        r_scale = float(np.clip(radius_scale, _MIN_RADIUS_SCALE, _MAX_RADIUS_SCALE))
        f_scale = float(np.clip(fov_scale, _MIN_FOV_SCALE, _MAX_FOV_SCALE))
        fov_deg = float(np.clip(self.base_camera.fov_deg * f_scale, _MIN_FOV_DEG, _MAX_FOV_DEG))
        direction = (
            math.cos(el)
            * (math.cos(azimuth_rad) * self.u_axis + math.sin(azimuth_rad) * self.v_axis)
            + math.sin(el) * self.w_axis
        )
        pos = self.target + (self.base_radius * r_scale) * direction
        return self.base_camera.model_copy(
            update={
                "position": (float(pos[0]), float(pos[1]), float(pos[2])),
                "fov_deg": fov_deg,
            }
        )


def _extract_mask(rgba: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA frame, got {rgba.shape}")
    alpha = rgba[..., 3]
    if alpha.shape != target_hw:
        alpha = cv2.resize(
            alpha.astype(np.float32, copy=False),
            (target_hw[1], target_hw[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    return alpha >= _ALPHA_THRESHOLD


def _silhouette_score(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    gt_dist: np.ndarray,
    img_diag: float,
) -> tuple[float, float]:
    """Return (combined_score, silhouette_iou) combining exact IoU with smooth EDT overlap."""
    pred_any = bool(np.any(pred_mask))
    if not pred_any:
        return 0.0, 0.0
    inter = int(np.logical_and(pred_mask, gt_mask).sum())
    union = int(np.logical_or(pred_mask, gt_mask).sum())
    iou = inter / float(union) if union > 0 else 1.0
    pred_dist = np.asarray(distance_transform_edt(~pred_mask), dtype=np.float64)
    d_pred_to_gt = float(np.mean(gt_dist[pred_mask])) / img_diag
    d_gt_to_pred = float(np.mean(pred_dist[gt_mask])) / img_diag
    soft_overlap = math.exp(-3.5 * (d_pred_to_gt + d_gt_to_pred))
    return 0.7 * iou + 0.3 * soft_overlap, iou


def _bounds_penalty(elevation_rad: float, radius_scale: float, fov_scale: float) -> float:
    penalty = 0.0
    for value, low, high in (
        (elevation_rad, _MIN_ELEVATION_RAD, _MAX_ELEVATION_RAD),
        (radius_scale, _MIN_RADIUS_SCALE, _MAX_RADIUS_SCALE),
        (fov_scale, _MIN_FOV_SCALE, _MAX_FOV_SCALE),
    ):
        if value < low:
            penalty += (low - value) ** 2
        elif value > high:
            penalty += (value - high) ** 2
    return 2.0 * penalty


def _angular_separation_rad(az_a: float, el_a: float, az_b: float, el_b: float) -> float:
    d_az = math.atan2(math.sin(az_a - az_b), math.cos(az_a - az_b))
    d_el = el_a - el_b
    return math.hypot(d_az, d_el)


def _select_refinement_seeds(
    coarse_results: list[tuple[float, float, float]],
    *,
    max_seeds: int = 2,
) -> list[tuple[float, float]]:
    ordered = sorted(coarse_results, key=lambda item: item[0], reverse=True)
    seeds: list[tuple[float, float]] = []
    for _, az, el in ordered:
        if all(
            _angular_separation_rad(az, el, s_az, s_el) >= math.radians(25.0)
            for s_az, s_el in seeds
        ):
            seeds.append((az, el))
            if len(seeds) >= max_seeds:
                break
    return seeds


def align_eval_camera_frame0(
    gt_frame0_rgba: np.ndarray,
    render_frame0_fn: Callable[[CameraSpec], np.ndarray],
    base_camera: CameraSpec,
    *,
    azimuth_steps: int = 12,
    elevation_deg_candidates: tuple[float, ...] = (12.0, 24.0, 38.0),
) -> tuple[CameraSpec, float]:
    """Fit held-out evaluation camera strictly on frame 0 via coarse orbit + Nelder-Mead refinement."""
    if gt_frame0_rgba.ndim != 3 or gt_frame0_rgba.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) gt_frame0_rgba, got {gt_frame0_rgba.shape}")
    if azimuth_steps < 1:
        raise ValueError(f"azimuth_steps must be >= 1, got {azimuth_steps}")

    height, width = gt_frame0_rgba.shape[:2]
    gt_mask = gt_frame0_rgba[..., 3] >= _ALPHA_THRESHOLD
    if not np.any(gt_mask):
        pred0 = render_frame0_fn(base_camera)
        pred_mask = _extract_mask(pred0, (height, width))
        return base_camera, (1.0 if not np.any(pred_mask) else 0.0)

    orbit = _OrbitFrame.from_camera(base_camera)
    gt_dist = np.asarray(distance_transform_edt(~gt_mask), dtype=np.float64)
    img_diag = max(math.hypot(height, width), 1.0)

    best_score = -1.0
    best_iou = 0.0
    best_camera = base_camera

    def _evaluate(az: float, el: float, r_scale: float, fov_scale: float) -> float:
        nonlocal best_score, best_iou, best_camera
        cam = orbit.build_camera(az, el, r_scale, fov_scale)
        pred_rgba = render_frame0_fn(cam)
        pred_mask = _extract_mask(pred_rgba, (height, width))
        score, iou = _silhouette_score(pred_mask, gt_mask, gt_dist, img_diag)
        if score > best_score:
            best_score = score
            best_iou = iou
            best_camera = cam
        return score

    coarse_candidates: list[tuple[float, float]] = [(orbit.base_az, orbit.base_el)]
    for el_deg in elevation_deg_candidates:
        el_rad = math.radians(el_deg)
        for step_idx in range(azimuth_steps):
            az_rad = orbit.base_az + (2.0 * math.pi * step_idx) / azimuth_steps
            coarse_candidates.append((az_rad, el_rad))

    coarse_scores = [(_evaluate(az, el, 1.0, 1.0), az, el) for az, el in coarse_candidates]
    seeds = _select_refinement_seeds(coarse_scores, max_seeds=2)

    d_az = max(math.pi / max(azimuth_steps, 4), math.radians(12.0))
    d_el = math.radians(8.0)
    d_r = 0.15
    d_fov = 0.12

    def _objective(params: np.ndarray) -> float:
        az, el, r_scale, fov_scale = (
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
        )
        score = _evaluate(az, el, r_scale, fov_scale)
        return (1.0 - score) + _bounds_penalty(el, r_scale, fov_scale)

    for seed_az, seed_el in seeds:
        x0 = np.array([seed_az, seed_el, 1.0, 1.0], dtype=np.float64)
        simplex = np.tile(x0, (5, 1))
        simplex[1, 0] += d_az
        simplex[2, 1] += d_el
        simplex[3, 2] += d_r
        simplex[4, 3] += d_fov
        minimize(
            _objective,
            x0,
            method="Nelder-Mead",
            options={"initial_simplex": simplex, "maxiter": 70, "xatol": 1e-3, "fatol": 1e-4},
        )

    return best_camera, float(np.clip(best_iou, 0.0, 1.0))


def compute_frame0_and_dynamic_iou(
    pred_frames: list[np.ndarray],
    gt_frames: list[np.ndarray],
) -> tuple[float, float | None]:
    """Compute separated frame-0 alignment IoU and dynamic (t >= 1) mean silhouette IoU."""
    if not pred_frames or len(pred_frames) != len(gt_frames):
        raise ValueError(
            f"Expected equal nonempty sequences, got pred={len(pred_frames)} vs gt={len(gt_frames)}"
        )
    frame0_iou = compute_frame_visual_metrics(pred_frames[0], gt_frames[0])[0]
    if len(pred_frames) == 1:
        return frame0_iou, None
    dynamic_ious = [
        compute_frame_visual_metrics(pred, gt)[0]
        for pred, gt in zip(pred_frames[1:], gt_frames[1:], strict=True)
    ]
    return frame0_iou, float(np.mean(dynamic_ious))
