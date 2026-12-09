"""Multi-view RGBA visual evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter

from real2sim_layered.schemas import ViewVisualMetrics, VisualMetrics

_ALPHA_THRESHOLD = 0.5
_MAX_PSNR_DB = 50.0
_SSIM_C1 = 0.01**2
_SSIM_C2 = 0.03**2
_SSIM_SIGMA = 1.5


def _downsample_patch_vector(rgba: np.ndarray, grid: int = 16) -> np.ndarray:
    """Compute a normalized spatial-color patch descriptor over premultiplied RGB."""
    height, width, _ = rgba.shape
    premul = rgba[..., :3] * rgba[..., 3:4]
    y_edges = np.linspace(0, height, num=grid + 1, dtype=int)
    x_edges = np.linspace(0, width, num=grid + 1, dtype=int)
    patches = np.zeros((grid, grid, 3), dtype=np.float32)
    for yi in range(grid):
        for xi in range(grid):
            block = premul[
                y_edges[yi] : max(y_edges[yi] + 1, y_edges[yi + 1]),
                x_edges[xi] : max(x_edges[xi] + 1, x_edges[xi + 1]),
            ]
            patches[yi, xi] = block.mean(axis=(0, 1))
    vec = patches.reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def compute_frame_visual_metrics(
    pred_rgba: np.ndarray,
    gt_rgba: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute (silhouette_iou, masked_psnr_db, masked_mae, patch_cosine_sim) for one frame pair."""
    if pred_rgba.shape != gt_rgba.shape or pred_rgba.ndim != 3 or pred_rgba.shape[-1] != 4:
        raise ValueError(
            f"Expected matching (H, W, 4) RGBA arrays, got {pred_rgba.shape} and {gt_rgba.shape}"
        )

    pred_mask = pred_rgba[..., 3] >= _ALPHA_THRESHOLD
    gt_mask = gt_rgba[..., 3] >= _ALPHA_THRESHOLD
    inter = int(np.logical_and(pred_mask, gt_mask).sum())
    union = int(np.logical_or(pred_mask, gt_mask).sum())
    iou = 1.0 if union == 0 else inter / float(union)

    eval_mask = np.logical_or(pred_mask, gt_mask)
    if not np.any(eval_mask):
        mae = 0.0
        psnr = _MAX_PSNR_DB
    else:
        pred_rgb = pred_rgba[..., :3] * pred_rgba[..., 3:4]
        gt_rgb = gt_rgba[..., :3] * gt_rgba[..., 3:4]
        diff = pred_rgb[eval_mask] - gt_rgb[eval_mask]
        mae = float(np.mean(np.abs(diff)))
        mse = float(np.mean(diff * diff))
        psnr = _MAX_PSNR_DB if mse <= 1e-10 else min(_MAX_PSNR_DB, 10.0 * math.log10(1.0 / mse))

    pred_vec = _downsample_patch_vector(pred_rgba)
    gt_vec = _downsample_patch_vector(gt_rgba)
    cosine = float(np.clip(np.dot(pred_vec, gt_vec), -1.0, 1.0))
    return iou, psnr, mae, cosine


def compute_masked_ssim(
    pred_rgba: np.ndarray,
    gt_rgba: np.ndarray,
) -> float:
    """Compute Wang et al. (2004) RGB SSIM averaged strictly over the union foreground mask."""
    if pred_rgba.shape != gt_rgba.shape or pred_rgba.ndim != 3 or pred_rgba.shape[-1] != 4:
        raise ValueError(
            f"Expected matching (H, W, 4) RGBA arrays, got {pred_rgba.shape} and {gt_rgba.shape}"
        )

    pred_mask = pred_rgba[..., 3] >= _ALPHA_THRESHOLD
    gt_mask = gt_rgba[..., 3] >= _ALPHA_THRESHOLD
    eval_mask = np.logical_or(pred_mask, gt_mask)
    if not np.any(eval_mask):
        return 1.0

    mask_w = eval_mask.astype(np.float64)
    weight_map = np.maximum(gaussian_filter(mask_w, sigma=_SSIM_SIGMA), 1e-12)
    pred_rgb = np.where(eval_mask[..., None], pred_rgba[..., :3] * pred_rgba[..., 3:4], 0.0).astype(
        np.float64
    )
    gt_rgb = np.where(eval_mask[..., None], gt_rgba[..., :3] * gt_rgba[..., 3:4], 0.0).astype(
        np.float64
    )

    channel_scores: list[float] = []
    for channel in range(3):
        x = pred_rgb[..., channel]
        y = gt_rgb[..., channel]
        mu_x = gaussian_filter(x, sigma=_SSIM_SIGMA) / weight_map
        mu_y = gaussian_filter(y, sigma=_SSIM_SIGMA) / weight_map
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = np.maximum(gaussian_filter(x * x, sigma=_SSIM_SIGMA) / weight_map - mu_x2, 0.0)
        sigma_y2 = np.maximum(gaussian_filter(y * y, sigma=_SSIM_SIGMA) / weight_map - mu_y2, 0.0)
        sigma_xy = gaussian_filter(x * y, sigma=_SSIM_SIGMA) / weight_map - mu_xy
        numerator = (2.0 * mu_xy + _SSIM_C1) * (2.0 * sigma_xy + _SSIM_C2)
        denominator = (mu_x2 + mu_y2 + _SSIM_C1) * (sigma_x2 + sigma_y2 + _SSIM_C2)
        ssim_map = numerator / denominator
        channel_scores.append(float(np.mean(ssim_map[eval_mask])))
    return float(np.clip(np.mean(channel_scores), -1.0, 1.0))


def evaluate_multiview_rgba(
    pred_by_view: dict[str, list[np.ndarray]],
    gt_by_view: dict[str, list[np.ndarray]],
) -> VisualMetrics:
    """Aggregate visual fidelity metrics across all shared evaluation views."""
    shared_views = sorted(set(pred_by_view.keys()) & set(gt_by_view.keys()))
    if not shared_views:
        raise ValueError("No overlapping views between prediction and ground truth.")

    per_view: list[ViewVisualMetrics] = []
    for view_name in shared_views:
        preds = pred_by_view[view_name]
        gts = gt_by_view[view_name]
        if not preds or len(preds) != len(gts):
            raise ValueError(
                f"View '{view_name}' frame count mismatch: pred={len(preds)} vs gt={len(gts)}"
            )
        n = len(preds)
        ious: list[float] = []
        psnrs: list[float] = []
        maes: list[float] = []
        cosines: list[float] = []
        ssims: list[float] = []
        for idx in range(n):
            iou, psnr, mae, cos = compute_frame_visual_metrics(preds[idx], gts[idx])
            ious.append(iou)
            psnrs.append(psnr)
            maes.append(mae)
            cosines.append(cos)
            ssims.append(compute_masked_ssim(preds[idx], gts[idx]))
        per_view.append(
            ViewVisualMetrics(
                view_name=view_name,
                num_frames=n,
                silhouette_iou=float(np.mean(ious)),
                masked_psnr_db=float(np.mean(psnrs)),
                masked_mae=float(np.mean(maes)),
                patch_cosine_sim=float(np.mean(cosines)),
                masked_ssim=float(np.mean(ssims)),
            )
        )

    ssim_values = [v.masked_ssim for v in per_view if v.masked_ssim is not None]
    return VisualMetrics(
        mean_silhouette_iou=float(np.mean([v.silhouette_iou for v in per_view])),
        mean_masked_psnr_db=float(np.mean([v.masked_psnr_db for v in per_view])),
        mean_masked_mae=float(np.mean([v.masked_mae for v in per_view])),
        mean_patch_cosine_sim=float(np.mean([v.patch_cosine_sim for v in per_view])),
        mean_masked_ssim=float(np.mean(ssim_values)) if ssim_values else None,
        per_view=per_view,
    )
