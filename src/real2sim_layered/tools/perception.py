"""Dynamic visual cue extraction and prefix-bounded perception helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from real2sim_layered.schemas import DynamicCueSummary, MvoikCase
from real2sim_layered.tools.mvoik4d import load_rgba_frame, sample_frame_indices


def _connected_component_centroids(alpha_mask: np.ndarray) -> list[tuple[float, float, int]]:
    """Return sorted (cx, cy, area_px) for foreground components above noise threshold."""
    binary = (alpha_mask >= 0.5).astype(np.uint8)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_area = max(8, int(0.002 * binary.size))
    comps: list[tuple[float, float, int]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_area:
            comps.append((float(centroids[lbl][0]), float(centroids[lbl][1]), area))
    comps.sort(key=lambda item: item[2], reverse=True)
    return comps


def _min_component_distance(comps: list[tuple[float, float, int]], diag_px: float) -> float:
    if len(comps) < 2:
        return diag_px
    best = diag_px
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            dist = float(np.hypot(comps[i][0] - comps[j][0], comps[i][1] - comps[j][1]))
            best = min(best, dist)
    return best


def _estimate_flow_magnitude(prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> float:
    prev_gray = cv2.cvtColor((prev_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    curr_gray = cv2.cvtColor((curr_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        np.zeros((*prev_gray.shape, 2), dtype=np.float32),
        0.5,
        2,
        11,
        2,
        5,
        1.1,
        0,
    )
    mag = np.linalg.norm(flow, axis=-1)
    return float(np.mean(mag))


def extract_dynamic_cues(
    frame_paths: list[Path],
    *,
    max_frames: int = 12,
    target_size: tuple[int, int] = (160, 120),
    cutoff_frame: int | None = None,
) -> DynamicCueSummary:
    """Extract inference-quality dynamic cues strictly from frames[:cutoff_frame]."""
    effective_len = (
        len(frame_paths) if cutoff_frame is None else min(len(frame_paths), cutoff_frame)
    )
    if effective_len <= 0:
        raise ValueError("frame_paths must be non-empty within cutoff_frame")

    visible_paths = frame_paths[:effective_len]
    indices = sample_frame_indices(effective_len, max_frames=max_frames)
    diag_px = float(np.hypot(target_size[0], target_size[1]))

    mean_flow: list[float] = []
    area_deltas: list[float] = []
    proximities: list[float] = []
    comp_counts: list[int] = []
    areas: list[float] = []

    prev_rgb: np.ndarray | None = None
    prev_area: float | None = None
    for idx in indices:
        rgba = load_rgba_frame(visible_paths[idx], target_size=target_size)
        rgb = rgba[..., :3]
        alpha = rgba[..., 3]
        area = float(np.sum(alpha >= 0.5))
        areas.append(area)
        comps = _connected_component_centroids(alpha)
        comp_counts.append(len(comps))
        proximities.append(_min_component_distance(comps, diag_px))

        if prev_rgb is None or prev_area is None:
            mean_flow.append(0.0)
            area_deltas.append(0.0)
        else:
            mean_flow.append(_estimate_flow_magnitude(prev_rgb, rgb))
            denom = max(1.0, prev_area)
            area_deltas.append(float((area - prev_area) / denom))
        prev_rgb = rgb
        prev_area = area

    split_frame: int | None = None
    for k in range(1, len(comp_counts)):
        if comp_counts[k] > comp_counts[k - 1] and comp_counts[k] >= 2:
            split_frame = indices[k]
            break

    compression_peak: int | None = None
    if areas and max(areas) > 0.0:
        min_idx = int(np.argmin(areas))
        drop_ratio = (max(areas) - areas[min_idx]) / max(1.0, max(areas))
        if drop_ratio >= 0.08:
            compression_peak = indices[min_idx]

    return DynamicCueSummary(
        cutoff_frame=effective_len,
        frame_indices=indices,
        mean_flow_mag=mean_flow,
        mask_area_delta=area_deltas,
        contact_proximity_px=proximities,
        detected_split_frame=split_frame,
        detected_compression_peak=compression_peak,
    )


def extract_case_dynamic_cues(
    case: MvoikCase,
    *,
    max_frames: int = 12,
    target_size: tuple[int, int] = (160, 120),
    cutoff_frame: int | None = None,
) -> DynamicCueSummary:
    """Convenience wrapper extracting prefix-bounded dynamic cues for an MvoikCase."""
    return extract_dynamic_cues(
        case.input_frames,
        max_frames=max_frames,
        target_size=target_size,
        cutoff_frame=cutoff_frame,
    )
