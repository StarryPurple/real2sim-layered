"""Video instance mask tracking plugins implementing MaskTrackerProtocol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment

from real2sim_layered.schemas import (
    InstanceProvenance,
    InstanceTrackBundle,
    MvoikCase,
    SlotCapabilitySpec,
)
from real2sim_layered.tools.mvoik4d import load_rgba_frame, sample_frame_indices


def _connected_components(alpha: np.ndarray) -> list[tuple[float, float, int, np.ndarray]]:
    binary = (alpha >= 0.5).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_area = max(8, int(0.002 * binary.size))
    comps: list[tuple[float, float, int, np.ndarray]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_area:
            comps.append((float(centroids[lbl][0]), float(centroids[lbl][1]), area, labels == lbl))
    comps.sort(key=lambda item: item[2], reverse=True)
    return comps


def _is_separated_two_cc(
    comps: list[tuple[float, float, int, np.ndarray]], ref_area: float, equiv_d: float
) -> bool:
    if len(comps) < 2:
        return False
    if comps[0][2] < 0.18 * ref_area or comps[1][2] < 0.18 * ref_area:
        return False
    centroid_gap = float(np.hypot(comps[0][0] - comps[1][0], comps[0][1] - comps[1][1]))
    if centroid_gap < 0.35 * equiv_d:
        return False
    dist_map = np.asarray(distance_transform_edt(~comps[0][3]), dtype=np.float64)
    boundary_gap = float(dist_map[comps[1][3]].min())
    return boundary_gap >= max(4.0, 0.12 * equiv_d)


def _detect_alpha_split_frame(
    comps_by_t: list[list[tuple[float, float, int, np.ndarray]]], indices: list[int]
) -> int | None:
    """Detect a sustained 1-CC -> 2-CC split without re-merging."""
    n_frames = len(comps_by_t)
    if n_frames < 3:
        return None
    single_areas: list[int] = []
    started_multi = False
    for t, comps in enumerate(comps_by_t):
        is_single = len(comps) == 1 or (len(comps) >= 2 and comps[1][2] < 0.10 * comps[0][2])
        if is_single:
            single_areas.append(comps[0][2])
            continue
        if len(comps) < 2:
            continue
        if not single_areas or started_multi:
            started_multi = True
            continue
        ref_area = float(np.median(single_areas))
        equiv_d = 2.0 * float(np.sqrt(ref_area / np.pi))
        if not _is_separated_two_cc(comps, ref_area, equiv_d):
            continue
        sustained = 0
        for k in range(t, n_frames):
            if _is_separated_two_cc(comps_by_t[k], ref_area, equiv_d):
                sustained += 1
            else:
                break
        remerged = any(
            len(comps_by_t[k]) == 1 and comps_by_t[k][0][2] >= 0.70 * ref_area
            for k in range(t + 1, n_frames)
        )
        if sustained >= 2 and not remerged:
            return indices[t]
    return None


def _min_distance(comps: list[tuple[float, float, int, np.ndarray]], diag_px: float) -> float:
    if len(comps) < 2:
        return diag_px
    return min(
        float(np.hypot(comps[i][0] - comps[j][0], comps[i][1] - comps[j][1]))
        for i in range(len(comps))
        for j in range(i + 1, len(comps))
    )


def _flow_magnitude(prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> float:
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
    return float(np.mean(np.linalg.norm(flow, axis=-1)))


def _regions(rgba: np.ndarray) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray]:
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        (rgba[..., 3] >= 128).astype(np.uint8), connectivity=8
    )
    minimum = max(8, int(0.002 * labels.size))
    ids = sorted(
        (label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= minimum),
        key=lambda label: int(stats[label, cv2.CC_STAT_AREA]),
        reverse=True,
    )
    return labels, ids, stats, centers


def _component_crop(rgba: np.ndarray, label: int) -> np.ndarray:
    labels, _, stats, _ = _regions(rgba)
    left, top, width, height = stats[label, :4]
    crop = rgba[top : top + height, left : left + width].copy()
    mask = labels[top : top + height, left : left + width] == label
    crop[~mask] = 0
    padding = max(2, round(max(width, height) * 0.1))
    return np.pad(crop, ((padding, padding), (padding, padding), (0, 0)))


def _match_regions(
    rgba: np.ndarray, previous: np.ndarray, aggregate: bool
) -> tuple[np.ndarray, np.ndarray, list[int | None]]:
    _, ids, stats, centers = _regions(rgba)
    positions = previous.copy()
    areas = np.zeros(len(previous))
    matched_labels: list[int | None] = [None] * len(previous)
    if not ids:
        return positions, areas, matched_labels
    if len(previous) == 1 and aggregate:
        weights = stats[ids, cv2.CC_STAT_AREA]
        positions[0] = np.average(centers[ids], axis=0, weights=weights)
        areas[0] = weights.sum()
        matched_labels[0] = ids[0]
        return positions, areas, matched_labels
    distances = np.linalg.norm(previous[:, None] - centers[ids][None, :], axis=-1)
    rows, columns = linear_sum_assignment(distances)
    for row, column in zip(rows, columns, strict=True):
        if distances[row, column] > 0.3 * np.hypot(*rgba.shape[:2]):
            continue
        positions[row] = centers[ids[column]]
        areas[row] = stats[ids[column], cv2.CC_STAT_AREA]
        matched_labels[row] = ids[column]
    return positions, areas, matched_labels


def _find_seed_frame(
    paths: list[Path], indices: list[int]
) -> tuple[int, np.ndarray, list[int], np.ndarray]:
    with Image.open(paths[indices[0]]) as image:
        initial = np.array(image.convert("RGBA"))
    _, ids, _, centers = _regions(initial)
    if ids:
        return indices[0], initial, ids, centers
    for frame in indices[1:]:
        with Image.open(paths[frame]) as image:
            candidate = np.array(image.convert("RGBA"))
        _, cand_ids, _, cand_centers = _regions(candidate)
        if cand_ids:
            return frame, candidate, cand_ids, cand_centers
    return indices[0], initial, ids, centers


def _save_crop_array(crop: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with Image.open(path) as image:
            if not np.array_equal(np.array(image.convert("RGBA")), crop):
                raise ValueError("crop_out_dir must be unique per input: existing crop differs")
    else:
        with path.open("xb") as stream:
            Image.fromarray(crop).save(stream, format="PNG")
    return path


def _track_instances(
    paths: list[Path], indices: list[int], max_instances: int, crop_out_dir: Path | None
) -> dict[str, object]:
    seed_frame, seed_rgba, ids, centers = _find_seed_frame(paths, indices)
    aggregate = len(ids) <= 1
    ids = ids[:max_instances]
    names = [f"entity_{index}" for index in range(max(1, len(ids)))]
    previous = centers[ids] if ids else np.array([[seed_rgba.shape[1] / 2, seed_rgba.shape[0] / 2]])
    centroids: dict[str, list[tuple[float, float]]] = {name: [] for name in names}
    areas: dict[str, list[float]] = {name: [] for name in names}
    first_visible: dict[str, int] = {}
    best_area: dict[str, float] = dict.fromkeys(names, -1.0)
    best_frame: dict[str, int] = dict.fromkeys(names, seed_frame)
    best_crop_source: dict[str, tuple[np.ndarray, int]] = {
        f"entity_{index}": (seed_rgba, label) for index, label in enumerate(ids)
    }
    for frame in indices:
        with Image.open(paths[frame]) as image:
            rgba = np.array(image.convert("RGBA"))
        previous, frame_areas, matched_labels = _match_regions(rgba, previous, aggregate)
        for index, name in enumerate(names):
            area = float(frame_areas[index])
            centroids[name].append((float(previous[index, 0]), float(previous[index, 1])))
            areas[name].append(area)
            if area > 0.0 and name not in first_visible:
                first_visible[name] = frame
            matched_label = matched_labels[index]
            if area > best_area[name] and matched_label is not None:
                best_area[name] = area
                best_frame[name] = frame
                best_crop_source[name] = (rgba, matched_label)
    for name in names:
        if name not in first_visible:
            first_visible[name] = indices[0]
    cropped: dict[str, Path] = {}
    if crop_out_dir is not None:
        for name in names:
            if name in best_crop_source:
                src_rgba, src_label = best_crop_source[name]
                crop = _component_crop(src_rgba, src_label)
                cropped[name] = _save_crop_array(crop, crop_out_dir / f"{name}_crop.png")
    return {
        "instance_ids": names,
        "centroids_px_by_instance": centroids,
        "visibility_by_instance": {
            name: [float(area > 0) for area in values] for name, values in areas.items()
        },
        "area_ratio_by_instance": {
            name: [area / max(1.0, max(values)) for area in values]
            for name, values in areas.items()
        },
        "cropped_rgba_paths": cropped,
        "best_frame_by_instance": best_frame,
        "first_visible_frame_by_instance": first_visible,
        "crop_occlusion_ratio_by_instance": dict.fromkeys(names, 0.0),
        "multi_crop_paths_by_instance": {name: [path] for name, path in cropped.items()},
        "provenance_by_instance": dict.fromkeys(names, InstanceProvenance.SEEDED),
    }


@dataclass
class AlphaConnectedComponentTracker:
    """Lightweight offline RGBA mask tracker for CPU smoke tests and CI checks."""

    target_size: tuple[int, int] = (160, 120)
    crop_out_dir: Path | None = None
    max_instances: int = 4

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="alpha_cc",
            slot="mask_tracker",
            provides_instance_id=True,
            handles_occlusion=False,
        )

    def track(
        self, case: MvoikCase, *, cutoff_frame: int | None = None, max_frames: int = 12
    ) -> InstanceTrackBundle:
        if self.max_instances < 1 or max_frames < 1:
            raise ValueError("max_instances and max_frames must be positive")
        if cutoff_frame is not None and cutoff_frame < 1:
            raise ValueError("cutoff_frame must be positive")
        visible = (
            case.input_frames[:cutoff_frame] if cutoff_frame is not None else case.input_frames
        )
        if not visible:
            raise ValueError("MvoikCase has no visible input frames within cutoff_frame.")
        indices = sample_frame_indices(len(visible), max_frames=max_frames)
        diag_px = float(np.hypot(self.target_size[0], self.target_size[1]))

        mean_flow: list[float] = []
        proximities: list[float] = []
        comps_by_t: list[list[tuple[float, float, int, np.ndarray]]] = []
        areas: list[float] = []
        prev_rgb: np.ndarray | None = None
        for idx in indices:
            rgba = load_rgba_frame(visible[idx], target_size=self.target_size)
            rgb, alpha = rgba[..., :3], rgba[..., 3]
            areas.append(float(np.sum(alpha >= 0.5)))
            comps = _connected_components(alpha)
            comps_by_t.append(comps)
            proximities.append(_min_distance(comps, diag_px))
            mean_flow.append(0.0 if prev_rgb is None else _flow_magnitude(prev_rgb, rgb))
            prev_rgb = rgb

        split_frame = _detect_alpha_split_frame(comps_by_t, indices)
        comp_peak: int | None = None
        if areas and max(areas) > 0.0:
            min_idx = int(np.argmin(areas))
            if (max(areas) - areas[min_idx]) / max(1.0, max(areas)) >= 0.08:
                comp_peak = indices[min_idx]

        bundle = InstanceTrackBundle(
            cutoff_frame=len(visible),
            frame_indices=indices,
            mean_flow_mag=mean_flow,
            contact_proximity_px=proximities,
            detected_split_frame=split_frame,
            detected_compression_peak=comp_peak,
            tracker_id=self.capability.plugin_id,
        )
        return InstanceTrackBundle.model_validate(
            bundle.model_dump()
            | _track_instances(visible, indices, self.max_instances, self.crop_out_dir)
        )


@dataclass
class Sam2BidirectionalTracker:
    """Capability-declared bidirectional SAM2 instance tracker adapter (requires SAM2 weights)."""

    checkpoint_path: Path | None = None
    plugin_name: str = "sam2_bidir"

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id=self.plugin_name,
            slot="mask_tracker",
            provides_instance_id=True,
            handles_occlusion=True,
        )

    def track(
        self, case: MvoikCase, *, cutoff_frame: int | None = None, max_frames: int = 12
    ) -> InstanceTrackBundle:
        _ = (case, cutoff_frame, max_frames)
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            raise RuntimeError(
                f"Tracker '{self.plugin_name}' requires a bound SAM2/SAM3 checkpoint via devcraft env."
            )
        raise NotImplementedError(
            f"GPU runtime invocation for '{self.plugin_name}' executes on the cluster worker node."
        )
