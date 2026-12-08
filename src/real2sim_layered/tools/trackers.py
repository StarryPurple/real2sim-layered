"""Video instance mask tracking plugins implementing MaskTrackerProtocol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from real2sim_layered.schemas import InstanceTrackBundle, MvoikCase, SlotCapabilitySpec
from real2sim_layered.tools.mvoik4d import load_rgba_frame, sample_frame_indices


def _connected_components(alpha: np.ndarray) -> list[tuple[float, float, int]]:
    binary = (alpha >= 0.5).astype(np.uint8)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_area = max(8, int(0.002 * binary.size))
    comps: list[tuple[float, float, int]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_area:
            comps.append((float(centroids[lbl][0]), float(centroids[lbl][1]), area))
    comps.sort(key=lambda item: item[2], reverse=True)
    return comps


def _min_distance(comps: list[tuple[float, float, int]], diag_px: float) -> float:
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


@dataclass
class AlphaConnectedComponentTracker:
    """Lightweight offline RGBA mask tracker for CPU smoke tests and CI checks."""

    target_size: tuple[int, int] = (160, 120)

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="alpha_cc",
            slot="mask_tracker",
            provides_instance_id=False,
            handles_occlusion=False,
        )

    def track(
        self, case: MvoikCase, *, cutoff_frame: int | None = None, max_frames: int = 12
    ) -> InstanceTrackBundle:
        visible = (
            case.input_frames[:cutoff_frame] if cutoff_frame is not None else case.input_frames
        )
        if not visible:
            raise ValueError("MvoikCase has no visible input frames within cutoff_frame.")
        indices = sample_frame_indices(len(visible), max_frames=max_frames)
        diag_px = float(np.hypot(self.target_size[0], self.target_size[1]))

        mean_flow: list[float] = []
        proximities: list[float] = []
        comp_counts: list[int] = []
        areas: list[float] = []
        prev_rgb: np.ndarray | None = None
        for idx in indices:
            rgba = load_rgba_frame(visible[idx], target_size=self.target_size)
            rgb, alpha = rgba[..., :3], rgba[..., 3]
            areas.append(float(np.sum(alpha >= 0.5)))
            comps = _connected_components(alpha)
            comp_counts.append(len(comps))
            proximities.append(_min_distance(comps, diag_px))
            mean_flow.append(0.0 if prev_rgb is None else _flow_magnitude(prev_rgb, rgb))
            prev_rgb = rgb

        split_frame = next(
            (
                indices[k]
                for k in range(1, len(comp_counts))
                if comp_counts[k] > comp_counts[k - 1] and comp_counts[k] >= 2
            ),
            None,
        )
        comp_peak: int | None = None
        if areas and max(areas) > 0.0:
            min_idx = int(np.argmin(areas))
            if (max(areas) - areas[min_idx]) / max(1.0, max(areas)) >= 0.08:
                comp_peak = indices[min_idx]

        max_area = max(areas) if areas else 1.0
        norm_areas = [a / max(1.0, max_area) for a in areas]
        return InstanceTrackBundle(
            cutoff_frame=len(visible),
            frame_indices=indices,
            instance_ids=["entity_0"],
            visibility_by_instance={"entity_0": [1.0 if a > 0.0 else 0.0 for a in areas]},
            area_ratio_by_instance={"entity_0": norm_areas},
            mean_flow_mag=mean_flow,
            contact_proximity_px=proximities,
            detected_split_frame=split_frame,
            detected_compression_peak=comp_peak,
            tracker_id=self.capability.plugin_id,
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
