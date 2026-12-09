"""Metric monocular 3D point-cloud, camera FOV, and trajectory estimation via MoGe-2."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from real2sim_layered.schemas import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    MvoikCase,
    SlotCapabilitySpec,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.tools.mvoik4d import sample_frame_indices


def _camera_to_world_points(points_cam: np.ndarray, z_ref: float, z_floor: float) -> np.ndarray:
    """Map MoGe camera coords (+X right, +Y down, +Z forward) to MuJoCo z-up tabletop coords."""
    world = np.empty_like(points_cam, dtype=np.float32)
    world[..., 0] = points_cam[..., 0]
    world[..., 1] = points_cam[..., 2] - z_ref
    world[..., 2] = -points_cam[..., 1] - z_floor
    return world


def _smooth_trajectory(entries: list[tuple[int, Vec3]]) -> list[tuple[int, Vec3]]:
    if len(entries) < 3:
        return entries
    pts = np.asarray([p for _, p in entries], dtype=float)
    smoothed = pts.copy()
    for i in range(1, len(pts) - 1):
        smoothed[i] = 0.25 * pts[i - 1] + 0.5 * pts[i] + 0.25 * pts[i + 1]
    return [
        (entries[i][0], (float(smoothed[i, 0]), float(smoothed[i, 1]), float(smoothed[i, 2])))
        for i in range(len(entries))
    ]


def _extract_masked_points(
    points_world: np.ndarray, valid_mask: np.ndarray, inst_mask: np.ndarray
) -> np.ndarray:
    eroded = np.asarray(binary_erosion(inst_mask, iterations=2), dtype=bool)
    mask = (eroded if eroded.sum() >= 25 else inst_mask) & valid_mask
    pts = points_world[mask]
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return pts
    # Trim depth outliers outside [10th, 90th] percentile along optical axis (Y_w).
    lo, hi = np.percentile(pts[:, 1], [10.0, 90.0])
    inliers = (pts[:, 1] >= lo) & (pts[:, 1] <= hi)
    return pts[inliers] if inliers.sum() >= 5 else pts


def _robust_extents(pts: np.ndarray) -> Vec3:
    if len(pts) < 8:
        return (0.08, 0.08, 0.08)
    lo = np.percentile(pts, 4.0, axis=0)
    hi = np.percentile(pts, 96.0, axis=0)
    span = np.clip(hi - lo, 0.025, 0.55)
    # Single-view depth only sees the front face; ensure thickness along viewing ray Y_w is plausible.
    min_depth = max(0.025, min(float(span[0]), float(span[2])) * 0.65)
    span[1] = max(float(span[1]), min_depth)
    return (float(span[0]), float(span[1]), float(span[2]))


@dataclass
class MoGe2DepthEstimator:
    """Metric 3D point-cloud, intrinsics, floor-plane, and trajectory estimator using MoGe-2."""

    model_id: str = "Ruicheng/moge-2-vitl-normal"
    device: str = "cuda:0"
    pointcloud_out_dir: Path | None = None
    _model: Any = field(default=None, init=False, repr=False)

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="moge2_metric",
            slot="depth_camera",
            metric_scale=True,
        )

    def _load_model(self) -> Any:
        if self._model is None:
            moge_cls = importlib.import_module("moge.model.v2").MoGeModel
            self._model = moge_cls.from_pretrained(self.model_id).to(self.device)
            self._model.eval()
        return self._model

    def _infer_frame(self, rgba_path: Path) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        import torch

        with Image.open(rgba_path) as img:
            rgba = np.asarray(img.convert("RGBA"))
        fg = rgba[..., 3] >= 100
        # Composite onto a clean light-neutral studio background so MoGe-2 estimates stable metric depth.
        rgb = rgba[..., :3].astype(np.float32) / 255.0
        alpha = (rgba[..., 3:4].astype(np.float32)) / 255.0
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
        return points, valid, fov_y_deg, fg

    def _calibrate_world_frame(
        self,
        indices: list[int],
        raw_points: dict[int, np.ndarray],
        raw_valids: dict[int, np.ndarray],
        raw_fgs: dict[int, np.ndarray],
    ) -> tuple[float, float, float, float]:
        all_z_cam: list[np.ndarray] = []
        all_neg_y_cam: list[np.ndarray] = []
        for idx in indices:
            m = raw_fgs[idx] & raw_valids[idx] & np.isfinite(raw_points[idx]).all(axis=-1)
            if m.any():
                all_z_cam.append(raw_points[idx][m, 2])
                all_neg_y_cam.append(-raw_points[idx][m, 1])
        if not all_z_cam:
            return 0.85, -0.10, 0.5, 1.2
        z_cat = np.concatenate(all_z_cam)
        ny_cat = np.concatenate(all_neg_y_cam)
        z_ref = float(np.median(z_cat))
        if not math.isfinite(z_ref) or z_ref < 0.25 or z_ref > 4.0:
            z_ref = float(np.clip(z_ref if math.isfinite(z_ref) else 0.85, 0.35, 2.5))
        return (
            z_ref,
            float(np.percentile(ny_cat, 3.0)),
            float(np.percentile(z_cat, 5.0)),
            float(np.percentile(z_cat, 95.0)),
        )

    def _load_instance_mask(
        self, mpath: Path | None, shape: tuple[int, int], fallback: np.ndarray
    ) -> np.ndarray:
        if mpath is None or not mpath.is_file():
            return fallback
        with Image.open(mpath) as mimg:
            m_arr = np.asarray(mimg.convert("L")) >= 128
        if m_arr.shape != shape:
            m_arr = (
                cv2.resize(
                    m_arr.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
                )
                > 0
            )
        return m_arr

    def _extract_instance_3d(
        self,
        eid: str,
        indices: list[int],
        tracks: InstanceTrackBundle,
        raw_points: dict[int, np.ndarray],
        raw_valids: dict[int, np.ndarray],
        raw_fgs: dict[int, np.ndarray],
        z_ref: float,
        z_floor: float,
    ) -> tuple[list[tuple[int, Vec3]], Vec3, Path | None]:
        mask_map = tracks.mask_paths_by_instance.get(eid, {})
        best_frame = tracks.best_frame_by_instance.get(eid, indices[0])
        traj: list[tuple[int, Vec3]] = []
        best_pts = np.zeros((0, 3), dtype=np.float32)
        for idx in indices:
            pts_world = _camera_to_world_points(raw_points[idx], z_ref, z_floor)
            m_arr = self._load_instance_mask(
                mask_map.get(idx), (pts_world.shape[0], pts_world.shape[1]), raw_fgs[idx]
            )
            inst_pts = _extract_masked_points(pts_world, raw_valids[idx], m_arr)
            if len(inst_pts) >= 5:
                med = np.median(inst_pts, axis=0)
                traj.append((idx, (float(med[0]), float(med[1]), max(0.015, float(med[2])))))
                if idx == best_frame or len(inst_pts) > len(best_pts):
                    best_pts = inst_pts
        pc_path: Path | None = None
        if self.pointcloud_out_dir is not None and len(best_pts) >= 16:
            self.pointcloud_out_dir.mkdir(parents=True, exist_ok=True)
            centered = best_pts - np.median(best_pts, axis=0, keepdims=True)
            if len(centered) > 2048:
                centered = centered[:: max(1, len(centered) // 2048)][:2048]
            pc_path = self.pointcloud_out_dir / f"{eid}_pc.npy"
            np.save(pc_path, centered.astype(np.float32))
        return _smooth_trajectory(traj), _robust_extents(best_pts), pc_path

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

        raw_points: dict[int, np.ndarray] = {}
        raw_valids: dict[int, np.ndarray] = {}
        raw_fgs: dict[int, np.ndarray] = {}
        fovs: list[float] = []
        for idx in indices:
            pts, valid, fov_y, fg = self._infer_frame(visible[idx])
            raw_points[idx], raw_valids[idx], raw_fgs[idx] = pts, valid, fg
            fovs.append(fov_y)

        z_ref, z_floor, depth_lo, depth_hi = self._calibrate_world_frame(
            indices, raw_points, raw_valids, raw_fgs
        )
        cam_z = float(-z_floor)
        width = min(640, case.width)
        height = max(32, round(case.height * (width / max(1, case.width))))
        camera = CameraSpec(
            name="input",
            position=(0.0, -z_ref, cam_z),
            target=(0.0, 0.0, cam_z),
            up=(0.0, 0.0, 1.0),
            fov_deg=float(np.median(fovs)),
            width=width,
            height=height,
        )

        positions_by_inst: dict[str, list[tuple[int, Vec3]]] = {}
        sizes_by_inst: dict[str, Vec3] = {}
        pc_paths_by_inst: dict[str, Path] = {}
        if tracks is not None and tracks.instance_ids:
            for eid in tracks.instance_ids:
                traj, extents, pc_path = self._extract_instance_3d(
                    eid, indices, tracks, raw_points, raw_valids, raw_fgs, z_ref, z_floor
                )
                if traj:
                    positions_by_inst[eid] = traj
                sizes_by_inst[eid] = extents
                if pc_path is not None:
                    pc_paths_by_inst[eid] = pc_path

        return CameraDepthBundle(
            estimator_id=self.capability.plugin_id,
            metric_scale=True,
            floor_z_m=0.0,
            floor_normal=(0.0, 0.0, 1.0),
            camera=camera,
            depth_stats_m={"foreground_z_cam_p05_p95": (depth_lo, depth_hi)},
            positions_3d_by_instance=positions_by_inst,
            sizes_3d_by_instance=cast(dict[str, Vec3], sizes_by_inst),
            pointcloud_paths_by_instance=pc_paths_by_inst,
        )
