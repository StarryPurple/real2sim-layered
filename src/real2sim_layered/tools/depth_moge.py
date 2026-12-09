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
from scipy.ndimage import binary_dilation, binary_erosion

from real2sim_layered.schemas import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    MvoikCase,
    SlotCapabilitySpec,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.tools.mvoik4d import sample_frame_indices


def _has_real_background(rgba: np.ndarray) -> bool:
    """Detect whether alpha==0 pixels preserve real photographed room/table RGB."""
    bg = rgba[rgba[..., 3] < 16, :3]
    return bg.size >= 64 and float(bg.std()) > 5.0


def _estimate_table_pitch_rad(
    points_cam: np.ndarray, valid: np.ndarray, fg: np.ndarray, has_real_bg: bool
) -> float:
    """Estimate downward camera pitch angle (radians) from tabletop background points."""
    if not has_real_bg or not fg.any():
        return 0.0
    height, width = fg.shape
    ys, xs = np.nonzero(fg)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    band = np.zeros_like(fg, dtype=bool)
    by0 = max(0, int(0.45 * y_min + 0.55 * y_max))
    by1 = min(height, y_max + max(16, int(0.32 * height)))
    bx0 = max(0, x_min - int(0.25 * width))
    bx1 = min(width, x_max + int(0.25 * width))
    band[by0:by1, bx0:bx1] = True
    mask = band & (~fg) & valid & np.isfinite(points_cam).all(axis=-1)
    pts = points_cam[mask]
    if len(pts) < 60:
        return 0.0
    if len(pts) > 4000:
        pts = pts[:: max(1, len(pts) // 4000)]
    center = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - center, axis=1)
    inliers = pts[dists <= np.percentile(dists, 75.0)]
    if len(inliers) < 40:
        return 0.0
    _, _, vh = np.linalg.svd(inliers - np.mean(inliers, axis=0), full_matrices=False)
    normal = vh[-1]
    if normal[1] > 0.0:
        normal = -normal
    # Require a mostly horizontal plane (small roll, strong vertical component).
    if abs(float(normal[0])) > 0.35 or abs(float(normal[1])) < 0.55:
        return 0.0
    pitch = math.atan2(-float(normal[2]), -float(normal[1]))
    return float(np.clip(pitch, 0.0, math.radians(38.0)))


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


@dataclass(frozen=True)
class _WorldCalibration:
    z_ref: float
    z_floor: float
    depth_lo: float
    depth_hi: float
    pitch_rad: float
    cam_pos: Vec3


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

    def _infer_frame(
        self, rgba_path: Path
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]:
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
        return points, valid, fov_y_deg, fg, has_real_bg

    @staticmethod
    def _anchor_and_scale_points(
        indices: list[int],
        idx0: int,
        m0: np.ndarray,
        raw_points: dict[int, np.ndarray],
        raw_valids: dict[int, np.ndarray],
        raw_fgs: dict[int, np.ndarray],
    ) -> float:
        z_ref_0 = float(np.median(raw_points[idx0][m0, 2]))
        if not math.isfinite(z_ref_0) or z_ref_0 <= 1e-3:
            z_ref_0 = 0.85
        for idx in indices:
            if idx == idx0:
                continue
            mi = raw_fgs[idx] & raw_valids[idx] & np.isfinite(raw_points[idx]).all(axis=-1)
            if mi.any():
                z_med_i = float(np.median(raw_points[idx][mi, 2]))
                if math.isfinite(z_med_i) and z_med_i > 1e-3:
                    raw_points[idx] = raw_points[idx] * float(
                        np.clip(z_ref_0 / z_med_i, 0.72, 1.40)
                    )
        fg0_pts = raw_points[idx0][m0]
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
                raw_points[idx] = raw_points[idx] * scene_scale
            z_ref_0 *= scene_scale
        return z_ref_0

    def _calibrate_world_frame(
        self,
        indices: list[int],
        raw_points: dict[int, np.ndarray],
        raw_valids: dict[int, np.ndarray],
        raw_fgs: dict[int, np.ndarray],
        has_real_bg: bool,
    ) -> _WorldCalibration:
        """Anchor cross-frame depth, normalize tabletop scale uniformly, and estimate pitch."""
        anchor = next(
            (
                (idx, m)
                for idx in indices
                if (
                    m := raw_fgs[idx] & raw_valids[idx] & np.isfinite(raw_points[idx]).all(axis=-1)
                ).any()
            ),
            None,
        )
        if anchor is None:
            return _WorldCalibration(0.85, -0.10, 0.5, 1.2, 0.0, (0.0, -0.85, 0.10))
        idx0, m0 = anchor
        z_ref_0 = self._anchor_and_scale_points(indices, idx0, m0, raw_points, raw_valids, raw_fgs)
        pitch_rad = _estimate_table_pitch_rad(
            raw_points[idx0], raw_valids[idx0], raw_fgs[idx0], has_real_bg
        )
        cos_p, sin_p = math.cos(pitch_rad), math.sin(pitch_rad)
        all_z_cam: list[np.ndarray] = []
        all_world_z: list[np.ndarray] = []
        for idx in indices:
            m = raw_fgs[idx] & raw_valids[idx] & np.isfinite(raw_points[idx]).all(axis=-1)
            if m.any():
                pts_m = raw_points[idx][m]
                all_z_cam.append(pts_m[:, 2])
                all_world_z.append(-pts_m[:, 1] * cos_p - pts_m[:, 2] * sin_p)
        z_cat = np.concatenate(all_z_cam)
        wz_cat = np.concatenate(all_world_z)
        z_floor = float(np.percentile(wz_cat, 2.5))
        return _WorldCalibration(
            z_ref=z_ref_0,
            z_floor=z_floor,
            depth_lo=float(np.percentile(z_cat, 5.0)),
            depth_hi=float(np.percentile(z_cat, 95.0)),
            pitch_rad=pitch_rad,
            cam_pos=(0.0, -z_ref_0 * cos_p, float(-z_floor)),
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
        calib: _WorldCalibration,
    ) -> tuple[list[tuple[int, Vec3]], Vec3, Path | None]:
        mask_map = tracks.mask_paths_by_instance.get(eid, {})
        best_frame = tracks.best_frame_by_instance.get(eid, indices[0])
        area_ratios = tracks.area_ratio_by_instance.get(eid, [])
        ratio_by_frame = {
            fidx: area_ratios[k]
            for k, fidx in enumerate(tracks.frame_indices)
            if k < len(area_ratios)
        }
        traj: list[tuple[int, Vec3]] = []
        best_pts = np.zeros((0, 3), dtype=np.float32)
        last_good_y: float | None = None
        for idx in indices:
            pts_world = _camera_to_world_points(
                raw_points[idx], calib.z_ref, calib.z_floor, calib.pitch_rad
            )
            m_arr = self._load_instance_mask(
                mask_map.get(idx), (pts_world.shape[0], pts_world.shape[1]), raw_fgs[idx]
            )
            inst_pts = _extract_masked_points(pts_world, raw_valids[idx], m_arr)
            if len(inst_pts) >= 5:
                med = np.median(inst_pts, axis=0)
                pos = (float(med[0]), float(med[1]), max(0.015, float(med[2])))
                if ratio_by_frame.get(idx, 1.0) < 0.45 and last_good_y is not None:
                    pos, _ = _ray_slide_to_y(pos, calib.cam_pos, last_good_y)
                    pos = (pos[0], pos[1], max(0.015, pos[2]))
                else:
                    last_good_y = pos[1]
                traj.append((idx, pos))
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

    def _snap_touching_instances_along_rays(
        self,
        indices: list[int],
        tracks: InstanceTrackBundle,
        raw_fgs: dict[int, np.ndarray],
        positions_by_inst: dict[str, list[tuple[int, Vec3]]],
        sizes_by_inst: dict[str, Vec3],
        cam_pos: Vec3,
    ) -> None:
        """Align 2D-touching instances along their camera rays to eliminate depth tearing."""
        eids = [eid for eid in tracks.instance_ids if eid in positions_by_inst]
        if len(eids) < 2:
            return
        idx0 = indices[0]
        shape = raw_fgs[idx0].shape
        masks0: dict[str, np.ndarray] = {}
        areas0: dict[str, int] = {}
        for eid in eids:
            mpath = tracks.mask_paths_by_instance.get(eid, {}).get(idx0)
            if mpath is None or not mpath.is_file():
                continue
            m = self._load_instance_mask(mpath, shape, np.zeros(shape, dtype=bool))
            area = int(m.sum())
            if area >= 25:
                masks0[eid] = m
                areas0[eid] = area
        ordered = sorted(masks0, key=lambda eid: areas0[eid], reverse=True)
        snapped: set[str] = set()
        for i, anchor in enumerate(ordered):
            dilated_a = np.asarray(binary_dilation(masks0[anchor], iterations=7), dtype=bool)
            pos_a = positions_by_inst[anchor][0][1]
            size_a = sizes_by_inst[anchor]
            for other in ordered[i + 1 :]:
                if other in snapped or not (dilated_a & masks0[other]).any():
                    continue
                pos_b = positions_by_inst[other][0][1]
                size_b = sizes_by_inst[other]
                contact_dist = 0.5 * (float(size_a[1]) + float(size_b[1]))
                depth_diff = float(pos_b[1]) - float(pos_a[1])
                if abs(depth_diff) <= contact_dist + 0.015:
                    continue
                sign = 1.0 if depth_diff >= 0.0 else -1.0
                target_y = float(pos_a[1]) + sign * max(0.005, contact_dist - 0.002)
                new_pos_b, lam = _ray_slide_to_y(pos_b, cam_pos, target_y)
                delta = (
                    new_pos_b[0] - pos_b[0],
                    new_pos_b[1] - pos_b[1],
                    new_pos_b[2] - pos_b[2],
                )
                positions_by_inst[other] = [
                    (
                        fidx,
                        (
                            p[0] + delta[0],
                            p[1] + delta[1],
                            max(0.015, p[2] + delta[2]),
                        ),
                    )
                    for fidx, p in positions_by_inst[other]
                ]
                sizes_by_inst[other] = (
                    float(np.clip(size_b[0] * lam, 0.025, 0.55)),
                    float(np.clip(size_b[1] * lam, 0.025, 0.55)),
                    float(np.clip(size_b[2] * lam, 0.025, 0.55)),
                )
                snapped.add(other)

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
        has_real_bg = False
        for idx in indices:
            pts, valid, fov_y, fg, frame_real_bg = self._infer_frame(visible[idx])
            raw_points[idx], raw_valids[idx], raw_fgs[idx] = pts, valid, fg
            fovs.append(fov_y)
            has_real_bg = has_real_bg or frame_real_bg

        calib = self._calibrate_world_frame(indices, raw_points, raw_valids, raw_fgs, has_real_bg)
        cam_target = (0.0, 0.0, calib.cam_pos[2] - calib.z_ref * math.sin(calib.pitch_rad))
        width = min(640, case.width)
        height = max(32, round(case.height * (width / max(1, case.width))))
        camera = CameraSpec(
            name="input",
            position=calib.cam_pos,
            target=cam_target,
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
                    eid, indices, tracks, raw_points, raw_valids, raw_fgs, calib
                )
                if traj:
                    positions_by_inst[eid] = traj
                sizes_by_inst[eid] = extents
                if pc_path is not None:
                    pc_paths_by_inst[eid] = pc_path
            self._snap_touching_instances_along_rays(
                indices, tracks, raw_fgs, positions_by_inst, sizes_by_inst, calib.cam_pos
            )

        return CameraDepthBundle(
            estimator_id=self.capability.plugin_id,
            metric_scale=True,
            floor_z_m=0.0,
            floor_normal=(0.0, 0.0, 1.0),
            camera=camera,
            depth_stats_m={
                "foreground_z_cam_p05_p95": (calib.depth_lo, calib.depth_hi),
                "camera_pitch_deg": (
                    math.degrees(calib.pitch_rad),
                    math.degrees(calib.pitch_rad),
                ),
            },
            positions_3d_by_instance=positions_by_inst,
            sizes_3d_by_instance=cast(dict[str, Vec3], sizes_by_inst),
            pointcloud_paths_by_instance=pc_paths_by_inst,
        )
