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
    fov_y_deg: float


def _mask_bbox_3d(
    mask: np.ndarray,
    z_cam: float,
    fov_y_deg: float,
    calib: _WorldCalibration,
    pc_y_span: float,
) -> tuple[Vec3, Vec3] | None:
    """Back-project un-eroded 2D mask bbox to exact 3D center and full-depth metric extents."""
    ys, xs = np.nonzero(mask)
    if ys.size < 10 or not math.isfinite(z_cam) or z_cam <= 1e-3:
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
    center: Vec3 = (float(pt_w[0]), float(pt_w[1]), max(0.012, float(pt_w[2])))
    return center, (w_m, d_m, h_m)


def _boxes_overlap_2d_x(mask_a: np.ndarray, mask_b: np.ndarray) -> bool:
    _, xa = np.nonzero(mask_a)
    _, xb = np.nonzero(mask_b)
    if xa.size == 0 or xb.size == 0:
        return False
    a0, a1 = int(xa.min()), int(xa.max()) + 1
    b0, b1 = int(xb.min()), int(xb.max()) + 1
    overlap = max(0, min(a1, b1) - max(a0, b0))
    return overlap >= 0.25 * min(a1 - a0, b1 - b0)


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
        fov_y_deg: float,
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
            return _WorldCalibration(0.85, -0.10, 0.5, 1.2, 0.0, (0.0, -0.85, 0.10), fov_y_deg)
        idx0, m0 = anchor
        z_ref_0 = self._anchor_and_scale_points(indices, idx0, m0, raw_points, raw_valids, raw_fgs)
        pitch_rad = _estimate_table_pitch_rad(
            raw_points[idx0], raw_valids[idx0], raw_fgs[idx0], has_real_bg
        )
        cos_p, sin_p = math.cos(pitch_rad), math.sin(pitch_rad)
        all_z_cam = [
            raw_points[idx][m, 2]
            for idx in indices
            if (
                m := raw_fgs[idx] & raw_valids[idx] & np.isfinite(raw_points[idx]).all(axis=-1)
            ).any()
        ]
        z_cat = np.concatenate(all_z_cam)
        # Anchor floor strictly to frame-0 foreground bottom so resting objects never start mid-air.
        pts0 = raw_points[idx0][m0]
        wz0 = -pts0[:, 1] * cos_p - pts0[:, 2] * sin_p
        z_floor = float(np.percentile(wz0, 1.5))
        return _WorldCalibration(
            z_ref=z_ref_0,
            z_floor=z_floor,
            depth_lo=float(np.percentile(z_cat, 5.0)),
            depth_hi=float(np.percentile(z_cat, 95.0)),
            pitch_rad=pitch_rad,
            cam_pos=(0.0, -z_ref_0 * cos_p, float(-z_floor)),
            fov_y_deg=fov_y_deg,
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

    @staticmethod
    def _stabilize_optical_depth(
        pos: Vec3, last_good_y: float | None, ratio: float, cam_pos: Vec3
    ) -> tuple[Vec3, float]:
        if last_good_y is None:
            return pos, pos[1]
        if ratio < 0.45:
            slid, _ = _ray_slide_to_y(pos, cam_pos, last_good_y)
            return (slid[0], slid[1], max(0.012, slid[2])), last_good_y
        if abs(pos[1] - last_good_y) > 0.055:
            clamped_y = last_good_y + float(np.clip(pos[1] - last_good_y, -0.055, 0.055))
            slid, _ = _ray_slide_to_y(pos, cam_pos, clamped_y)
            return (slid[0], slid[1], max(0.012, slid[2])), slid[1]
        return pos, pos[1]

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
        best_extents: Vec3 | None = None
        last_good_y: float | None = None
        for idx in indices:
            pts_cam = raw_points[idx]
            pts_world = _camera_to_world_points(
                pts_cam, calib.z_ref, calib.z_floor, calib.pitch_rad
            )
            m_arr = self._load_instance_mask(
                mask_map.get(idx), (pts_world.shape[0], pts_world.shape[1]), raw_fgs[idx]
            )
            inst_pts = _extract_masked_points(pts_world, raw_valids[idx], m_arr)
            if len(inst_pts) < 5:
                continue
            z_cam_pts = pts_cam[m_arr & raw_valids[idx] & np.isfinite(pts_cam).all(axis=-1), 2]
            z_cam_med = float(np.median(z_cam_pts)) if z_cam_pts.size >= 5 else calib.z_ref
            pc_y_span = float(
                np.percentile(inst_pts[:, 1], 95.0) - np.percentile(inst_pts[:, 1], 5.0)
            )
            bbox_3d = _mask_bbox_3d(m_arr, z_cam_med, calib.fov_y_deg, calib, pc_y_span)
            if bbox_3d is not None:
                pos, extents = bbox_3d
            else:
                med = np.median(inst_pts, axis=0)
                pos = (float(med[0]), float(med[1]), max(0.015, float(med[2])))
                extents = _robust_extents(inst_pts)
            pos, last_good_y = self._stabilize_optical_depth(
                pos, last_good_y, ratio_by_frame.get(idx, 1.0), calib.cam_pos
            )
            traj.append((idx, pos))
            if idx == best_frame or len(inst_pts) > len(best_pts):
                best_pts = inst_pts
                best_extents = extents
        pc_path: Path | None = None
        if self.pointcloud_out_dir is not None and len(best_pts) >= 16:
            self.pointcloud_out_dir.mkdir(parents=True, exist_ok=True)
            centered = best_pts - np.median(best_pts, axis=0, keepdims=True)
            if len(centered) > 2048:
                centered = centered[:: max(1, len(centered) // 2048)][:2048]
            pc_path = self.pointcloud_out_dir / f"{eid}_pc.npy"
            np.save(pc_path, centered.astype(np.float32))
        return _smooth_trajectory(traj), best_extents or _robust_extents(best_pts), pc_path

    def _is_comoving_pair(
        self,
        eid_a: str,
        eid_b: str,
        indices: list[int],
        tracks: InstanceTrackBundle,
        shape: tuple[int, int],
    ) -> bool:
        c_a = tracks.centroids_px_by_instance.get(eid_a, [])
        c_b = tracks.centroids_px_by_instance.get(eid_b, [])
        m_a_map = tracks.mask_paths_by_instance.get(eid_a, {})
        m_b_map = tracks.mask_paths_by_instance.get(eid_b, {})
        offsets: list[tuple[float, float]] = []
        touch_hits = 0
        both_vis = 0
        for k, fidx in enumerate(indices):
            if k >= len(c_a) or k >= len(c_b):
                continue
            pa, pb = m_a_map.get(fidx), m_b_map.get(fidx)
            if pa is None or pb is None or not pa.is_file() or not pb.is_file():
                continue
            ma = self._load_instance_mask(pa, shape, np.zeros(shape, dtype=bool))
            mb = self._load_instance_mask(pb, shape, np.zeros(shape, dtype=bool))
            if int(ma.sum()) < 25 or int(mb.sum()) < 25:
                continue
            both_vis += 1
            offsets.append((c_b[k][0] - c_a[k][0], c_b[k][1] - c_a[k][1]))
            if (np.asarray(binary_dilation(ma, iterations=7), dtype=bool) & mb).any():
                touch_hits += 1
        if both_vis < 3 or touch_hits / both_vis < 0.70:
            return False
        arr = np.asarray(offsets, dtype=float)
        return float(np.linalg.norm(np.std(arr, axis=0))) < 0.04 * max(shape)

    @staticmethod
    def _close_residual_aabb_gap(
        pos_a: Vec3, size_a: Vec3, pos_b: Vec3, size_b: Vec3
    ) -> tuple[float, float, float]:
        shift = [0.0, 0.0, 0.0]
        for axis in (0, 2):
            diff = float(pos_b[axis]) - float(pos_a[axis])
            half_sum = 0.5 * (float(size_a[axis]) + float(size_b[axis]))
            gap = abs(diff) - half_sum
            if 0.0 < gap <= 0.032:
                sign = 1.0 if diff >= 0.0 else -1.0
                shift[axis] = -sign * (gap + 0.002)
        return (shift[0], shift[1], shift[2])

    @staticmethod
    def _lock_comoving_trajectory(
        anchor_traj: list[tuple[int, Vec3]], other_traj: list[tuple[int, Vec3]]
    ) -> list[tuple[int, Vec3]]:
        a_by_f = dict(anchor_traj)
        ref_a = anchor_traj[0][1]
        ref_b = other_traj[0][1]
        rel0 = (ref_b[0] - ref_a[0], ref_b[1] - ref_a[1], ref_b[2] - ref_a[2])
        locked: list[tuple[int, Vec3]] = []
        for fidx, pb in other_traj:
            pa = a_by_f.get(fidx)
            if pa is None:
                locked.append((fidx, pb))
                continue
            target_p = (pa[0] + rel0[0], pa[1] + rel0[1], max(0.012, pa[2] + rel0[2]))
            locked.append(
                (
                    fidx,
                    (
                        0.9 * target_p[0] + 0.1 * pb[0],
                        0.9 * target_p[1] + 0.1 * pb[1],
                        max(0.012, 0.9 * target_p[2] + 0.1 * pb[2]),
                    ),
                )
            )
        return locked

    def _align_touching_pair(
        self,
        anchor: str,
        other: str,
        masks0: dict[str, np.ndarray],
        positions_by_inst: dict[str, list[tuple[int, Vec3]]],
        sizes_by_inst: dict[str, Vec3],
        cam_pos: Vec3,
    ) -> None:
        pos_a, size_a = positions_by_inst[anchor][0][1], sizes_by_inst[anchor]
        pos_b, size_b = positions_by_inst[other][0][1], sizes_by_inst[other]
        same_plane = _boxes_overlap_2d_x(masks0[anchor], masks0[other])
        contact_dist = 0.0 if same_plane else 0.5 * (float(size_a[1]) + float(size_b[1]))
        depth_diff = float(pos_b[1]) - float(pos_a[1])
        delta = [0.0, 0.0, 0.0]
        if abs(depth_diff) > contact_dist + 0.008:
            sign = 1.0 if depth_diff >= 0.0 else -1.0
            target_y = (
                float(pos_a[1])
                if same_plane
                else float(pos_a[1]) + sign * max(0.005, contact_dist - 0.002)
            )
            new_pos_b, lam = _ray_slide_to_y(pos_b, cam_pos, target_y)
            delta = [new_pos_b[k] - pos_b[k] for k in range(3)]
            pos_b = new_pos_b
            size_b = (
                float(np.clip(size_b[0] * lam, 0.02, 0.55)),
                float(np.clip(size_b[1] * lam, 0.02, 0.55)),
                float(np.clip(size_b[2] * lam, 0.02, 0.55)),
            )
            sizes_by_inst[other] = size_b
        close_d = self._close_residual_aabb_gap(pos_a, size_a, pos_b, size_b)
        total_d = (delta[0] + close_d[0], delta[1] + close_d[1], delta[2] + close_d[2])
        positions_by_inst[other] = [
            (
                fidx,
                (p[0] + total_d[0], p[1] + total_d[1], max(0.012, p[2] + total_d[2])),
            )
            for fidx, p in positions_by_inst[other]
        ]

    def _snap_touching_instances_along_rays(
        self,
        indices: list[int],
        tracks: InstanceTrackBundle,
        raw_fgs: dict[int, np.ndarray],
        positions_by_inst: dict[str, list[tuple[int, Vec3]]],
        sizes_by_inst: dict[str, Vec3],
        cam_pos: Vec3,
    ) -> None:
        """Align 2D-touching instances in depth/contact and lock co-moving coupled pairs."""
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
            if (area := int(m.sum())) >= 25:
                masks0[eid] = m
                areas0[eid] = area
        ordered = sorted(masks0, key=lambda eid: areas0[eid], reverse=True)
        snapped: set[str] = set()
        for i, anchor in enumerate(ordered):
            dilated_a = np.asarray(binary_dilation(masks0[anchor], iterations=7), dtype=bool)
            for other in ordered[i + 1 :]:
                if other in snapped or not (dilated_a & masks0[other]).any():
                    continue
                self._align_touching_pair(
                    anchor, other, masks0, positions_by_inst, sizes_by_inst, cam_pos
                )
                if self._is_comoving_pair(anchor, other, indices, tracks, shape):
                    positions_by_inst[other] = self._lock_comoving_trajectory(
                        positions_by_inst[anchor], positions_by_inst[other]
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

        fov_med = float(np.median(fovs))
        calib = self._calibrate_world_frame(
            indices, raw_points, raw_valids, raw_fgs, has_real_bg, fov_med
        )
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
