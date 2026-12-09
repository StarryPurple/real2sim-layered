"""Unit tests for Track D depth filtering, tabletop plane verification, ray consistency, and maps."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from real2sim_layered.schemas import (
    CameraSpec,
    InstanceTrackBundle,
    MvoikCase,
    PhysicalRegime,
    SupportState,
)
from real2sim_layered.tools.depth_moge import (
    MoGe2DepthEstimator,
    _camera_to_world_points,
    _estimate_instance_support_evidence,
    _estimate_normals_from_points,
    _estimate_tabletop_plane,
    _extract_masked_points,
    _filter_foreground_depth,
    _find_bimodal_depth_threshold,
    _FrameData,
    _mask_bbox_3d,
    _WorldCalibration,
)


def _pinhole_points_from_depth(
    z_map: np.ndarray, fov_y_deg: float = 45.0
) -> tuple[np.ndarray, float]:
    """Generate exact pinhole camera-frame 3D points (H, W, 3) from a depth map."""
    height, width = z_map.shape
    fy_px = height / (2.0 * math.tan(math.radians(fov_y_deg) * 0.5))
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    pts = np.empty((height, width, 3), dtype=np.float32)
    pts[..., 0] = (xx + 0.5 - width * 0.5) * z_map / fy_px
    pts[..., 1] = (yy + 0.5 - height * 0.5) * z_map / fy_px
    pts[..., 2] = z_map
    return pts, fy_px


def _project_world_to_pixel(
    point_w: tuple[float, float, float], camera: CameraSpec, height: int, width: int
) -> tuple[float, float]:
    """Project a 3D world point onto the (width, height) pixel plane of CameraSpec."""
    cam_pos = np.asarray(camera.position, dtype=np.float64)
    target = np.asarray(camera.target, dtype=np.float64)
    up = np.asarray(camera.up, dtype=np.float64)
    fwd = target - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)

    rel = np.asarray(point_w, dtype=np.float64) - cam_pos
    x_c = float(np.dot(rel, right))
    y_c = float(np.dot(rel, down))
    z_c = float(np.dot(rel, fwd))
    assert z_c > 1e-6
    fy_px = height / (2.0 * math.tan(math.radians(camera.fov_deg) * 0.5))
    u = width * 0.5 + x_c * fy_px / z_c
    v = height * 0.5 + y_c * fy_px / z_c
    return u, v


def _make_case(tmp_path: Path, rgba_frames: list[np.ndarray]) -> MvoikCase:
    paths: list[Path] = []
    for idx, rgba in enumerate(rgba_frames):
        p = tmp_path / f"{idx:05d}.png"
        Image.fromarray(rgba, mode="RGBA").save(p)
        paths.append(p)
    h, w = rgba_frames[0].shape[:2]
    return MvoikCase(
        case_id="0099_synthetic_depth",
        regime=PhysicalRegime.RIGID,
        input_dir=tmp_path,
        eval_gt_dir=tmp_path,
        input_frames=paths,
        eval_views={},
        num_frames=len(paths),
        width=w,
        height=h,
    )


def _save_mask(path: Path, mask: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)
    return path


def _make_tabletop_points(
    height: int,
    width: int,
    pitch_deg: float = 20.0,
    plane_offset: float = 0.50,
    fov_y_deg: float = 45.0,
) -> np.ndarray:
    """Create exact camera-frame points on a horizontal tabletop tilted by camera pitch_deg."""
    pitch = math.radians(pitch_deg)
    fy_px = height / (2.0 * math.tan(math.radians(fov_y_deg) * 0.5))
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    # Ray direction in camera frame: (dx, dy, 1.0)
    dx = (xx + 0.5 - width * 0.5) / fy_px
    dy = (yy + 0.5 - height * 0.5) / fy_px
    # Plane: y_c * cos(p) + z_c * sin(p) = plane_offset -> z_c * (dy*cos(p) + sin(p)) = plane_offset
    denom = np.maximum(dy * math.cos(pitch) + math.sin(pitch), 0.15)
    z_c = plane_offset / denom
    pts = np.empty((height, width, 3), dtype=np.float32)
    pts[..., 0] = (dx * z_c).astype(np.float32)
    pts[..., 1] = (dy * z_c).astype(np.float32)
    pts[..., 2] = z_c.astype(np.float32)
    return pts


def test_continuous_tilted_slope_is_not_falsely_split() -> None:
    """Continuous 1.0-1.5 m slope must NOT trigger bimodal rejection (no Otsu false positive)."""
    height, width = 80, 80
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Continuous linear slope across the object from 1.0 m to 1.5 m.
    z_map = np.full((height, width), 2.5, dtype=np.float32)
    inst_mask = np.zeros((height, width), dtype=bool)
    inst_mask[15:65, 15:65] = True
    z_slope = 1.0 + 0.5 * ((xx - 15.0) / 49.0) + 0.002 * np.sin(yy)
    z_map[inst_mask] = z_slope[inst_mask]
    pts_cam, _ = _pinhole_points_from_depth(z_map)
    valid = np.ones((height, width), dtype=bool)

    assert _find_bimodal_depth_threshold(pts_cam, inst_mask & valid) is None
    filtered = _filter_foreground_depth(pts_cam, valid, inst_mask)
    retained_ratio = float(filtered.sum()) / float(inst_mask.sum())
    retained_z = pts_cam[filtered, 2]

    # Mild [p05, p95] trim retains ~90% of the slope and preserves full 1.02-1.48 m depth span.
    assert retained_ratio >= 0.85
    assert float(retained_z.min()) <= 1.05
    assert float(retained_z.max()) >= 1.45
    assert float(retained_z.max() - retained_z.min()) >= 0.40


def test_bimodal_foreground_and_background_wall_bleed_are_cleanly_separated() -> None:
    """True bimodal object (1.0 m) + leaked background wall (2.2 m) rejects the wall cleanly."""
    height, width = 80, 80
    rng = np.random.default_rng(42)
    z_map = np.full((height, width), 2.2, dtype=np.float32)
    obj_mask = np.zeros((height, width), dtype=bool)
    obj_mask[20:55, 15:45] = True
    wall_bleed = np.zeros((height, width), dtype=bool)
    wall_bleed[20:55, 45:65] = True
    inst_mask = obj_mask | wall_bleed

    z_map[obj_mask] = 1.0 + rng.normal(0.0, 0.015, size=int(obj_mask.sum())).astype(np.float32)
    z_map[wall_bleed] = 2.2 + rng.normal(0.0, 0.02, size=int(wall_bleed.sum())).astype(np.float32)
    pts_cam, _ = _pinhole_points_from_depth(z_map)
    valid = np.ones((height, width), dtype=bool)

    thresh = _find_bimodal_depth_threshold(pts_cam, inst_mask & valid)
    assert thresh is not None
    assert 1.15 < thresh < 2.05

    filtered = _filter_foreground_depth(pts_cam, valid, inst_mask)
    kept_z = pts_cam[filtered, 2]
    assert kept_z.size >= int(0.80 * obj_mask.sum())
    assert float(kept_z.max()) < 1.25
    assert abs(float(np.median(kept_z)) - 1.0) < 0.03
    assert int((filtered & wall_bleed).sum()) == 0


def test_sparse_wireframe_object_retains_valid_points_and_extents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sparse ~3% bbox-fill wireframe (like wire spring ball) retains points and metric extents."""
    height, width = 120, 120
    inst_mask = np.zeros((height, width), dtype=bool)
    yy, xx = np.mgrid[0:height, 0:width]
    r = np.hypot(xx - 60.0, yy - 60.0)
    # 1-pixel thin ring of radius 45 (~280 pixels inside 91x91 bbox -> ~3.4% fill ratio).
    inst_mask[(r >= 44.5) & (r <= 45.5)] = True
    ys, xs = np.nonzero(inst_mask)
    bbox_area = int(ys.max() - ys.min() + 1) * int(xs.max() - xs.min() + 1)
    fill_ratio = float(inst_mask.sum()) / float(bbox_area)
    assert 0.02 <= fill_ratio <= 0.06

    z_map = np.full((height, width), 1.8, dtype=np.float32)
    z_map[inst_mask] = (1.0 + 0.015 * np.cos((xx[inst_mask] - 60.0) / 45.0)).astype(np.float32)
    pts_cam, fy_px = _pinhole_points_from_depth(z_map, fov_y_deg=45.0)
    valid = np.ones((height, width), dtype=bool)
    pts_world = _camera_to_world_points(pts_cam, z_ref=1.0, z_floor=-0.4, pitch_rad=0.0)

    inst_pts, inlier_mask, _ = _extract_masked_points(pts_world, pts_cam, valid, inst_mask)
    assert len(inst_pts) >= int(0.80 * inst_mask.sum())
    assert int(inlier_mask.sum()) >= 200

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[inst_mask] = (180, 180, 190, 255)
    case = _make_case(tmp_path, [rgba])
    mpath = _save_mask(tmp_path / "masks" / "wire_0.png", inst_mask)
    tracks = InstanceTrackBundle(
        cutoff_frame=1,
        frame_indices=[0],
        instance_ids=["wire"],
        visibility_by_instance={"wire": [1.0]},
        area_ratio_by_instance={"wire": [1.0]},
        mask_paths_by_instance={"wire": {0: mpath}},
        best_frame_by_instance={"wire": 0},
    )
    est = MoGe2DepthEstimator(pointcloud_out_dir=tmp_path / "pcs")
    normals_cam = _estimate_normals_from_points(pts_cam)
    monkeypatch.setattr(
        est,
        "_infer_frame",
        lambda _p: _FrameData(
            points_cam=pts_cam.copy(),
            valid=valid.copy(),
            fg=inst_mask.copy(),
            normals_cam=normals_cam.copy(),
            fov_y_deg=45.0,
            has_real_bg=False,
        ),
    )
    bundle = est.estimate(case, tracks=tracks)
    assert "wire" in bundle.positions_3d_by_instance
    assert "wire" in bundle.pointcloud_paths_by_instance
    pc = np.load(bundle.pointcloud_paths_by_instance["wire"])
    assert len(pc) >= 200
    assert np.isfinite(pc).all()
    w_m, _, h_m = bundle.sizes_3d_by_instance["wire"]
    # Wireframe bbox is ~91 px wide -> in metric units (after any uniform scale) width ~= height > 0.15 m.
    assert abs(w_m - h_m) < 0.02
    assert w_m > 0.15
    assert fy_px > 0.0


def test_verified_tabletop_plane_ignores_noisy_foreground_dip_below_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verified tabletop z_floor must come strictly from ~fg inliers and ignore foreground dips."""
    height, width = 96, 128
    pitch_deg = 20.0
    plane_offset = 0.50  # True z_floor = -0.50 in camera-rotated world coordinates.
    pts_cam = _make_tabletop_points(height, width, pitch_deg=pitch_deg, plane_offset=plane_offset)
    fg = np.zeros((height, width), dtype=bool)
    fg[20:46, 48:80] = True
    # Put a normal object resting above the table (~0.25 m wide at z=0.95 m),
    # plus severe noisy dips 0.34 m BELOW the table!
    fy_px = height / (2.0 * math.tan(math.radians(45.0) * 0.5))
    _, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    pts_cam[fg, 0] = (xx[fg] + 0.5 - width * 0.5) * 0.95 / fy_px
    pts_cam[fg, 2] = 0.95
    pts_cam[fg, 1] = -0.05  # Above tabletop
    noisy_dip = np.zeros((height, width), dtype=bool)
    noisy_dip[42:46, 52:74] = True  # ~10% of fg plunges far below the tabletop
    # y_c = +0.55 pushes -y_c*cos(p) - z_c*sin(p) down to ~ -0.84 (0.34 m below true tabletop!).
    pts_cam[noisy_dip, 1] = 0.55
    valid = np.ones((height, width), dtype=bool)

    plane = _estimate_tabletop_plane(pts_cam, valid, fg, has_real_bg=True)
    assert plane.z_floor is not None
    assert abs(math.degrees(plane.pitch_rad) - pitch_deg) < 1.0
    assert abs(plane.z_floor - (-plane_offset)) < 0.015
    assert plane.confidence >= 0.75

    # End-to-end estimate with real background vs without real background.
    rng = np.random.default_rng(7)
    rgba_real = rng.integers(40, 210, size=(height, width, 4), dtype=np.uint8)
    rgba_real[..., 3] = 0
    rgba_real[fg, 3] = 255
    case = _make_case(tmp_path, [rgba_real])
    est = MoGe2DepthEstimator()
    normals_cam = _estimate_normals_from_points(pts_cam)
    monkeypatch.setattr(
        est,
        "_infer_frame",
        lambda _p: _FrameData(
            points_cam=pts_cam.copy(),
            valid=valid.copy(),
            fg=fg.copy(),
            normals_cam=normals_cam.copy(),
            fov_y_deg=45.0,
            has_real_bg=True,
        ),
    )
    bundle = est.estimate(case)
    assert bundle.floor_confidence >= 0.75
    assert bundle.depth_stats_m["tabletop_verified_and_confidence"][0] == 1.0
    z_floor_est = bundle.depth_stats_m["tabletop_z_floor_and_residual_m"][0]
    world = _camera_to_world_points(
        pts_cam,
        z_ref=float(np.median(pts_cam[fg, 2])),
        z_floor=z_floor_est,
        pitch_rad=plane.pitch_rad,
    )
    # Background tabletop lies at world z == 0 despite the huge noisy foreground dip!
    assert abs(float(np.median(world[~fg, 2]))) < 0.02
    # Camera height is ~+0.50 m (never inflated to +1.17 m by the foreground dip).
    assert 0.40 <= bundle.camera.position[2] <= 0.65

    # When real background is absent, fall back cleanly with low floor_confidence.
    monkeypatch.setattr(
        est,
        "_infer_frame",
        lambda _p: _FrameData(
            points_cam=pts_cam.copy(),
            valid=valid.copy(),
            fg=fg.copy(),
            normals_cam=normals_cam.copy(),
            fov_y_deg=45.0,
            has_real_bg=False,
        ),
    )
    fallback_bundle = est.estimate(case)
    assert fallback_bundle.floor_confidence <= 0.2
    assert fallback_bundle.depth_stats_m["tabletop_verified_and_confidence"][0] == 0.0


def test_empty_occluded_mask_does_not_fallback_to_union_fg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty explicit mask or visibility==0.0 must never fall back to union raw_fg."""
    height, width = 80, 80
    z_map = np.full((height, width), 1.0, dtype=np.float32)
    pts_cam, _ = _pinhole_points_from_depth(z_map, fov_y_deg=45.0)
    valid = np.ones((height, width), dtype=bool)
    normals_cam = _estimate_normals_from_points(pts_cam)

    obj_a = np.zeros((height, width), dtype=bool)
    obj_a[20:40, 10:30] = True
    obj_b = np.zeros((height, width), dtype=bool)
    obj_b[20:40, 50:70] = True
    union_fg = obj_a | obj_b

    rgba_frames = []
    for _ in range(3):
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[union_fg] = (150, 100, 60, 255)
        rgba_frames.append(rgba)
    case = _make_case(tmp_path, rgba_frames)

    # Frame 1 has an explicit all-zero mask file for entity_a while union_fg still has obj_b!
    m0 = _save_mask(tmp_path / "masks" / "a_0.png", obj_a)
    m1_empty = _save_mask(tmp_path / "masks" / "a_1.png", np.zeros((height, width), dtype=bool))
    m2 = _save_mask(tmp_path / "masks" / "a_2.png", obj_a)

    tracks = InstanceTrackBundle(
        cutoff_frame=3,
        frame_indices=[0, 1, 2],
        instance_ids=["entity_a", "entity_vis_zero"],
        visibility_by_instance={
            "entity_a": [1.0, 1.0, 1.0],  # Even if visibility wasn't zeroed, empty PNG must skip!
            "entity_vis_zero": [1.0, 0.0, 1.0],  # No mask files; visibility==0.0 must skip!
        },
        area_ratio_by_instance={
            "entity_a": [1.0, 0.0, 1.0],
            "entity_vis_zero": [1.0, 0.0, 1.0],
        },
        mask_paths_by_instance={"entity_a": {0: m0, 1: m1_empty, 2: m2}},
        best_frame_by_instance={"entity_a": 0, "entity_vis_zero": 0},
    )

    est = MoGe2DepthEstimator()
    monkeypatch.setattr(
        est,
        "_infer_frame",
        lambda _p: _FrameData(
            points_cam=pts_cam.copy(),
            valid=valid.copy(),
            fg=union_fg.copy(),
            normals_cam=normals_cam.copy(),
            fov_y_deg=45.0,
            has_real_bg=False,
        ),
    )
    bundle = est.estimate(case, tracks=tracks)
    frames_a = [fidx for fidx, _ in bundle.positions_3d_by_instance["entity_a"]]
    frames_vis = [fidx for fidx, _ in bundle.positions_3d_by_instance["entity_vis_zero"]]
    assert frames_a == [0, 2]
    assert frames_vis == [0, 2]
    # Entity A must stay on the left (x < 0), never jumping to obj_b on the right.
    assert all(pos[0] < -0.05 for _, pos in bundle.positions_3d_by_instance["entity_a"])


def test_best_frame_by_instance_takes_priority_over_larger_contaminated_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tracks.best_frame_by_instance must not be overwritten by a larger contaminated frame."""
    height, width = 100, 100
    z_map = np.full((height, width), 1.0, dtype=np.float32)
    pts_cam, fy_px = _pinhole_points_from_depth(z_map, fov_y_deg=45.0)
    valid = np.ones((height, width), dtype=bool)
    normals_cam = _estimate_normals_from_points(pts_cam)

    clean_small = np.zeros((height, width), dtype=bool)
    clean_small[40:60, 40:60] = True  # 20x20 = 400 px
    contaminated_large = np.zeros((height, width), dtype=bool)
    contaminated_large[20:80, 20:80] = True  # 60x60 = 3600 px (9x larger!)

    rgba_frames = []
    for mask in (clean_small, contaminated_large):
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[mask] = (200, 80, 50, 255)
        rgba_frames.append(rgba)
    case = _make_case(tmp_path, rgba_frames)

    m0 = _save_mask(tmp_path / "masks" / "e0_0.png", clean_small)
    m1 = _save_mask(tmp_path / "masks" / "e0_1.png", contaminated_large)
    tracks = InstanceTrackBundle(
        cutoff_frame=2,
        frame_indices=[0, 1],
        instance_ids=["entity_0"],
        visibility_by_instance={"entity_0": [1.0, 1.0]},
        area_ratio_by_instance={"entity_0": [1.0, 1.0]},
        mask_paths_by_instance={"entity_0": {0: m0, 1: m1}},
        best_frame_by_instance={"entity_0": 0},
    )

    frame_seq = [clean_small, contaminated_large]
    call_idx = 0

    def fake_infer(_path: Path) -> _FrameData:
        nonlocal call_idx
        fg_cur = frame_seq[min(call_idx, len(frame_seq) - 1)]
        call_idx += 1
        return _FrameData(
            points_cam=pts_cam.copy(),
            valid=valid.copy(),
            fg=fg_cur.copy(),
            normals_cam=normals_cam.copy(),
            fov_y_deg=45.0,
            has_real_bg=False,
        )

    est = MoGe2DepthEstimator(pointcloud_out_dir=tmp_path / "pcs")
    monkeypatch.setattr(est, "_infer_frame", fake_infer)
    bundle = est.estimate(case, tracks=tracks)

    expected_small_w = 20.0 * 1.0 / fy_px
    expected_large_w = 60.0 * 1.0 / fy_px
    w_est = bundle.sizes_3d_by_instance["entity_0"][0]
    assert abs(w_est - expected_small_w) < 0.02
    assert w_est < expected_large_w * 0.55

    pc = np.load(bundle.pointcloud_paths_by_instance["entity_0"])
    pc_x_span = float(pc[:, 0].max() - pc[:, 0].min())
    assert pc_x_span < expected_large_w * 0.55

    # Fallback check: when best_frame has < 16 valid points, fall back to largest-point frame.
    tiny = np.zeros((height, width), dtype=bool)
    tiny[48:51, 48:51] = True  # Only 9 pixels (< 16)
    m0_tiny = _save_mask(tmp_path / "masks" / "e0_tiny.png", tiny)
    tracks_tiny = tracks.model_copy(
        update={"mask_paths_by_instance": {"entity_0": {0: m0_tiny, 1: m1}}}
    )
    call_idx = 0
    frame_seq = [contaminated_large, contaminated_large]
    bundle_fallback = est.estimate(case, tracks=tracks_tiny)
    assert bundle_fallback.sizes_3d_by_instance["entity_0"][0] > expected_small_w * 1.8


def test_mask_bbox_and_stabilizer_have_no_off_ray_z_clamp() -> None:
    """Direct back-projection and optical stabilization must never clamp Z vertically off-ray."""
    height, width = 100, 100
    calib = _WorldCalibration(
        z_ref=1.0,
        z_floor=0.05,  # Positive z_floor puts center below z=0 to expose any vertical Z-clamp!
        depth_lo=0.9,
        depth_hi=1.1,
        pitch_rad=0.0,
        cam_pos=(0.0, -1.0, -0.05),
        fov_y_deg=45.0,
    )
    low_mask = np.zeros((height, width), dtype=bool)
    low_mask[60:80, 40:60] = (
        True  # Center at (u=50, v=70) -> below optical axis (y_c > 0 -> z_w < 0)
    )
    res = _mask_bbox_3d(low_mask, z_cam=1.0, fov_y_deg=45.0, calib=calib, pc_y_span=0.04)
    assert res is not None
    center, _ = res
    # Must NOT be vertically clamped up to +0.012!
    assert center[2] < -0.10

    cam = CameraSpec(
        name="input",
        position=calib.cam_pos,
        target=(0.0, 0.0, calib.cam_pos[2]),
        up=(0.0, 0.0, 1.0),
        fov_deg=45.0,
        width=width,
        height=height,
    )
    u_proj, v_proj = _project_world_to_pixel(center, cam, height, width)
    assert abs(u_proj - 50.0) < 1e-3
    assert abs(v_proj - 70.0) < 1e-3

    # Verify _stabilize_optical_depth also preserves exact ray (no off-ray Z-clamp!).
    slid, _ = MoGe2DepthEstimator._stabilize_optical_depth(
        center, last_good_y=0.20, ratio=0.30, cam_pos=calib.cam_pos
    )
    assert slid[2] < -0.10
    u_slid, v_slid = _project_world_to_pixel(slid, cam, height, width)
    assert abs(u_slid - 50.0) < 1e-3
    assert abs(v_slid - 70.0) < 1e-3


def test_end_to_end_trajectory_centers_stay_strictly_on_calibrated_pinhole_ray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All end-to-end smoothed 3D trajectory centers project back onto their exact 2D mask rays."""
    height, width = 100, 100
    pts_base = _make_tabletop_points(height, width, pitch_deg=15.0, plane_offset=0.45)
    masks_per_frame = []
    centers_uv = [(35.0, 75.0), (50.0, 78.0), (75.0, 62.0)]
    for u_c, v_c in centers_uv:
        m = np.zeros((height, width), dtype=bool)
        r0, r1 = int(v_c - 8), int(v_c + 8)
        c0, c1 = int(u_c - 8), int(u_c + 8)
        m[r0:r1, c0:c1] = True
        masks_per_frame.append(m)

    rng = np.random.default_rng(11)
    rgba_frames = []
    mask_paths: dict[int, Path] = {}
    for idx, m in enumerate(masks_per_frame):
        rgba = rng.integers(50, 200, size=(height, width, 4), dtype=np.uint8)
        rgba[..., 3] = 0
        rgba[m, 3] = 255
        rgba_frames.append(rgba)
        mask_paths[idx] = _save_mask(tmp_path / "masks" / f"ray_{idx}.png", m)

    case = _make_case(tmp_path, rgba_frames)
    tracks = InstanceTrackBundle(
        cutoff_frame=3,
        frame_indices=[0, 1, 2],
        instance_ids=["entity_0"],
        visibility_by_instance={"entity_0": [1.0, 1.0, 1.0]},
        area_ratio_by_instance={"entity_0": [1.0, 0.35, 1.0]},
        mask_paths_by_instance={"entity_0": mask_paths},
        best_frame_by_instance={"entity_0": 0},
    )
    frame_data_list = [
        _FrameData(
            points_cam=pts_base.copy(),
            valid=np.ones((height, width), dtype=bool),
            fg=m.copy(),
            normals_cam=_estimate_normals_from_points(pts_base),
            fov_y_deg=45.0,
            has_real_bg=True,
        )
        for m in masks_per_frame
    ]
    idx_counter = 0

    def fake_infer(_p: Path) -> _FrameData:
        nonlocal idx_counter
        fr = frame_data_list[idx_counter]
        idx_counter += 1
        return fr

    est = MoGe2DepthEstimator()
    monkeypatch.setattr(est, "_infer_frame", fake_infer)
    bundle = est.estimate(case, tracks=tracks)

    traj = bundle.positions_3d_by_instance["entity_0"]
    assert len(traj) == 3
    for fidx, pos in traj:
        u_exp, v_exp = centers_uv[fidx]
        u_got, v_got = _project_world_to_pixel(pos, bundle.camera, height, width)
        assert abs(u_got - u_exp) < 0.05
        assert abs(v_got - v_exp) < 0.05


@pytest.mark.parametrize("provide_model_normals", [True, False])
def test_persisted_depth_and_normal_maps_are_written_and_finite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provide_model_normals: bool
) -> None:
    """Per-frame float32 depth & unit normal maps are persisted and strictly finite."""
    height, width = 64, 80
    pts_cam = _make_tabletop_points(height, width, pitch_deg=20.0, plane_offset=0.50)
    valid = np.ones((height, width), dtype=bool)
    # Inject a few invalid NaN/Inf pixels to verify finite sanitization on disk!
    pts_with_nans = pts_cam.copy()
    pts_with_nans[0, 0] = np.nan
    pts_with_nans[0, 1] = np.inf
    valid[0, 0] = False
    valid[0, 1] = False

    fg = np.zeros((height, width), dtype=bool)
    fg[20:40, 30:50] = True
    rng = np.random.default_rng(3)
    rgba = rng.integers(30, 220, size=(height, width, 4), dtype=np.uint8)
    rgba[..., 3] = 0
    rgba[fg, 3] = 255
    case = _make_case(tmp_path, [rgba, rgba])

    fy_norm = 0.5 / math.tan(math.radians(45.0) * 0.5)
    intrinsics = np.array([[fy_norm, 0.0, 0.5], [0.0, fy_norm, 0.5], [0.0, 0.0, 1.0]], np.float32)

    class _FakeMoGeModel:
        def infer(self, _tensor: torch.Tensor) -> dict[str, Any]:
            out: dict[str, Any] = {
                "points": torch.from_numpy(pts_with_nans.copy()),
                "mask": torch.from_numpy(valid.copy()),
                "intrinsics": torch.from_numpy(intrinsics.copy()),
            }
            if provide_model_normals:
                # Tabletop normal in camera coords for pitch=20 deg: (0, -cos(20), -sin(20))
                pitch = math.radians(20.0)
                n_arr = np.broadcast_to(
                    np.array([0.0, -math.cos(pitch), -math.sin(pitch)], dtype=np.float32),
                    (height, width, 3),
                ).copy()
                n_arr[0, 0] = np.nan
                out["normal"] = torch.from_numpy(n_arr)
            return out

    est = MoGe2DepthEstimator(
        device="cpu",
        pointcloud_out_dir=tmp_path / "01_perception" / "pointclouds",
    )
    monkeypatch.setattr(est, "_load_model", lambda: _FakeMoGeModel())
    bundle = est.estimate(case)

    assert set(bundle.depth_map_paths_by_frame.keys()) == {0, 1}
    assert set(bundle.normal_map_paths_by_frame.keys()) == {0, 1}
    for idx in (0, 1):
        dpath = bundle.depth_map_paths_by_frame[idx]
        npath = bundle.normal_map_paths_by_frame[idx]
        assert dpath.is_file()
        assert dpath.name == f"depth_{idx:05d}.npy"
        assert dpath.parent == tmp_path / "01_perception" / "depth_maps"
        assert npath.is_file()
        assert npath.name == f"normal_{idx:05d}.npy"

        depth_arr = np.load(dpath)
        normal_arr = np.load(npath)
        assert depth_arr.dtype == np.float32
        assert depth_arr.shape == (height, width)
        assert np.isfinite(depth_arr).all()
        assert float(depth_arr.min()) >= 0.0
        assert float(depth_arr[30, 40]) > 0.1

        assert normal_arr.dtype == np.float32
        assert normal_arr.shape == (height, width, 3)
        assert np.isfinite(normal_arr).all()
        norms = np.linalg.norm(normal_arr, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)
        # Interior tabletop normal in world frame points upward (0, 0, +1).
        interior_normal = np.median(normal_arr[45:60, 20:60].reshape(-1, 3), axis=0)
        np.testing.assert_allclose(interior_normal, [0.0, 0.0, 1.0], atol=0.03)


def test_occluded_continuous_slope_retains_both_sides() -> None:
    """An invalid-depth occluder band splitting a continuous slope must NOT wipe the far side."""
    height, width = 80, 120
    xs = np.linspace(-0.25, 0.25, width, dtype=np.float32)
    ys = np.linspace(-0.15, 0.15, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.linspace(1.0, 1.5, width, dtype=np.float32)[None, :] * np.ones(
        (height, 1), dtype=np.float32
    )
    pts_cam = np.stack((gx, gy, gz), axis=-1)
    valid = np.ones((height, width), dtype=bool)
    mask = np.zeros((height, width), dtype=bool)
    # Near half [20:60, 10:30] and far half [20:60, 90:110] separated by occluded middle band.
    mask[20:60, 10:30] = True
    mask[20:60, 90:110] = True
    filtered = _filter_foreground_depth(pts_cam, valid, mask)
    assert int(filtered[20:60, 10:30].sum()) > 500
    assert int(filtered[20:60, 90:110].sum()) > 500


def _world_to_camera_points(
    points_world: np.ndarray, z_ref: float, z_floor: float, pitch_rad: float = 0.0
) -> np.ndarray:
    """Exact inverse of _camera_to_world_points for synthetic support-plane tests."""
    cos_p = math.cos(pitch_rad)
    sin_p = math.sin(pitch_rad)
    a = points_world[..., 1] + z_ref * cos_p
    b = points_world[..., 2] + z_floor
    cam = np.empty_like(points_world, dtype=np.float32)
    cam[..., 0] = points_world[..., 0]
    cam[..., 1] = -a * sin_p - b * cos_p
    cam[..., 2] = a * cos_p - b * sin_p
    return cam


def _make_support_calib(
    *,
    floor_verified: bool = True,
    floor_confidence: float = 0.85,
    pitch_deg: float = 20.0,
) -> _WorldCalibration:
    pitch_rad = math.radians(pitch_deg)
    z_ref = 1.0
    z_floor = -0.45
    return _WorldCalibration(
        z_ref=z_ref,
        z_floor=z_floor,
        depth_lo=0.85,
        depth_hi=1.15,
        pitch_rad=pitch_rad,
        cam_pos=(0.0, -z_ref * math.cos(pitch_rad), -z_floor),
        fov_y_deg=45.0,
        floor_confidence=floor_confidence,
        floor_verified=floor_verified,
    )


def _make_raised_platform_frame(
    calib: _WorldCalibration,
    *,
    platform_z_m: float = 0.09,
    has_real_bg: bool = True,
    include_platform: bool = True,
) -> _FrameData:
    """Build a synthetic frame with tabletop z=0.0 and optional horizontal platform at platform_z_m."""
    height, width = 80, 80
    # Dense world grid around object center (0.0, 0.0) covering [-0.16, +0.16] in X and Y.
    xs = np.linspace(-0.16, 0.16, width, dtype=np.float32)
    ys = np.linspace(-0.16, 0.16, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.zeros((height, width), dtype=np.float32)

    fg = np.zeros((height, width), dtype=bool)
    fg[34:46, 34:46] = True  # Central object footprint (~0.05 m x 0.05 m)

    if include_platform:
        # Raised horizontal platform (~0.14 m x 0.14 m) surrounding the object footprint.
        platform = (np.abs(gx) <= 0.07) & (np.abs(gy) <= 0.07) & (~fg)
        gz[platform] = platform_z_m
    gz[fg] = platform_z_m + 0.04  # Object center above platform

    world_pts = np.stack((gx, gy, gz), axis=-1)
    pts_cam = _world_to_camera_points(world_pts, calib.z_ref, calib.z_floor, calib.pitch_rad)

    # Exact upward world normal (0, 0, +1) rotated into camera coords: (0, -cos(p), -sin(p)).
    cos_p = math.cos(calib.pitch_rad)
    sin_p = math.sin(calib.pitch_rad)
    normals_cam = np.broadcast_to(
        np.array([0.0, -cos_p, -sin_p], dtype=np.float32),
        (height, width, 3),
    ).copy()
    return _FrameData(
        points_cam=pts_cam,
        valid=np.ones((height, width), dtype=bool),
        fg=fg,
        normals_cam=normals_cam,
        fov_y_deg=45.0,
        has_real_bg=has_real_bg,
    )


def test_support_evidence_tabletop_plane_observed() -> None:
    """Entity resting on a verified tabletop returns OBSERVED with source='tabletop_plane'."""
    calib = _make_support_calib(floor_verified=True, floor_confidence=0.85)
    extents = (0.08, 0.08, 0.10)  # half_z = 0.05 -> z_bottom = 0.005 m
    traj = [(f, (0.02, -0.01, 0.055)) for f in range(5)]

    evidence = _estimate_instance_support_evidence(
        "box_a",
        traj,
        extents,
        {"box_a": traj},
        {"box_a": extents},
        {},
        calib,
        fps=10.0,
    )
    assert evidence.state == SupportState.OBSERVED
    assert evidence.source == "tabletop_plane"
    assert evidence.confidence == pytest.approx(0.85)
    assert evidence.surface_z_m == pytest.approx(0.0)


def test_support_evidence_tracked_entity_support_observed() -> None:
    """Stacked entity resting on top of another tracked entity returns tracked_entity_support."""
    calib = _make_support_calib(floor_verified=True, floor_confidence=0.85)
    base_ext = (0.12, 0.12, 0.10)  # z in [0.00, 0.10]
    top_ext = (0.06, 0.06, 0.08)  # z in [0.105, 0.185] -> 5 mm above base top
    base_traj = [(f, (0.0, 0.0, 0.05)) for f in range(5)]
    top_traj = [(f, (0.01, -0.01, 0.145)) for f in range(5)]
    all_trajs = {"base_box": base_traj, "top_box": top_traj}
    all_extents = {"base_box": base_ext, "top_box": top_ext}

    top_ev = _estimate_instance_support_evidence(
        "top_box", top_traj, top_ext, all_trajs, all_extents, {}, calib, fps=10.0
    )
    base_ev = _estimate_instance_support_evidence(
        "base_box", base_traj, base_ext, all_trajs, all_extents, {}, calib, fps=10.0
    )
    assert base_ev.state == SupportState.OBSERVED
    assert base_ev.source == "tabletop_plane"
    assert top_ev.state == SupportState.OBSERVED
    assert top_ev.source == "tracked_entity_support"
    assert top_ev.supporting_entity_id == "base_box"
    assert top_ev.confidence == pytest.approx(0.8)
    assert top_ev.surface_z_m == pytest.approx(0.10, abs=1e-4)


def test_support_evidence_local_background_raised_platform_observed() -> None:
    """Stationary object on a real-background z=0.09 m platform returns local_background_surface."""
    calib = _make_support_calib(floor_verified=True, floor_confidence=0.90, pitch_deg=20.0)
    extents = (0.06, 0.06, 0.08)  # half_z = 0.04 -> z_bottom = 0.09 m
    traj = [(f, (0.0, 0.0, 0.13)) for f in range(6)]
    frames = {
        f: _make_raised_platform_frame(
            calib, platform_z_m=0.09, has_real_bg=True, include_platform=True
        )
        for f in range(6)
    }

    evidence = _estimate_instance_support_evidence(
        "gingerbread",
        traj,
        extents,
        {"gingerbread": traj},
        {"gingerbread": extents},
        frames,
        calib,
        fps=10.0,
    )
    assert evidence.state == SupportState.OBSERVED
    assert evidence.source == "local_background_surface"
    assert evidence.confidence >= 0.5
    assert evidence.surface_z_m is not None
    assert abs(evidence.surface_z_m - 0.09) < 0.01


def test_support_evidence_elevated_stationary_without_observed_surface_is_unknown() -> None:
    """Hovering stationary object without real horizontal background support must stay UNKNOWN."""
    calib = _make_support_calib(floor_verified=True, floor_confidence=0.85, pitch_deg=20.0)
    extents = (0.06, 0.06, 0.08)  # z_bottom = 0.16 m
    traj = [(f, (0.0, 0.0, 0.20)) for f in range(5)]

    # Case 1: Real background shows only the far-below tabletop at z=0.0 m (no platform under object).
    frames_no_platform = {
        f: _make_raised_platform_frame(
            calib, platform_z_m=0.09, has_real_bg=True, include_platform=False
        )
        for f in range(5)
    }
    ev_occluded = _estimate_instance_support_evidence(
        "pear",
        traj,
        extents,
        {"pear": traj},
        {"pear": extents},
        frames_no_platform,
        calib,
        fps=10.0,
    )
    assert ev_occluded.state == SupportState.UNKNOWN
    assert ev_occluded.source == "unobserved_support_region"
    assert ev_occluded.confidence == 0.0

    # Case 2: No real background RGBA (has_real_bg=False) must NOT fabricate a local bg plane.
    frames_synthetic_bg = {
        f: _make_raised_platform_frame(
            calib, platform_z_m=0.16, has_real_bg=False, include_platform=True
        )
        for f in range(5)
    }
    ev_no_bg = _estimate_instance_support_evidence(
        "pear",
        traj,
        extents,
        {"pear": traj},
        {"pear": extents},
        frames_synthetic_bg,
        calib,
        fps=10.0,
    )
    assert ev_no_bg.state == SupportState.UNKNOWN
    assert ev_no_bg.source == "unobserved_support_region"
    assert ev_no_bg.confidence == 0.0

    # Case 3: Constant-velocity lowering (e.g., hand lowering object) is NOT free-fall -> UNKNOWN.
    lowering_traj = [(f, (0.0, 0.0, 0.25 - 0.02 * f)) for f in range(5)]
    ev_lowering = _estimate_instance_support_evidence(
        "pear",
        lowering_traj,
        extents,
        {"pear": lowering_traj},
        {"pear": extents},
        frames_no_platform,
        calib,
        fps=10.0,
    )
    assert ev_lowering.state == SupportState.UNKNOWN


def test_support_evidence_free_fall_trajectory_disproved() -> None:
    """Elevated trajectory with gravity free-fall acceleration returns DISPROVED."""
    calib = _make_support_calib(floor_verified=True, floor_confidence=0.85)
    extents = (0.06, 0.06, 0.06)
    fps = 10.0

    # Pure gravitational free-fall: z(t) = 0.60 - 0.5 * 9.81 * t^2
    fall_traj = [(f, (0.0, 0.0, 0.60 - 0.5 * 9.81 * ((f / fps) ** 2))) for f in range(4)]
    ev_free_fall = _estimate_instance_support_evidence(
        "dropped_ball",
        fall_traj,
        extents,
        {"dropped_ball": fall_traj},
        {"dropped_ball": extents},
        {},
        calib,
        fps=fps,
    )
    assert ev_free_fall.state == SupportState.DISPROVED
    assert ev_free_fall.source == "observed_free_fall"
    assert ev_free_fall.confidence == pytest.approx(0.85)

    # Sustained downward accelerating drop with a_z = -4.0 m/s^2 and dz <= -0.04 m.
    accel_drop_traj = [(f, (0.0, 0.0, 0.50 - 0.5 * 4.0 * ((f / fps) ** 2))) for f in range(4)]
    ev_accel_drop = _estimate_instance_support_evidence(
        "falling_block",
        accel_drop_traj,
        extents,
        {"falling_block": accel_drop_traj},
        {"falling_block": extents},
        {},
        calib,
        fps=fps,
    )
    assert ev_accel_drop.state == SupportState.DISPROVED
    assert ev_accel_drop.source == "observed_free_fall"
    assert ev_accel_drop.confidence == pytest.approx(0.85)


def test_support_evidence_never_mutates_3d_trajectory_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Support evidence extraction must leave 3D trajectories strictly unmodified."""
    calib = _make_support_calib(floor_verified=True, floor_confidence=0.85, pitch_deg=15.0)
    extents = (0.06, 0.06, 0.08)
    orig_traj = [(0, (0.02, -0.03, 0.14)), (1, (0.02, -0.03, 0.14)), (2, (0.02, -0.03, 0.14))]
    traj_copy = list(orig_traj)
    all_trajs = {"obj_0": traj_copy}
    frames = {
        f: _make_raised_platform_frame(
            calib, platform_z_m=0.10, has_real_bg=True, include_platform=True
        )
        for f in range(3)
    }

    ev = _estimate_instance_support_evidence(
        "obj_0", traj_copy, extents, all_trajs, {"obj_0": extents}, frames, calib, fps=10.0
    )
    assert ev.state == SupportState.OBSERVED
    assert traj_copy == orig_traj

    # End-to-end MoGe2DepthEstimator.estimate populates support_evidence_by_instance without
    # altering positions_3d_by_instance or breaking exact pinhole ray consistency.
    height, width = 80, 80
    pts_cam = _make_tabletop_points(height, width, pitch_deg=15.0, plane_offset=0.45)
    fg = np.zeros((height, width), dtype=bool)
    fg[34:50, 32:48] = True
    # Stand the foreground object upright on the tabletop at its bottom-edge depth so z_bottom ~= 0.
    z_obj = float(pts_cam[50, 40, 2])
    fy_px = height / (2.0 * math.tan(math.radians(45.0) * 0.5))
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    pts_cam[fg, 0] = (xx[fg] + 0.5 - width * 0.5) * z_obj / fy_px
    pts_cam[fg, 1] = (yy[fg] + 0.5 - height * 0.5) * z_obj / fy_px
    pts_cam[fg, 2] = z_obj
    normals_cam = _estimate_normals_from_points(pts_cam)
    rng = np.random.default_rng(19)
    rgba_frames = []
    mask_paths: dict[int, Path] = {}
    for fidx in range(3):
        rgba = rng.integers(40, 210, size=(height, width, 4), dtype=np.uint8)
        rgba[..., 3] = 0
        rgba[fg, 3] = 255
        rgba_frames.append(rgba)
        mask_paths[fidx] = _save_mask(tmp_path / "masks" / f"e0_{fidx}.png", fg)

    case = _make_case(tmp_path, rgba_frames)
    tracks = InstanceTrackBundle(
        cutoff_frame=3,
        frame_indices=[0, 1, 2],
        instance_ids=["entity_0"],
        visibility_by_instance={"entity_0": [1.0, 1.0, 1.0]},
        area_ratio_by_instance={"entity_0": [1.0, 1.0, 1.0]},
        mask_paths_by_instance={"entity_0": mask_paths},
        best_frame_by_instance={"entity_0": 0},
    )
    est = MoGe2DepthEstimator()
    monkeypatch.setattr(
        est,
        "_infer_frame",
        lambda _p: _FrameData(
            points_cam=pts_cam.copy(),
            valid=np.ones((height, width), dtype=bool),
            fg=fg.copy(),
            normals_cam=normals_cam.copy(),
            fov_y_deg=45.0,
            has_real_bg=True,
        ),
    )
    bundle = est.estimate(case, tracks=tracks)
    assert "entity_0" in bundle.support_evidence_by_instance
    assert bundle.support_evidence_by_instance["entity_0"].state == SupportState.OBSERVED
    assert bundle.support_evidence_by_instance["entity_0"].source == "tabletop_plane"

    # Re-project every trajectory center back to pixel space: ray consistency stays exact!
    for _, pos in bundle.positions_3d_by_instance["entity_0"]:
        u_got, v_got = _project_world_to_pixel(pos, bundle.camera, height, width)
        assert abs(u_got - 40.0) < 0.05
        assert abs(v_got - 42.0) < 0.05


def test_support_evidence_free_fall_followed_by_long_tabletop_rest_stays_disproved() -> None:
    """Post-landing tabletop majority frames must never mask a preceding observed free-fall."""
    from real2sim_layered.schemas import EntitySpec, FactorizedSceneIR, KeyframePose, PartSpec
    from real2sim_layered.tools.vlm import infer_entity_support_state

    calib = _make_support_calib(floor_verified=True, floor_confidence=0.85)
    extents = (0.04, 0.04, 0.02)
    zs = [0.35, 0.301, 0.154, 0.01, 0.01, 0.01, 0.01, 0.01]
    traj = [(idx, (0.0, 0.0, z)) for idx, z in enumerate(zs)]

    ev = _estimate_instance_support_evidence(
        "falling_brick",
        traj,
        extents,
        {"falling_brick": traj},
        {"falling_brick": extents},
        {},
        calib,
        fps=10.0,
    )
    assert ev.state == SupportState.DISPROVED
    assert ev.source == "observed_free_fall"

    entity = EntitySpec(
        entity_id="falling_brick",
        label="brick",
        parts=[PartSpec(part_id="brick", label="brick", size_m=extents)],
        keyframes=[KeyframePose(frame_idx=idx, position=(0.0, 0.0, z)) for idx, z in enumerate(zs)],
    )
    ir = FactorizedSceneIR(case_token="fall_rest", num_frames=len(zs), fps=10.0, entities=[entity])
    assert (
        infer_entity_support_state(
            entity,
            ir,
            floor_z_m=0.0,
            floor_confidence=0.85,
            depth_evidence=ev,
            fps=10.0,
        )
        == SupportState.DISPROVED
    )
