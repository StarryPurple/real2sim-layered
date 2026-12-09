"""Unit tests for Wave C Track E: masked SSIM, frame-0 camera align, 3D metrics, shadows, artifacts."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import imageio
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real2sim_layered.eval.artifacts import (
    CaseStageArtifacts,
    ExtraMediaInputs,
    composite_rgba_on_studio_bg,
    export_case_artifacts,
    export_real_bg_composite_video_mp4,
)
from real2sim_layered.eval.camera_align import (
    align_eval_camera_frame0,
    compute_frame0_and_dynamic_iou,
)
from real2sim_layered.eval.dual_track import (
    DualTrackRunMeta,
    assemble_dual_track_report,
    format_dual_track_markdown,
)
from real2sim_layered.eval.metrics import compute_masked_ssim, evaluate_multiview_rgba
from real2sim_layered.eval.metrics_3d import (
    apply_sim3,
    compute_chamfer_and_fscore,
    evaluate_3d_sequence,
    fit_frame0_sim3,
    load_ply_xyz,
)
from real2sim_layered.schemas import (
    ActivationMode,
    BackendArtifact,
    CameraDepthBundle,
    CameraSpec,
    EntitySpec,
    FactorizedSceneIR,
    Geometry3DMetrics,
    InstanceTrackBundle,
    LiftedAssetBundle,
    MultiGranularityPartGraph,
    MvoikCase,
    PartSpec,
    PhysicalRegime,
)


def _render_synthetic_pinhole(
    cam: CameraSpec,
    spheres: list[tuple[np.ndarray, float, tuple[float, float, float]]],
) -> np.ndarray:
    """Fast pinhole rasterizer for asymmetric 3D sphere clusters -> (H, W, 4) float32 RGBA."""
    height, width = cam.height, cam.width
    rgba = np.zeros((height, width, 4), dtype=np.float32)
    zbuf = np.full((height, width), np.inf, dtype=np.float64)

    pos = np.asarray(cam.position, dtype=np.float64)
    target = np.asarray(cam.target, dtype=np.float64)
    up = np.asarray(cam.up, dtype=np.float64)
    fwd = target - pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, up)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    cam_up = np.cross(right, fwd)

    fy = 0.5 * height / math.tan(math.radians(cam.fov_deg) * 0.5)
    fx = fy
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5

    yy, xx = np.mgrid[0:height, 0:width]
    for center, radius, rgb in spheres:
        rel = center - pos
        depth = float(np.dot(rel, fwd))
        if depth <= 0.05:
            continue
        u = cx + fx * float(np.dot(rel, right)) / depth
        v = cy - fy * float(np.dot(rel, cam_up)) / depth
        rad_px = max(1.0, fy * radius / depth)
        mask = ((xx - u) ** 2 + (yy - v) ** 2) <= rad_px**2
        closer = mask & (depth < zbuf)
        if np.any(closer):
            zbuf[closer] = depth
            rgba[closer, :3] = rgb
            rgba[closer, 3] = 1.0
    return rgba


def _asymmetric_sphere_cluster(
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> list[tuple[np.ndarray, float, tuple[float, float, float]]]:
    delta = np.asarray(shift, dtype=np.float64)
    return [
        (np.array([0.0, 0.0, 0.08]) + delta, 0.09, (0.85, 0.25, 0.20)),
        (np.array([0.16, 0.0, 0.08]) + delta, 0.065, (0.20, 0.75, 0.30)),
        (np.array([0.0, 0.14, 0.21]) + delta, 0.055, (0.20, 0.40, 0.85)),
        (np.array([-0.10, -0.08, 0.15]) + delta, 0.05, (0.90, 0.75, 0.20)),
    ]


def _write_ascii_ply(path: Path, pts: np.ndarray) -> None:
    lines = [
        "ply",
        "format ascii 1.0",
        "comment synthetic test cloud",
        f"element vertex {len(pts)}",
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property uchar red",
        "end_header",
    ]
    lines.extend(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 0.0 128" for p in pts)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _write_binary_le_ply(path: Path, pts: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float f_dc_0\n"
        "property float opacity\n"
        "end_header\n"
    ).encode("ascii")
    payload = bytearray()
    for p in pts:
        payload.extend(struct.pack("<fffff", float(p[0]), float(p[1]), float(p[2]), 0.5, 1.0))
    path.write_bytes(header + bytes(payload))


def _make_asymmetric_cloud(n_points: int = 320, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Distinct extents along x (0.45), y (0.25), z (0.14) plus an asymmetric arm break all symmetries.
    arm_x = rng.uniform([0.0, -0.04, -0.03], [0.45, 0.04, 0.03], size=(n_points // 2, 3))
    arm_y = rng.uniform([-0.04, 0.0, -0.03], [0.05, 0.25, 0.04], size=(n_points // 3, 3))
    tip_z = rng.uniform(
        [0.30, 0.02, 0.02], [0.42, 0.12, 0.14], size=(n_points - len(arm_x) - len(arm_y), 3)
    )
    return np.vstack((arm_x, arm_y, tip_z))


def test_compute_masked_ssim_invariants_and_multiview_population() -> None:
    rng = np.random.default_rng(42)
    gt = np.zeros((48, 48, 4), dtype=np.float32)
    fg_pattern = rng.uniform(0.0, 1.0, size=(24, 24, 3)).astype(np.float32)
    gt[12:36, 12:36, :3] = fg_pattern
    gt[12:36, 12:36, 3] = 1.0

    # Identical frames -> exact 1.0
    assert compute_masked_ssim(gt, gt) == pytest.approx(1.0, abs=1e-6)

    # Inverted foreground -> strongly low SSIM (< 0.2)
    inverted = gt.copy()
    inverted[12:36, 12:36, :3] = 1.0 - fg_pattern
    assert compute_masked_ssim(inverted, gt) < 0.2

    # Background-only changes outside mask (both alpha==0 and sub-threshold alpha) -> still 1.0
    bg_changed = gt.copy()
    bg_changed[:12, :, :3] = 0.9
    bg_changed[:12, :, 3] = 0.0
    bg_changed[36:, :, :3] = 0.75
    bg_changed[36:, :, 3] = 0.2
    assert compute_masked_ssim(bg_changed, gt) == pytest.approx(1.0, abs=1e-6)

    # Both empty masks -> 1.0
    empty = np.zeros((24, 24, 4), dtype=np.float32)
    assert compute_masked_ssim(empty, empty) == pytest.approx(1.0)

    # evaluate_multiview_rgba populates ViewVisualMetrics.masked_ssim and mean_masked_ssim
    metrics = evaluate_multiview_rgba({"eval_0": [gt, bg_changed]}, {"eval_0": [gt, gt]})
    assert metrics.mean_masked_ssim == pytest.approx(1.0, abs=1e-6)
    assert metrics.per_view[0].masked_ssim == pytest.approx(1.0, abs=1e-6)


def test_align_eval_camera_frame0_recovers_pose_and_stays_frozen_over_dynamics() -> None:
    target = (0.02, 0.01, 0.12)
    true_az = math.radians(128.0)
    true_el = math.radians(27.0)
    true_r = 1.45
    true_pos = (
        target[0] + true_r * math.cos(true_el) * math.cos(true_az),
        target[1] + true_r * math.cos(true_el) * math.sin(true_az),
        target[2] + true_r * math.sin(true_el),
    )
    gt_cam = CameraSpec(
        name="eval_0",
        position=true_pos,
        target=target,
        fov_deg=48.0,
        width=80,
        height=64,
    )
    base_cam = CameraSpec(
        name="eval_0",
        position=(target[0] + 1.25, target[1], target[2] + 0.25),
        target=target,
        fov_deg=42.0,
        width=80,
        height=64,
    )

    scene_t0 = _asymmetric_sphere_cluster()
    gt_t0 = _render_synthetic_pinhole(gt_cam, scene_t0)

    aligned_cam, frame0_iou = align_eval_camera_frame0(
        gt_t0,
        lambda cam: _render_synthetic_pinhole(cam, scene_t0),
        base_cam,
        azimuth_steps=12,
        elevation_deg_candidates=(12.0, 24.0, 38.0),
    )
    assert frame0_iou > 0.85

    # Freeze aligned_cam across dynamic frames t=0..3 where GT moves but pred drifts/lags.
    gt_seq = [
        _render_synthetic_pinhole(gt_cam, _asymmetric_sphere_cluster((0.08 * t, 0.0, 0.0)))
        for t in range(4)
    ]
    pred_seq_exact = [
        _render_synthetic_pinhole(aligned_cam, _asymmetric_sphere_cluster((0.08 * t, 0.0, 0.0)))
        for t in range(4)
    ]
    pred_seq_drifted = [
        _render_synthetic_pinhole(aligned_cam, _asymmetric_sphere_cluster((0.0, 0.0, 0.0)))
        for _ in range(4)
    ]

    f0_exact, dyn_exact = compute_frame0_and_dynamic_iou(pred_seq_exact, gt_seq)
    f0_drift, dyn_drift = compute_frame0_and_dynamic_iou(pred_seq_drifted, gt_seq)
    assert f0_exact > 0.85
    assert dyn_exact is not None
    assert dyn_exact > 0.80
    assert f0_drift == pytest.approx(f0_exact)
    assert dyn_drift is not None
    assert dyn_drift < f0_drift - 0.15


def test_load_ply_xyz_ascii_and_binary_with_nan_filtering(tmp_path: Path) -> None:
    pts = _make_asymmetric_cloud(60, seed=5)
    pts_with_nan = np.vstack((pts, np.array([[np.nan, 0.0, 0.0], [1.0, np.inf, 0.0]])))

    ascii_path = tmp_path / "cloud_ascii.ply"
    bin_path = tmp_path / "cloud_bin.ply"
    _write_ascii_ply(ascii_path, pts_with_nan)
    _write_binary_le_ply(bin_path, pts_with_nan)

    loaded_ascii = load_ply_xyz(ascii_path, max_points=100)
    loaded_bin = load_ply_xyz(bin_path, max_points=100)
    assert loaded_ascii.shape == (60, 3)
    assert loaded_bin.shape == (60, 3)
    np.testing.assert_allclose(loaded_ascii, pts, atol=1e-5)
    np.testing.assert_allclose(loaded_bin, pts, atol=1e-5)

    subsampled = load_ply_xyz(bin_path, max_points=15)
    assert subsampled.shape == (15, 3)
    np.testing.assert_array_equal(subsampled, load_ply_xyz(bin_path, max_points=15))


def test_fit_frame0_sim3_and_evaluate_3d_sequence_detects_dynamic_drift(tmp_path: Path) -> None:
    base_cloud = _make_asymmetric_cloud(300, seed=19)
    gt_seq = [base_cloud + np.array([0.05 * t, -0.02 * t, 0.01 * t]) for t in range(4)]

    true_scale = 1.65
    true_rot = Rotation.from_euler("xyz", [32.0, -48.0, 118.0], degrees=True).as_matrix()
    true_trans = np.array([0.42, -0.75, 0.30], dtype=np.float64)

    # Inverse Sim(3) maps GT into arbitrary simulator coordinates, plus point permutation.
    rng = np.random.default_rng(7)
    pred_seq_exact: list[np.ndarray] = []
    for gt_pts in gt_seq:
        perm = rng.permutation(len(gt_pts))
        pred_pts = ((gt_pts[perm] - true_trans) / true_scale) @ true_rot
        pred_seq_exact.append(pred_pts)

    scale, rot, trans = fit_frame0_sim3(pred_seq_exact[0], gt_seq[0])
    assert scale > 0.0
    assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-5)

    aligned0 = apply_sim3(pred_seq_exact[0], scale, rot, trans)
    scene_diag = float(np.linalg.norm(gt_seq[0].max(axis=0) - gt_seq[0].min(axis=0)))
    ch0, f5_0, f10_0 = compute_chamfer_and_fscore(aligned0, gt_seq[0], scene_diag=scene_diag)
    assert ch0 < 0.02
    assert f5_0 > 0.95
    assert f10_0 > 0.95

    # Evaluate against actual binary PLY files on disk.
    ply_paths: list[Path] = []
    for t, gt_pts in enumerate(gt_seq):
        ply_path = tmp_path / f"gt_{t:04d}.ply"
        _write_binary_le_ply(ply_path, gt_pts)
        ply_paths.append(ply_path)

    exact_metrics = evaluate_3d_sequence(pred_seq_exact, ply_paths)
    assert exact_metrics.num_frames == 4
    assert exact_metrics.frame0_align_chamfer < 0.02
    assert exact_metrics.chamfer_l2_norm < 0.02
    assert exact_metrics.fscore_5pct > 0.95
    assert exact_metrics.fscore_10pct > 0.95
    assert exact_metrics.dynamic_centroid_drift_norm < 0.02

    # Deliberate drift on t >= 1 MUST increase chamfer and centroid drift (frame-0 Sim(3) frozen!).
    pred_seq_drifted = [pred_seq_exact[0]] + [
        pred_seq_exact[t] + np.array([0.08 * t, 0.0, 0.0]) for t in range(1, 4)
    ]
    drifted_metrics = evaluate_3d_sequence(pred_seq_drifted, gt_seq)
    assert drifted_metrics.frame0_align_chamfer < 0.02
    assert drifted_metrics.chamfer_l2_norm > exact_metrics.chamfer_l2_norm + 0.08
    assert drifted_metrics.dynamic_centroid_drift_norm > 0.15

    # Explicit pre-locked frame0_sim3 (e.g., Track B tail scoring) must be respected without refitting.
    tail_metrics = evaluate_3d_sequence(
        pred_seq_drifted[2:], gt_seq[2:], frame0_sim3=(scale, rot, trans)
    )
    assert tail_metrics.num_frames == 2
    assert tail_metrics.chamfer_l2_norm > 0.15


def test_shadow_compositing_and_generic_backend_artifact_export(tmp_path: Path) -> None:
    rgba = np.zeros((16, 16, 4), dtype=np.float32)
    rgba[4:10, 4:10] = (0.8, 0.2, 0.1, 1.0)  # Opaque foreground
    rgba[10:12, 4:10] = (0.8, 0.2, 0.1, 0.5)  # Semi-transparent foreground
    shadow = np.ones((16, 16), dtype=np.float32)
    shadow[:, 8:] = 0.5  # Right half in shadow

    bg = (0.8, 0.8, 0.8)
    unshaded = composite_rgba_on_studio_bg(rgba, bg)
    shaded = composite_rgba_on_studio_bg(rgba, bg, shadow_transmittance=shadow)

    # Opaque foreground pixels are 100% untouched even where shadow == 0.5.
    np.testing.assert_array_equal(shaded[4:10, 4:10], unshaded[4:10, 4:10])
    # Unshaded background left half is untouched.
    np.testing.assert_array_equal(shaded[0:4, 0:8], unshaded[0:4, 0:8])
    # Shaded background right half darkens proportionally to shadow_transmittance (0.8 * 0.5 = 0.4).
    expected_dark_bg = np.rint(np.array(bg) * 0.5 * 255).astype(np.uint8)
    np.testing.assert_array_equal(shaded[0, 12], expected_dark_bg)
    # Semi-transparent edge blends foreground with darkened background.
    expected_semi = np.rint(
        (
            np.array([0.8, 0.2, 0.1], dtype=np.float32) * np.float32(0.5)
            + np.array(bg, dtype=np.float32) * np.float32(0.5) * np.float32(0.5)
        )
        * np.float32(255.0)
    ).astype(np.uint8)
    np.testing.assert_array_equal(shaded[10, 8], expected_semi)

    # Real background composite with shadows encodes cleanly and darkens background.
    static_bg = np.full((16, 16, 3), 200, dtype=np.uint8)
    real_bg_shaded = export_real_bg_composite_video_mp4(
        [rgba, rgba],
        static_bg,
        tmp_path / "shaded_real_bg.mp4",
        shadow_transmittance=[shadow, shadow],
    )
    reader = imageio.get_reader(real_bg_shaded, format="FFMPEG")
    with reader:
        decoded = list(reader.iter_data())
    assert len(decoded) == 2
    assert float(decoded[0][0:4, 10:15].mean()) < float(decoded[0][0:4, 0:5].mean()) - 40.0

    # export_case_artifacts persists BackendArtifacts safely and keeps backward-compatible mjcf_xml.
    ir = FactorizedSceneIR(
        case_token="tok_art",
        num_frames=2,
        entities=[
            EntitySpec(entity_id="box", label="box", parts=[PartSpec(part_id="box_p", label="box")])
        ],
    )
    stages = CaseStageArtifacts(
        tracks=InstanceTrackBundle(cutoff_frame=2),
        depth=CameraDepthBundle(estimator_id="test"),
        assets=LiftedAssetBundle(lifter_id="test"),
        part_graph=MultiGranularityPartGraph(decomposer_id="test"),
        ir_initial=ir,
        ir_final=ir,
        revisions=[],
        execution_result={"ok": True},
    )
    case = MvoikCase(
        case_id="0004_brick_fall_1",
        regime=PhysicalRegime.RIGID,
        input_dir=tmp_path / "in",
        eval_gt_dir=tmp_path / "gt",
        input_frames=[tmp_path / "0000.png", tmp_path / "0001.png"],
        eval_views={"eval_0": [tmp_path / "0000.png", tmp_path / "0001.png"]},
        num_frames=2,
        width=16,
        height=16,
    )
    report = assemble_dual_track_report(
        case,
        method_tag="test",
        committed_modes={"box": ActivationMode.L3_AUTONOMOUS},
        recon_pred_by_view={"input": [rgba, rgba], "eval_0": [rgba, rgba]},
        recon_gt_by_view={"input": [rgba, rgba], "eval_0": [rgba, rgba]},
    )
    paths = export_case_artifacts(
        tmp_path / "case_out",
        stages=stages,
        report=report,
        gt_views={"input": [rgba, rgba], "eval_0": [rgba, rgba]},
        pred_views={"input": [rgba, rgba], "eval_0": [rgba, rgba]},
        mjcf_xml=None,
        extra_media=ExtraMediaInputs(
            static_bg_rgb=static_bg,
            shadow_transmittance={"input": [shadow, shadow], "eval_0": [shadow, shadow]},
            backend_artifacts=(
                BackendArtifact(
                    name="scene.mjcf.xml",
                    media_type="application/xml",
                    content="<mujoco model='test'/>",
                ),
                BackendArtifact(
                    name="../escape_attempt/solver_state.json",
                    media_type="application/json",
                    content='{"solver": "generic"}',
                ),
            ),
        ),
    )
    assert paths.mjcf_xml is not None
    assert paths.mjcf_xml == paths.sim_dir / "scene.xml"
    assert paths.mjcf_xml.read_text(encoding="utf-8") == "<mujoco model='test'/>"
    assert (paths.sim_dir / "scene.mjcf.xml").read_text(
        encoding="utf-8"
    ) == "<mujoco model='test'/>"
    assert (paths.sim_dir / "solver_state.json").read_text(
        encoding="utf-8"
    ) == '{"solver": "generic"}'
    assert not (paths.sim_dir.parent / "escape_attempt").exists()
    assert paths.real_bg_composite_video_mp4 is not None
    assert paths.real_bg_composite_video_mp4.is_file()


def test_assemble_dual_track_report_populates_ssim_camera_mode_and_3d_metrics() -> None:
    frame = np.zeros((32, 32, 4), dtype=np.float32)
    frame[8:24, 8:24] = (0.3, 0.7, 0.5, 1.0)
    case = MvoikCase(
        case_id="0005_brick_fall_2",
        regime=PhysicalRegime.RIGID,
        input_dir=Path("/tmp/in"),
        eval_gt_dir=Path("/tmp/gt"),
        input_frames=[Path("/tmp/0000.png"), Path("/tmp/0001.png")],
        eval_views={"eval_0": [Path("/tmp/0000.png"), Path("/tmp/0001.png")]},
        num_frames=2,
        width=32,
        height=32,
    )
    geom = Geometry3DMetrics(
        chamfer_l2_norm=0.032,
        fscore_5pct=0.88,
        fscore_10pct=0.97,
        dynamic_centroid_drift_norm=0.014,
        frame0_align_chamfer=0.018,
        num_frames=2,
    )
    report = assemble_dual_track_report(
        case,
        method_tag="layered",
        committed_modes={"brick": ActivationMode.L3_AUTONOMOUS},
        recon_pred_by_view={"input": [frame, frame], "eval_0": [frame, frame]},
        recon_gt_by_view={"input": [frame, frame], "eval_0": [frame, frame]},
        meta=DualTrackRunMeta(
            backend_id="mujoco",
            eval_camera_mode="frame0_aligned",
            eval_frame0_align_iou=0.92,
            eval_dynamic_iou=0.84,
            geometry_3d=geom,
            wall_time_s=1.25,
        ),
    )

    assert report.input_view_ssim == pytest.approx(1.0, abs=1e-6)
    assert report.recon_masked_ssim == pytest.approx(1.0, abs=1e-6)
    assert report.eval_camera_mode == "frame0_aligned"
    assert report.eval_frame0_align_iou == pytest.approx(0.92)
    assert report.eval_dynamic_iou == pytest.approx(0.84)
    assert report.geometry_3d == geom

    md = format_dual_track_markdown([report])
    lines = md.splitlines()
    assert len(lines) == 3
    pipes = [line.replace(r"\|", "").count("|") for line in lines]
    assert len(set(pipes)) == 1
    assert "0.032 / 0.88" in md
    assert "1.000" in md


def test_masked_ssim_is_mask_size_invariant_on_constant_foreground() -> None:
    """Normalized masked SSIM must not suffer zero-padded boundary variance bias on small masks."""
    full_pred = np.ones((32, 32, 4), dtype=np.float32)
    full_pred[..., :3] = 0.8
    full_gt = np.ones((32, 32, 4), dtype=np.float32)
    full_gt[..., :3] = 0.4
    ssim_full = compute_masked_ssim(full_pred, full_gt)

    small_pred = np.zeros((32, 32, 4), dtype=np.float32)
    small_pred[14:17, 14:17, :3] = 0.8
    small_pred[14:17, 14:17, 3] = 1.0
    small_gt = np.zeros((32, 32, 4), dtype=np.float32)
    small_gt[14:17, 14:17, :3] = 0.4
    small_gt[14:17, 14:17, 3] = 1.0
    ssim_small = compute_masked_ssim(small_pred, small_gt)

    assert ssim_small == pytest.approx(ssim_full, abs=1e-4)


def test_3d_eval_frame0_scale_locked_and_tail_only_drift_measured() -> None:
    """Degenerate frame-0 scale never peeks at future frames; 1-frame tail drift is measured."""
    singleton_f0 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    future_small = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    future_huge = future_small * 100.0
    m_small = evaluate_3d_sequence([singleton_f0, future_small], [singleton_f0, future_small])
    m_huge = evaluate_3d_sequence([singleton_f0, future_huge], [singleton_f0, future_huge])
    assert m_small.frame0_align_chamfer == pytest.approx(m_huge.frame0_align_chamfer, abs=1e-9)

    base = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    shifted = base + np.array([2.0, 2.0, 2.0], dtype=np.float64)
    tail_metrics = evaluate_3d_sequence(
        [shifted],
        [base],
        frame0_sim3=(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)),
        scene_diag=1.0,
        start_frame_idx=8,
    )
    assert tail_metrics.frame0_align_chamfer == pytest.approx(0.0)
    assert tail_metrics.dynamic_centroid_drift_norm > 3.0
