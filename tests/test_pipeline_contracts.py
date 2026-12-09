"""Track I end-to-end integration tests: ObservationScope, cache isolation, and engine-agnostic CLI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
from PIL import Image

from real2sim_layered import cli
from real2sim_layered.cli import (
    ReconstructionOptions,
    reconstruct_case_pipeline,
    reconstruct_prefix_forecast,
)
from real2sim_layered.schemas import (
    MvoikCase,
    PhysicalRegime,
    PipelineProfile,
    ReasonerProfile,
)
from real2sim_layered.tools import (
    build_evaluation_bundle,
    build_observation_scope,
    compute_prefix_content_sha256,
    load_case,
    truncate_case_prefix,
)


def _write_png(path: Path, rgba: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(path)
    return path


def _write_ascii_ply(path: Path, pts: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    body = "".join(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n" for p in pts)
    path.write_text(header + body, encoding="utf-8")
    return path


def _build_synthetic_mvoik_dataset(root: Path, case_id: str = "0005_brick_fall_2") -> MvoikCase:
    n_frames = 10
    h, w = 48, 64
    for t in range(n_frames):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        y0 = 8 + t * 2
        rgba[y0 : y0 + 14, 22:38] = (200, 60, 50, 255)
        _write_png(root / "with_gt" / "input" / case_id / f"{t:05d}.png", rgba)
        _write_png(root / "with_gt" / "eval_gt" / case_id / "eval_0" / f"{t:05d}.png", rgba)
        pts = np.array(
            [
                [-0.04, -0.04, 0.04 + 0.01 * (n_frames - t)],
                [0.04, -0.04, 0.04 + 0.01 * (n_frames - t)],
                [0.04, 0.04, 0.12 + 0.01 * (n_frames - t)],
                [-0.04, 0.04, 0.12 + 0.01 * (n_frames - t)],
            ],
            dtype=np.float32,
        )
        _write_ascii_ply(root / "with_gt_gaussian_ls" / case_id / f"{t:05d}.ply", pts)
    return load_case(root, case_id)


def _smoke_profile(*, pose_tracker: str = "identity") -> PipelineProfile:
    return PipelineProfile(
        profile_name=f"smoke_{pose_tracker}",
        mask_tracker="alpha_cc",
        depth_camera="canonical_floor",
        asset_lifter="procedural_proxy",
        part_decomposer="passthrough",
        pose_tracker=pose_tracker,
        reasoner=ReasonerProfile(plugin_id="heuristic_factorized", max_refinement_rounds=1),
        physics_backend="mujoco",
        visual_renderer="mujoco_egl",
    )


def test_observation_scope_and_evaluation_bundle_strict_separation(tmp_path: Path) -> None:
    case = _build_synthetic_mvoik_dataset(tmp_path / "ds")
    assert len(case.gt_ply_frames) == 10

    scope = build_observation_scope(case, cutoff_frame=8)
    eval_bundle = build_evaluation_bundle(case)

    assert scope.visible_frame_count == 8
    assert len(scope.visible_frame_paths) == 8
    assert scope.case_token == "clip_0005"
    assert not hasattr(scope, "eval_gt_dir")
    assert not hasattr(scope, "eval_views")
    assert not hasattr(scope, "gt_ply_frames")
    assert len(eval_bundle.gt_ply_frames) == 10
    assert "eval_0" in eval_bundle.eval_views

    # Corrupt tail frame bytes -> ObservationScope prefix_sha256 is invariant.
    tail_frame = case.input_frames[9]
    orig_bytes = tail_frame.read_bytes()
    tail_frame.write_bytes(orig_bytes[::-1])
    assert build_observation_scope(case, cutoff_frame=8).prefix_sha256 == scope.prefix_sha256

    # Corrupt visible prefix frame bytes -> prefix_sha256 changes immediately.
    case.input_frames[0].write_bytes(case.input_frames[0].read_bytes() + b"x")
    assert build_observation_scope(case, cutoff_frame=8).prefix_sha256 != scope.prefix_sha256

    # truncate_case_prefix drops both eval_views and gt_ply_frames.
    truncated, cutoff = truncate_case_prefix(case, 0.8)
    assert cutoff == 8
    assert truncated.eval_views == {}
    assert truncated.gt_ply_frames == []


def test_track_b_cold_and_warm_cache_invariance_to_tail_eval_and_ply_corruption(
    tmp_path: Path,
) -> None:
    case = _build_synthetic_mvoik_dataset(tmp_path / "ds")
    profile = _smoke_profile(pose_tracker="identity")
    cache_dir = tmp_path / "shared_cache"
    opts = ReconstructionOptions(
        num_steps=20,
        max_frames=6,
        no_render=True,
        asset_cache_dir=cache_dir,
    )

    # 1. Cold-cache clean run.
    stages_clean, _ = reconstruct_prefix_forecast(case, profile, opts, tmp_path / "run_cold_clean")
    clean_sha = compute_prefix_content_sha256(case.input_frames[:8])

    # 2. Corrupt tail input frames [8:], ALL eval_views, and ALL gt_ply_frames.
    for path in [*case.input_frames[8:], *case.eval_views["eval_0"], *case.gt_ply_frames]:
        path.write_bytes(b"CORRUPTED_TAIL_OR_GT_PAYLOAD")

    # 3. Warm-cache corrupted run must hit exact same content-addressed prefix cache & stay bit-identical.
    stages_warm_corrupt, _ = reconstruct_prefix_forecast(
        case, profile, opts, tmp_path / "run_warm_corrupt"
    )
    assert stages_warm_corrupt.ir_final.model_dump_json() == stages_clean.ir_final.model_dump_json()

    # 4. Cold-cache corrupted run (fresh empty cache dir) must ALSO remain bit-identical.
    opts_cold2 = ReconstructionOptions(
        num_steps=20,
        max_frames=6,
        no_render=True,
        asset_cache_dir=tmp_path / "fresh_cache_corrupt",
    )
    stages_cold_corrupt, _ = reconstruct_prefix_forecast(
        case, profile, opts_cold2, tmp_path / "run_cold_corrupt"
    )
    assert stages_cold_corrupt.ir_final.model_dump_json() == stages_clean.ir_final.model_dump_json()
    assert compute_prefix_content_sha256(case.input_frames[:8]) == clean_sha


def test_cli_uses_backend_protocol_and_exports_generic_artifacts_and_3d_metrics(
    tmp_path: Path,
) -> None:
    # Verify cli.py never imports MuJoCoBackend directly.
    cli_src = inspect.getsource(cli)
    assert "MuJoCoBackend" not in cli_src

    case = _build_synthetic_mvoik_dataset(tmp_path / "ds")
    profile = _smoke_profile(pose_tracker="native_so3")
    run = reconstruct_case_pipeline(
        case,
        profile,
        tmp_path / "out_case",
        options=ReconstructionOptions(
            num_steps=20,
            max_frames=4,
            skip_track_b=True,
            asset_cache_dir=tmp_path / "cache",
        ),
    )
    assert run.report.case_id == case.case_id
    assert run.report.regime == PhysicalRegime.RIGID
    assert run.report.geometry_3d is not None
    assert run.report.geometry_3d.num_frames == 4
    assert run.report.recon_masked_ssim is not None
    assert run.artifacts.mjcf_xml is not None
    assert run.artifacts.mjcf_xml.is_file()
    assert "scene.mjcf.xml" in run.artifacts.backend_artifacts
    assert run.artifacts.backend_artifacts["scene.mjcf.xml"].is_file()
