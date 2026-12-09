"""Real CPU simulation, EGL rendering, H.264 decoding, and prefix isolation checks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import imageio
import numpy as np
import pytest
import yaml
from PIL import Image

from real2sim_layered.cli import main
from real2sim_layered.eval import (
    CaseArtifactPaths,
    composite_rgba_on_studio_bg,
    export_comparison_video_mp4,
    export_rgba_video_mp4,
)

CASE_ID = "0004_brick_fall_1"
PROFILE = Path("configs/profiles/smoke_cpu_mujoco.yaml").resolve()
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    directories = [root / "with_gt" / "input" / CASE_ID]
    directories.extend(
        root / "with_gt" / "eval_gt" / CASE_ID / f"eval_{index}" for index in range(4)
    )
    for directory in directories:
        directory.mkdir(parents=True)
        for index in range(10):
            rgba = np.zeros((49, 65, 4), dtype=np.uint8)
            rgba[5 + index : 17 + index, 25:39] = (180, 90, 40, 255)
            Image.fromarray(rgba).save(directory / f"{index:04d}.png")
    return root


def _run_cli(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "real2sim_layered.cli", *arguments],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "MUJOCO_GL": "egl"},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _assert_video(path: Path, expected_count: int) -> None:
    assert path.stat().st_size > 100
    reader = imageio.get_reader(path, format="FFMPEG")
    with reader:
        frames = list(reader.iter_data())
        metadata = reader.get_meta_data()
    assert len(frames) == expected_count
    assert metadata["codec"] == "h264"
    assert frames[0].dtype == np.uint8
    assert frames[0].shape[0] % 2 == 0
    assert frames[0].shape[1] % 2 == 0
    assert float(frames[0].std()) > 1


def test_validate_profile_passes(capsys: pytest.CaptureFixture[str]) -> None:
    main(["validate-profile", "--profile", str(PROFILE)])
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"] == "PASS"
    assert report["errors"] == []
    assert report["warnings"] == []
    assert report["skip_pose_aligner"] is False


@pytest.mark.parametrize("content", ["profile_name: broken", "[invalid yaml", "{}"])
def test_validate_malformed_profile_fails(tmp_path: Path, content: str) -> None:
    profile = tmp_path / "invalid.yaml"
    profile.write_text(content)
    with pytest.raises(SystemExit) as error:
        main(["validate-profile", "--profile", str(profile)])
    assert error.value.code == 1


@pytest.mark.parametrize(
    ("slot", "plugin"),
    [
        ("mask_tracker", "unknown"),
        ("mask_tracker", "canonical_floor"),
        ("physics_backend", "missing"),
    ],
)
def test_preflight_rejects_unknown_and_mismatched_slots(
    tmp_path: Path, slot: str, plugin: str, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = yaml.safe_load(PROFILE.read_text())
    payload[slot] = plugin
    profile = tmp_path / "bad_slot.yaml"
    profile.write_text(yaml.safe_dump(payload))
    with pytest.raises(SystemExit) as error:
        main(["validate-profile", "--profile", str(profile)])
    assert error.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"] == "BLOCK"
    assert report["errors"]


def test_reconstruct_case_exports_real_stages_and_media(dataset: Path, tmp_path: Path) -> None:
    output = tmp_path / "artifacts"
    process = _run_cli(
        [
            "reconstruct-case",
            "--profile",
            str(PROFILE),
            "--case",
            CASE_ID,
            "--dataset-root",
            str(dataset),
            "--out-dir",
            str(output),
            "--num-steps",
            "4",
            "--max-frames",
            "3",
        ]
    )
    assert process.returncode == 0, process.stdout + process.stderr
    root = output / CASE_ID
    paths = CaseArtifactPaths.model_validate_json((root / "artifact_paths.json").read_text())
    for directory in (
        paths.perception_dir,
        paths.assets_dir,
        paths.ir_dir,
        paths.sim_dir,
        paths.media_dir,
    ):
        assert directory.is_dir()
    for path in (
        paths.tracks_json,
        paths.depth_json,
        paths.assets_manifest_json,
        paths.part_graph_json,
        paths.ir_initial_json,
        paths.ir_final_json,
        paths.revisions_json,
        paths.execution_result_json,
    ):
        assert path.is_file()
        assert isinstance(json.loads(path.read_text()), (dict, list))
    assert paths.mjcf_xml is not None
    assert ElementTree.parse(paths.mjcf_xml).getroot().tag == "mujoco"
    from real2sim_layered.sim._mujoco import load_mjcf_model

    model = load_mjcf_model(paths.mjcf_xml.read_text())
    assert model.nbody > 1
    report = json.loads(paths.report_json.read_text())
    assert report["recon_available"] is True
    assert report["prefix_forecast"]["cutoff_frame"] == 8
    assert report["prefix_forecast"]["tail_frames_scored"] == 2
    assert CASE_ID in paths.report_md.read_text()
    assert paths.contact_sheet_png is not None
    with Image.open(paths.contact_sheet_png) as sheet:
        assert sheet.format == "PNG"
        assert sheet.width >= 1000
        assert float(np.asarray(sheet).std()) > 10
    assert set(paths.view_videos) == {"input", "eval_0", "eval_1", "eval_2", "eval_3"}
    for video in paths.view_videos.values():
        _assert_video(video, 3)
    assert paths.comparison_video_mp4 is not None
    _assert_video(paths.comparison_video_mp4, 3)
    assert paths.input_comparison_video_mp4 is not None
    _assert_video(paths.input_comparison_video_mp4, 3)
    assert paths.debug_orthogonal_video_mp4 is not None
    _assert_video(paths.debug_orthogonal_video_mp4, 3)
    prefix_stages = json.loads((root / "prefix_forecast" / "stages.json").read_text())
    assert prefix_stages["tracks"]["cutoff_frame"] == 8
    assert prefix_stages["ir_initial"]["num_frames"] == 8


def test_eval_dual_track_writes_summary(dataset: Path, tmp_path: Path) -> None:
    output = tmp_path / "benchmark"
    process = _run_cli(
        [
            "eval-dual-track",
            "--profile",
            str(PROFILE),
            "--case",
            CASE_ID,
            "--dataset-root",
            str(dataset),
            "--out-dir",
            str(output),
            "--num-steps",
            "3",
            "--max-frames",
            "2",
            "--no-render",
        ]
    )
    assert process.returncode == 0, process.stdout + process.stderr
    summary = json.loads((output / "summary_dual_track.json").read_text())
    assert [report["case_id"] for report in summary] == [CASE_ID]
    assert summary[0]["recon_available"] is False
    assert summary[0]["prefix_forecast"] is None
    assert CASE_ID in (output / "summary_dual_track.md").read_text()
    paths = CaseArtifactPaths.model_validate_json(
        (output / CASE_ID / "artifact_paths.json").read_text()
    )
    assert paths.view_videos == {}
    assert paths.comparison_video_mp4 is None
    assert paths.contact_sheet_png is None
    assert paths.mjcf_xml is not None
    assert paths.mjcf_xml.is_file()


def test_full_prefix_pipeline_is_invariant_to_tail_corruption(
    dataset: Path, tmp_path: Path
) -> None:
    program = """
import sys
from pathlib import Path
import numpy as np
from real2sim_layered.agent import load_pipeline_profile
from real2sim_layered.cli import ReconstructionOptions, reconstruct_prefix_forecast
from real2sim_layered.eval import run_leak_free_prefix_check
from real2sim_layered.tools import load_case

case = load_case(Path(sys.argv[1]), '0004_brick_fall_1')
profile = load_pipeline_profile(Path(sys.argv[2]))
options = ReconstructionOptions(num_steps=4, max_frames=3)
output = Path(sys.argv[3])
calls = []
def forecast(prefix):
    assert len(prefix) == 8
    stages, views = reconstruct_prefix_forecast(case, profile, options, output)
    assert stages.tracks.cutoff_frame == 8
    assert stages.ir_initial.num_frames == 8
    assert all(index < 8 for index in stages.tracks.frame_indices)
    assert set(views) == {'input', 'eval_0', 'eval_1', 'eval_2', 'eval_3'}
    assert all(len(frames) == 2 for frames in views.values())
    calls.append(1)
    return {'stages': stages.model_dump(mode='json'), 'views': views}
valid, clean = run_leak_free_prefix_check(forecast, case.input_frames)
assert valid and len(calls) == 2
for path in case.input_frames[8:]:
    path.write_bytes(b'corrupted held-out frame')
for paths in case.eval_views.values():
    for path in paths:
        path.write_bytes(b'GT must never enter prefix inference')
corrupted = forecast(case.input_frames[:8])
assert clean['stages'] == corrupted['stages']
for name in clean['views']:
    for expected, actual in zip(clean['views'][name], corrupted['views'][name], strict=True):
        np.testing.assert_array_equal(expected, actual)
"""
    process = subprocess.run(
        [sys.executable, "-c", program, str(dataset), str(PROFILE), str(tmp_path / "forecast")],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "MUJOCO_GL": "egl"},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr


def test_prefix_only_never_reads_tail_or_eval_frames(dataset: Path, tmp_path: Path) -> None:
    for directory in (dataset / "with_gt" / "eval_gt" / CASE_ID).iterdir():
        for path in directory.glob("*.png"):
            path.write_bytes(b"unreadable eval GT")
    input_dir = dataset / "with_gt" / "input" / CASE_ID
    for index in (8, 9):
        (input_dir / f"{index:04d}.png").write_bytes(b"unreadable tail")
    output = tmp_path / "prefix"
    process = _run_cli(
        [
            "reconstruct-case",
            "--profile",
            str(PROFILE),
            "--case",
            CASE_ID,
            "--dataset-root",
            str(dataset),
            "--out-dir",
            str(output),
            "--prefix-only",
            "--num-steps",
            "3",
            "--max-frames",
            "2",
            "--no-render",
        ]
    )
    assert process.returncode == 0, process.stdout + process.stderr
    initial = json.loads((output / CASE_ID / "03_factorized_ir" / "ir_initial.json").read_text())
    assert initial["num_frames"] == 8


def test_rgba_composite_preserves_pixels_and_pads_odd_dimensions() -> None:
    rgba = np.zeros((3, 5, 4), dtype=np.float32)
    rgba[0, 0] = (1, 0, 0, 1)
    rgba[0, 1] = (1, 0, 0, 0.5)
    image = composite_rgba_on_studio_bg(rgba, (1, 1, 1))
    assert image.shape == (4, 6, 3)
    np.testing.assert_array_equal(image[0, 0], [255, 0, 0])
    np.testing.assert_array_equal(image[0, 1], [255, 128, 128])
    np.testing.assert_array_equal(image[-1, -1], [255, 255, 255])


def test_media_export_resizes_predictions_and_decodes(tmp_path: Path) -> None:
    gt = np.zeros((49, 65, 4), dtype=np.float32)
    gt[10:25, 15:30] = (1, 0, 0, 1)
    pred = np.zeros((32, 32, 4), dtype=np.float32)
    pred[5:15, 5:15] = (0, 1, 0, 1)
    comparison = export_comparison_video_mp4([gt, gt], [pred, pred], tmp_path / "comparison.mp4")
    video = export_rgba_video_mp4([gt, gt], tmp_path / "view.mp4")
    _assert_video(comparison, 2)
    _assert_video(video, 2)


def test_media_export_rejects_empty_and_misaligned_sequences(tmp_path: Path) -> None:
    frame = np.ones((32, 32, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="nonempty"):
        export_rgba_video_mp4([], tmp_path / "empty.mp4")
    with pytest.raises(ValueError, match="equal"):
        export_comparison_video_mp4([frame], [], tmp_path / "mismatch.mp4")
    with pytest.raises(ValueError, match="positive"):
        export_rgba_video_mp4([frame], tmp_path / "bad_fps.mp4", fps=0)
    assert not list(tmp_path.glob("*.mp4"))


def test_temporal_median_static_background_and_real_bg_composite(tmp_path: Path) -> None:
    from real2sim_layered.eval import (
        estimate_clean_static_background,
        export_real_bg_composite_video_mp4,
    )

    rng = np.random.default_rng(7)
    static_table = rng.integers(40, 210, size=(32, 48, 3), dtype=np.uint8)
    paths: list[Path] = []
    for t in range(4):
        arr = np.zeros((32, 48, 4), dtype=np.uint8)
        arr[..., :3] = static_table
        # Moving foreground blob at different X positions.
        arr[8:20, 4 + t * 8 : 14 + t * 8] = (230, 30, 30, 255)
        p = tmp_path / f"{t:04d}.png"
        Image.fromarray(arr, mode="RGBA").save(p)
        paths.append(p)
    recovered = estimate_clean_static_background(paths, (48, 32))
    assert recovered is not None
    assert recovered.shape == (32, 48, 3)
    assert float(np.abs(recovered.astype(float) - static_table.astype(float)).mean()) < 1.0
    pred = np.zeros((32, 48, 4), dtype=np.float32)
    pred[10:22, 16:28] = (0.1, 0.8, 0.2, 1.0)
    video = export_real_bg_composite_video_mp4([pred, pred], recovered, tmp_path / "real_bg.mp4")
    _assert_video(video, 2)


def test_asset_cache_reuses_perception_and_isolates_prefix(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from real2sim_layered import cli as cli_mod
    from real2sim_layered.agent import load_pipeline_profile
    from real2sim_layered.cli import ReconstructionOptions, reconstruct_case_pipeline
    from real2sim_layered.tools import load_case

    profile = load_pipeline_profile(PROFILE)
    case = load_case(dataset, CASE_ID)
    cache_dir = tmp_path / "asset_cache"

    lift_calls = 0
    real_make_lifter = cli_mod._make_lifter

    def _counting_lifter(*args: object, **kwargs: object) -> object:
        nonlocal lift_calls
        lift_calls += 1
        return real_make_lifter(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli_mod, "_make_lifter", _counting_lifter)

    opts_a = ReconstructionOptions(
        num_steps=10,
        max_frames=4,
        no_render=True,
        skip_track_b=True,
        asset_cache_dir=cache_dir,
    )
    reconstruct_case_pipeline(case, profile, tmp_path / "run1", options=opts_a)
    assert lift_calls == 1
    # Second full-length run must reuse cached perception/depth/assets.
    reconstruct_case_pipeline(case, profile, tmp_path / "run2", options=opts_a)
    assert lift_calls == 1
    # 80% prefix run MUST miss the full-length cache (leak-free isolation).
    opts_b = ReconstructionOptions(
        num_steps=10,
        max_frames=4,
        no_render=True,
        prefix_only=True,
        skip_track_b=True,
        asset_cache_dir=cache_dir,
    )
    reconstruct_case_pipeline(case, profile, tmp_path / "run3_prefix", options=opts_b)
    assert lift_calls == 2
    slot_names = sorted(p.name for p in cache_dir.iterdir() if p.is_dir())
    assert len(slot_names) == 2
    assert any("__f10__" in name for name in slot_names)
    assert any("__f8__" in name for name in slot_names)


def test_baseline_modes_and_calibrated_input_iou(dataset: Path, tmp_path: Path) -> None:
    from real2sim_layered.agent import load_pipeline_profile
    from real2sim_layered.cli import ReconstructionOptions, reconstruct_case_pipeline
    from real2sim_layered.schemas import ActivationMode
    from real2sim_layered.tools import load_case

    profile = load_pipeline_profile(PROFILE)
    case = load_case(dataset, CASE_ID)
    cache_dir = tmp_path / "cache"

    run_rigid = reconstruct_case_pipeline(
        case,
        profile,
        tmp_path / "rigid",
        options=ReconstructionOptions(
            num_steps=10,
            max_frames=3,
            skip_track_b=True,
            asset_cache_dir=cache_dir,
            baseline_mode="always_rigid",
        ),
    )
    assert run_rigid.report.method_tag.endswith("__always_rigid")
    assert set(run_rigid.report.committed_modes.values()) == {ActivationMode.L3_AUTONOMOUS}
    assert run_rigid.report.input_view_iou is not None
    assert 0.0 <= run_rigid.report.input_view_iou <= 1.0

    run_l1 = reconstruct_case_pipeline(
        case,
        profile,
        tmp_path / "l1",
        options=ReconstructionOptions(
            num_steps=10,
            max_frames=3,
            no_render=True,
            skip_track_b=True,
            asset_cache_dir=cache_dir,
            baseline_mode="always_l1",
        ),
    )
    assert run_l1.report.method_tag.endswith("__always_l1")
    assert set(run_l1.report.committed_modes.values()) == {ActivationMode.L1_DRIVEN}


def test_atomic_write_text_concurrent_writers_leave_no_tmp_files(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from real2sim_layered.cli import _atomic_write_text

    target = tmp_path / "nested" / "concurrent.json"

    def _writer(idx: int) -> None:
        for step in range(8):
            _atomic_write_text(target, json.dumps({"worker": idx, "step": step}))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_writer, idx) for idx in range(8)]
        for fut in futures:
            fut.result()

    parsed = json.loads(target.read_text(encoding="utf-8"))
    assert "worker" in parsed
    assert "step" in parsed
    assert not list(tmp_path.rglob("*.tmp"))


def test_cache_only_fails_closed_on_empty_cache_and_reads_warm_v2_without_writes(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from real2sim_layered import cli as cli_mod
    from real2sim_layered.agent import load_pipeline_profile
    from real2sim_layered.cli import ReconstructionOptions, reconstruct_case_pipeline
    from real2sim_layered.schemas import StageCacheManifest
    from real2sim_layered.tools import load_case

    profile = load_pipeline_profile(PROFILE)
    case = load_case(dataset, CASE_ID)
    cache_dir = tmp_path / "warm_cache"

    # 1. Cold run populates cache with stage_manifests.json + bundle_ready.json.
    warm_opts = ReconstructionOptions(
        num_steps=8,
        max_frames=3,
        no_render=True,
        skip_track_b=True,
        asset_cache_dir=cache_dir,
    )
    reconstruct_case_pipeline(case, profile, tmp_path / "warm_build", options=warm_opts)
    slot_dirs = [p for p in cache_dir.iterdir() if p.is_dir()]
    assert len(slot_dirs) == 1
    slot_dir = slot_dirs[0]
    assert (slot_dir / "bundle_ready.json").is_file()
    stage_manifests_raw = json.loads(
        (slot_dir / "stage_manifests.json").read_text(encoding="utf-8")
    )
    for stage in ("tracks", "depth", "raw_generation", "canonical_assets", "pose"):
        parsed = StageCacheManifest.model_validate(stage_manifests_raw[stage])
        assert parsed.stage == stage

    # 2. Simulate legacy warm v2 cache: remove bundle_ready.json & stage_manifests.json and strip
    #    new optional raw_* fields from assets_manifest.json.
    (slot_dir / "bundle_ready.json").unlink()
    (slot_dir / "stage_manifests.json").unlink()
    assets_p = slot_dir / "02_assets_3d" / "assets_manifest.json"
    assets_payload = json.loads(assets_p.read_text(encoding="utf-8"))
    for rec in assets_payload["assets"].values():
        rec.pop("raw_mesh_path", None)
        rec.pop("raw_generation_sha256", None)
    assets_p.write_text(json.dumps(assets_payload, indent=2), encoding="utf-8")

    # Record exact cache snapshot before read-only cache_only run.
    before_snapshot = {
        p.relative_to(cache_dir): p.stat().st_mtime_ns for p in cache_dir.rglob("*") if p.is_file()
    }

    # Patch all perception/lifting factories to fail loudly if invoked.
    model_calls = 0

    def _forbid(*_args: object, **_kwargs: object) -> object:
        nonlocal model_calls
        model_calls += 1
        raise AssertionError("cache_only=True must never invoke perception/lifting models")

    monkeypatch.setattr(cli_mod, "_make_tracker", _forbid)
    monkeypatch.setattr(cli_mod, "_make_depth_estimator", _forbid)
    monkeypatch.setattr(cli_mod, "_make_lifter", _forbid)
    monkeypatch.setattr(cli_mod, "_make_pose_tracker", _forbid)

    # 3. cache_only=True on empty cache dir -> immediate RuntimeError, zero model calls.
    empty_opts = ReconstructionOptions(
        num_steps=8,
        max_frames=3,
        no_render=True,
        skip_track_b=True,
        asset_cache_dir=tmp_path / "empty_cache",
        cache_only=True,
    )
    with pytest.raises(RuntimeError, match="cache_only=True"):
        reconstruct_case_pipeline(case, profile, tmp_path / "fail_empty", options=empty_opts)
    assert model_calls == 0

    # 4. cache_only=True without asset_cache_dir -> immediate RuntimeError, zero model calls.
    no_dir_opts = ReconstructionOptions(
        num_steps=8,
        max_frames=3,
        no_render=True,
        skip_track_b=True,
        asset_cache_dir=None,
        cache_only=True,
    )
    with pytest.raises(RuntimeError, match="cache_only=True"):
        reconstruct_case_pipeline(case, profile, tmp_path / "fail_nodir", options=no_dir_opts)
    assert model_calls == 0

    # 5. cache_only=True on legacy warm v2 cache -> succeeds with zero model calls & zero cache writes.
    readonly_opts = ReconstructionOptions(
        num_steps=8,
        max_frames=3,
        no_render=True,
        skip_track_b=True,
        asset_cache_dir=cache_dir,
        cache_only=True,
    )
    run = reconstruct_case_pipeline(case, profile, tmp_path / "warm_v2_hit", options=readonly_opts)
    assert run.report.case_id == CASE_ID
    assert model_calls == 0
    after_snapshot = {
        p.relative_to(cache_dir): p.stat().st_mtime_ns for p in cache_dir.rglob("*") if p.is_file()
    }
    assert after_snapshot == before_snapshot
    assert not (slot_dir / "bundle_ready.json").exists()
    assert not (slot_dir / "stage_manifests.json").exists()


def test_p0_nine_case_manifest_and_cli_cases_file_and_cache_only_flag(
    dataset: Path, tmp_path: Path
) -> None:
    from real2sim_layered.cli import load_case_ids_from_yaml

    manifest_path = REPO_ROOT / "configs" / "experiments" / "p0_nine_case.yaml"
    assert manifest_path.is_file()
    expected = [
        "0005_brick_fall_2",
        "0010_peel_pear_1",
        "0014_press_ball_1",
        "0016_press_toy_1",
        "0017_press_toy_2",
        "0019_press_plastic_bag_1",
        "0023_shuffle_5",
        "0029_cups_uncover_object",
        "0031_cups_change_position",
    ]
    loaded = load_case_ids_from_yaml(manifest_path)
    assert loaded == expected
    assert len(loaded) == 9
    raw_manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert (REPO_ROOT / raw_manifest["profile"]).is_file()

    # Exercise --cases-file and --cache-only CLI flags end-to-end.
    single_cases_yaml = tmp_path / "one_case.yaml"
    single_cases_yaml.write_text(yaml.safe_dump({"cases": [CASE_ID]}), encoding="utf-8")
    empty_cache = tmp_path / "cli_empty_cache"
    failed = _run_cli(
        [
            "eval-dual-track",
            "--profile",
            str(PROFILE),
            "--cases-file",
            str(single_cases_yaml),
            "--dataset-root",
            str(dataset),
            "--out-dir",
            str(tmp_path / "cli_out_fail"),
            "--asset-cache-dir",
            str(empty_cache),
            "--cache-only",
            "--num-steps",
            "3",
            "--max-frames",
            "2",
            "--no-render",
            "--skip-track-b",
        ]
    )
    assert failed.returncode == 1
    assert "cache_only=True" in failed.stdout

    # Populate cache via --cases-file, then re-run with --cache-only and succeed.
    warmed = _run_cli(
        [
            "eval-dual-track",
            "--profile",
            str(PROFILE),
            "--cases-file",
            str(single_cases_yaml),
            "--dataset-root",
            str(dataset),
            "--out-dir",
            str(tmp_path / "cli_out_warm"),
            "--asset-cache-dir",
            str(empty_cache),
            "--num-steps",
            "3",
            "--max-frames",
            "2",
            "--no-render",
            "--skip-track-b",
        ]
    )
    assert warmed.returncode == 0, warmed.stdout + warmed.stderr
    cached_ok = _run_cli(
        [
            "eval-dual-track",
            "--profile",
            str(PROFILE),
            "--cases-file",
            str(single_cases_yaml),
            "--dataset-root",
            str(dataset),
            "--out-dir",
            str(tmp_path / "cli_out_hit"),
            "--asset-cache-dir",
            str(empty_cache),
            "--cache-only",
            "--num-steps",
            "3",
            "--max-frames",
            "2",
            "--no-render",
            "--skip-track-b",
        ]
    )
    assert cached_ok.returncode == 0, cached_ok.stdout + cached_ok.stderr
