"""Unit tests for Track G: canonical 3D assets, watertight repair, and Lab chroma despill."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from PIL import Image

from real2sim_layered.schemas import (
    CameraDepthBundle,
    InstanceTrackBundle,
    MvoikCase,
    PhysicalRegime,
)
from real2sim_layered.tools import Hunyuan3DLifter, ProceduralProxyLifter
from real2sim_layered.tools.geometry import (
    _ASSET_CACHE_VERSION,
    _asset_digest,
    _despill_crop_border,
    _photo_texture,
    decompose_and_export_mesh,
)


def _synthetic_case(tmp_path: Path, rgba: np.ndarray) -> MvoikCase:
    tmp_path.mkdir(parents=True, exist_ok=True)
    frame_path = tmp_path / "0000.png"
    Image.fromarray(rgba, mode="RGBA").save(frame_path)
    return MvoikCase(
        case_id="canonical_track_g_case",
        regime=PhysicalRegime.RIGID,
        input_dir=tmp_path,
        eval_gt_dir=tmp_path,
        input_frames=[frame_path],
        eval_views={},
        num_frames=1,
        width=int(rgba.shape[1]),
        height=int(rgba.shape[0]),
    )


def test_canonical_export_isotropic_scaling_and_front_surface_offset(tmp_path: Path) -> None:
    # Off-center box with thin underestimated monocular Y depth (0.02 m) must NOT collapse.
    raw_box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    raw_box.apply_translation((3.5, -2.0, 1.25))
    record = decompose_and_export_mesh(
        raw_box,
        target_size_m=(0.10, 0.02, 0.10),
        out_dir=tmp_path,
        asset_id="unit_box",
    )
    assert record.canonical_axes_tag == "z_up_canonical"
    assert record.mesh_is_watertight is True
    assert record.mesh_path is not None
    exported = trimesh.load_mesh(record.mesh_path, process=False)
    np.testing.assert_allclose(exported.bounds.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(record.size_m, (0.10, 0.10, 0.10), atol=1e-6)
    assert record.front_surface_offset_m == pytest.approx(0.05, abs=1e-4)

    # Elongated mesh preserves true 1:2:1 aspect ratio despite thin observed Y depth.
    elongated = trimesh.creation.box(extents=(1.0, 2.0, 1.0))
    elongated_rec = decompose_and_export_mesh(
        elongated,
        target_size_m=(0.10, 0.02, 0.10),
        out_dir=tmp_path,
        asset_id="deep_box",
    )
    np.testing.assert_allclose(elongated_rec.size_m, (0.10, 0.20, 0.10), atol=1e-6)
    assert elongated_rec.front_surface_offset_m == pytest.approx(0.10, abs=1e-4)

    # 0.10 m diameter sphere has front surface offset near its 0.05 m radius.
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    sphere_rec = decompose_and_export_mesh(
        sphere,
        target_size_m=(0.10, 0.02, 0.10),
        out_dir=tmp_path,
        asset_id="apple_sphere",
    )
    assert 0.042 <= sphere_rec.front_surface_offset_m <= 0.052
    assert sphere_rec.canonical_axes_tag == "z_up_canonical"
    assert sphere_rec.mesh_is_watertight is True


def test_hunyuan_lifter_never_bakes_observation_rotation_into_canonical_obj(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[12:52, 12:52] = (200, 50, 40, 255)
    case = _synthetic_case(tmp_path, rgba)
    tracks = InstanceTrackBundle(cutoff_frame=1, frame_indices=[0], instance_ids=["entity_0"])

    # Observed point cloud elongated along X_w (90 deg yaw away from canonical Y-elongated mesh).
    rng = np.random.default_rng(42)
    obs_pts = np.column_stack(
        (
            rng.uniform(-0.10, 0.10, 300),
            rng.uniform(-0.02, 0.0, 300),
            rng.uniform(-0.02, 0.02, 300),
        )
    ).astype(np.float32)
    pc_path = tmp_path / "entity_0_pts.npy"
    np.save(pc_path, obs_pts)

    # Hunyuan Y-up box (X=0.2, Y_up=0.4, Z_fwd=1.0) -> canonical Z-up (X=0.2, Y=1.0, Z=0.4).
    def fake_pipeline(**_kwargs: Any) -> list[trimesh.Trimesh]:
        return [trimesh.creation.box(extents=(0.2, 0.4, 1.0))]

    lifter_with_pc = Hunyuan3DLifter(repo_dir=tmp_path, out_dir=tmp_path / "with_pc", device="cpu")
    lifter_no_pc = Hunyuan3DLifter(repo_dir=tmp_path, out_dir=tmp_path / "no_pc", device="cpu")
    monkeypatch.setattr(lifter_with_pc, "_load_pipeline", lambda: fake_pipeline)
    monkeypatch.setattr(lifter_no_pc, "_load_pipeline", lambda: fake_pipeline)

    depth_with_pc = CameraDepthBundle(
        estimator_id="moge2_metric",
        sizes_3d_by_instance={"entity_0": (0.12, 0.03, 0.12)},
        pointcloud_paths_by_instance={"entity_0": pc_path},
    )
    depth_no_pc = CameraDepthBundle(
        estimator_id="moge2_metric",
        sizes_3d_by_instance={"entity_0": (0.12, 0.03, 0.12)},
    )
    rec_with_pc = lifter_with_pc.lift(case, tracks, depth_with_pc).assets["entity_0"]
    rec_no_pc = lifter_no_pc.lift(case, tracks, depth_no_pc).assets["entity_0"]

    assert rec_with_pc.canonical_axes_tag == "z_up_canonical"
    assert rec_with_pc.scene_quat_wxyz == (1.0, 0.0, 0.0, 0.0)
    assert rec_with_pc.mesh_path is not None
    assert rec_no_pc.mesh_path is not None
    mesh_with_pc = trimesh.load_mesh(rec_with_pc.mesh_path, process=False)
    mesh_no_pc = trimesh.load_mesh(rec_no_pc.mesh_path, process=False)
    np.testing.assert_allclose(mesh_with_pc.vertices, mesh_no_pc.vertices, atol=1e-7)
    # Canonical Y extent stays longest (not rotated onto X by obs_pts).
    assert mesh_with_pc.extents[1] > mesh_with_pc.extents[0] * 4.0

    # Procedural proxy lifter also emits canonical metadata cleanly.
    proxy = ProceduralProxyLifter().lift(case, tracks, depth_no_pc).assets["entity_0"]
    assert proxy.canonical_axes_tag == "z_up_canonical"
    assert proxy.scene_quat_wxyz == (1.0, 0.0, 0.0, 0.0)
    assert proxy.front_surface_offset_m == pytest.approx(0.025)
    assert proxy.mesh_is_watertight is True


def test_watertight_repair_fills_missing_face_and_handles_open_mesh_safely(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    missing_tri = trimesh.Trimesh(
        vertices=box.vertices.copy(), faces=box.faces[:-1].copy(), process=False
    )
    assert not missing_tri.is_watertight

    repaired_record = decompose_and_export_mesh(
        missing_tri,
        target_size_m=(0.10, 0.10, 0.10),
        out_dir=tmp_path,
        asset_id="repaired_box",
    )
    assert repaired_record.mesh_is_watertight is True
    assert repaired_record.mesh_path is not None
    exported = trimesh.load_mesh(repaired_record.mesh_path, process=False)
    assert exported.is_watertight
    assert repaired_record.collision_mesh_paths

    # Truly open hemisphere cannot be closed by hole-filling; must fall back to convex hull safely.
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
    keep = sphere.triangles_center[:, 2] >= 0.0
    hemi = trimesh.Trimesh(
        vertices=sphere.vertices.copy(), faces=sphere.faces[keep].copy(), process=False
    )
    hemi.remove_unreferenced_vertices()
    assert not hemi.is_watertight

    with pytest.warns(RuntimeWarning, match="Non-watertight mesh"):
        open_record = decompose_and_export_mesh(
            hemi,
            target_size_m=(0.10, 0.10, 0.05),
            out_dir=tmp_path,
            asset_id="open_hemi",
        )
    assert open_record.mesh_is_watertight is False
    assert len(open_record.collision_mesh_paths) == 1
    hull = trimesh.load_mesh(open_record.collision_mesh_paths[0])
    assert hull.is_convex
    assert hull.volume > 0


def test_lab_chroma_despill_removes_cyan_and_green_spill_while_preserving_two_tone() -> None:
    # 1. Red apple with 2px bright cyan spill border (0000 scenario).
    apple = np.zeros((64, 64, 4), dtype=np.uint8)
    apple[8:56, 8:56] = (20, 220, 230, 255)  # cyan border ring
    apple[10:54, 10:54] = (210, 40, 40, 255)  # interior red
    cleaned_apple = _despill_crop_border(apple)
    np.testing.assert_array_equal(cleaned_apple[..., 3], apple[..., 3])
    # Cyan border pixels replaced by interior red.
    assert not np.any(np.all(cleaned_apple[..., :3] == [20, 220, 230], axis=-1))
    np.testing.assert_array_equal(cleaned_apple[8, 32, :3], [210, 40, 40])
    np.testing.assert_array_equal(cleaned_apple[32, 32, :3], [210, 40, 40])

    # Photo texture pipeline also produces zero cyan spill.
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    tex, _ = _photo_texture(box, apple)
    assert not np.any(np.all(tex == [20, 220, 230], axis=-1))

    # 2. Beige cup with green spill along bottom rim (0029 scenario).
    cup = np.zeros((64, 64, 4), dtype=np.uint8)
    cup[8:56, 12:52] = (230, 225, 215, 255)
    cup[53:56, 12:52] = (40, 180, 60, 255)  # green spill at bottom
    cleaned_cup = _despill_crop_border(cup)
    np.testing.assert_array_equal(cleaned_cup[54, 32, :3], [230, 225, 215])
    np.testing.assert_array_equal(cleaned_cup[30, 32, :3], [230, 225, 215])

    # 3. Genuine 50/50 two-tone object (half red, half blue) must NOT be smeared.
    two_tone = np.zeros((64, 64, 4), dtype=np.uint8)
    two_tone[8:56, 8:32] = (210, 40, 40, 255)
    two_tone[8:56, 32:56] = (40, 60, 210, 255)
    cleaned_two_tone = _despill_crop_border(two_tone)
    np.testing.assert_array_equal(cleaned_two_tone, two_tone)

    # 4. Asymmetric 75/25 red-green object (no foreign spill) must also preserve both hues.
    asym = np.zeros((64, 64, 4), dtype=np.uint8)
    asym[8:56, 8:44] = (210, 40, 40, 255)
    asym[8:56, 44:56] = (50, 175, 70, 255)
    cleaned_asym = _despill_crop_border(asym)
    np.testing.assert_array_equal(cleaned_asym, asym)

    # 5. Thin 2px foreground strip falls back cleanly without error.
    thin = np.zeros((16, 16, 4), dtype=np.uint8)
    thin[7:9, 2:14] = (200, 100, 50, 255)
    cleaned_thin = _despill_crop_border(thin)
    np.testing.assert_array_equal(cleaned_thin, thin)


def test_asset_digest_bumps_cache_version_and_invalidates_stale_entries(tmp_path: Path) -> None:
    raw = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    options = ((0.1, 0.1, 0.1), False, 0.08, 6)
    new_digest = _asset_digest(raw, None, options)

    # Legacy v1 digest did not include _ASSET_CACHE_VERSION.
    legacy = hashlib.sha256(repr(options).encode())
    for array in (raw.vertices, raw.faces, np.tile([115, 140, 166, 255], (len(raw.vertices), 1))):
        legacy.update(str((array.shape, array.dtype)).encode())
        legacy.update(np.ascontiguousarray(array).tobytes())
    assert _ASSET_CACHE_VERSION
    assert new_digest != legacy.hexdigest()

    # Stale v1 metadata file on disk triggers clean regeneration.
    meta_path = tmp_path / "stale_meta.json"
    meta_path.write_text(json.dumps({"fingerprint": legacy.hexdigest(), "asset": {}}))
    record = decompose_and_export_mesh(
        raw,
        target_size_m=(0.1, 0.1, 0.1),
        out_dir=tmp_path,
        asset_id="stale",
    )
    refreshed = json.loads(meta_path.read_text())
    assert refreshed["fingerprint"] == new_digest
    assert record.canonical_axes_tag == "z_up_canonical"
    assert record.front_surface_offset_m == pytest.approx(0.05, abs=1e-4)


def test_front_surface_offset_independent_of_cone_tessellation(tmp_path: Path) -> None:
    """A 64-segment cone pointing toward -Y reports true geometric front offset (~0.05m), not 0.0m."""
    cone = trimesh.creation.cone(radius=0.04, height=0.10, sections=64)
    # Rotate cone so apex points along -Y (default apex is +Z).
    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
    cone.apply_transform(rot)
    rec = decompose_and_export_mesh(
        cone, target_size_m=(0.08, 0.10, 0.08), out_dir=tmp_path / "cone", asset_id="cone64"
    )
    assert rec.front_surface_offset_m == pytest.approx(0.05, abs=1e-3)


def test_hunyuan_layered_cache_reuses_raw_mesh_across_target_sizes_and_invalidates_on_crop_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rgba_a = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba_a[12:52, 12:52] = (200, 60, 40, 255)
    case_a = _synthetic_case(tmp_path / "case_a", rgba_a)
    tracks = InstanceTrackBundle(cutoff_frame=1, frame_indices=[0], instance_ids=["entity_0"])

    raw_calls = 0

    def fake_pipeline(**_kwargs: Any) -> list[trimesh.Trimesh]:
        nonlocal raw_calls
        raw_calls += 1
        # Y-up box (X=0.5, Y_up=0.5, Z_fwd=1.0) -> Z-up canonical (X=0.5, Y=1.0, Z=0.5).
        return [trimesh.creation.box(extents=(0.5, 0.5, 1.0))]

    lifter = Hunyuan3DLifter(repo_dir=tmp_path, out_dir=tmp_path / "lifted", device="cpu")
    monkeypatch.setattr(lifter, "_load_pipeline", lambda: fake_pipeline)

    # 1. Cold run with target_size_m = (0.10, 0.10, 0.10) -> invokes raw generator once.
    depth_small = CameraDepthBundle(
        estimator_id="moge2_metric",
        sizes_3d_by_instance={"entity_0": (0.10, 0.10, 0.10)},
    )
    rec_small = lifter.lift(case_a, tracks, depth_small).assets["entity_0"]
    assert raw_calls == 1
    assert rec_small.raw_generation_sha256 is not None
    assert rec_small.raw_mesh_path is not None
    assert rec_small.raw_mesh_path.is_file()
    np.testing.assert_allclose(rec_small.size_m, (0.05, 0.10, 0.05), atol=1e-5)
    assert rec_small.front_surface_offset_m == pytest.approx(0.05, abs=1e-4)

    # 2. Change target_size_m -> Layer 1 raw mesh MUST be reused with ZERO raw generator re-runs.
    depth_large = CameraDepthBundle(
        estimator_id="moge2_metric",
        sizes_3d_by_instance={"entity_0": (0.20, 0.20, 0.20)},
    )
    rec_large = lifter.lift(case_a, tracks, depth_large).assets["entity_0"]
    assert raw_calls == 1
    assert rec_large.raw_generation_sha256 == rec_small.raw_generation_sha256
    assert rec_large.raw_mesh_path == rec_small.raw_mesh_path
    np.testing.assert_allclose(rec_large.size_m, (0.10, 0.20, 0.10), atol=1e-5)
    assert rec_large.front_surface_offset_m == pytest.approx(0.10, abs=1e-4)

    # 3. Change crop pixels -> Layer 1 MUST miss and re-invoke raw generator.
    rgba_b = rgba_a.copy()
    rgba_b[20:44, 20:44] = (40, 120, 210, 255)
    case_b = _synthetic_case(tmp_path / "case_b", rgba_b)
    rec_b = lifter.lift(case_b, tracks, depth_large).assets["entity_0"]
    assert raw_calls == 2
    assert rec_b.raw_generation_sha256 != rec_small.raw_generation_sha256
    assert rec_b.raw_mesh_path is not None
    assert rec_b.raw_mesh_path != rec_small.raw_mesh_path
    assert rec_b.raw_mesh_path.is_file()

    # No stray .tmp files left behind anywhere in output directory.
    assert not list((tmp_path / "lifted").rglob("*.tmp"))


def test_hunyuan_fallback_never_poisons_shared_raw_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 regression: a failed/fallback generation must never overwrite a valid raw cache slot."""
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[16:48, 16:48] = (200, 90, 50, 255)
    case = _synthetic_case(tmp_path / "case_fb", rgba)
    tracks = InstanceTrackBundle(cutoff_frame=1, frame_indices=[0], instance_ids=["entity_0"])
    depth = CameraDepthBundle(
        estimator_id="moge2_metric",
        sizes_3d_by_instance={"entity_0": (0.10, 0.10, 0.10)},
    )

    calls = 0

    def failing_then_succeeding(clean_crop: np.ndarray) -> tuple[trimesh.Trimesh, bool]:
        nonlocal calls
        calls += 1
        _ = clean_crop
        if calls == 1:
            return trimesh.creation.box(extents=(0.2, 0.2, 0.2)), True
        return trimesh.creation.box(extents=(0.5, 0.5, 1.0)), False

    lifter = Hunyuan3DLifter(
        repo_dir=tmp_path,
        out_dir=tmp_path / "lifted_fb",
        raw_cache_dir=tmp_path / "shared_raw",
        device="cpu",
    )
    monkeypatch.setattr(lifter, "_run_shape_pipeline", failing_then_succeeding)

    rec1 = lifter.lift(case, tracks, depth).assets["entity_0"]
    assert calls == 1
    assert rec1.raw_mesh_path is None
    assert rec1.raw_generation_sha256 is None
    assert not list((tmp_path / "shared_raw").rglob("*.glb"))

    # Next attempt must NOT be poisoned by the prior fallback and must invoke real generation.
    rec2 = lifter.lift(case, tracks, depth).assets["entity_0"]
    assert calls == 2
    assert rec2.raw_mesh_path is not None
    assert rec2.raw_mesh_path.is_file()
    assert rec2.raw_generation_sha256 is not None
