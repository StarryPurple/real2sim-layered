"""Unit tests for capability-declared perception, geometry, and factorized reasoner plugins."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from real2sim_layered.schemas import (
    InterfaceKind,
    MechanicsConstraintKind,
    MvoikCase,
    PhysicalRegime,
    PhysicsDiagnostics,
    VlmConfig,
)
from real2sim_layered.tools import (
    AlphaConnectedComponentTracker,
    CanonicalFloorDepthEstimator,
    HeuristicFactorizedReasoner,
    Hunyuan3DLifter,
    OpenAICompatVlmClient,
    PassthroughPartDecomposer,
    ProceduralProxyLifter,
    Sam3DObjectsLifter,
    VlmFactorizedReasoner,
    build_slot_capabilities,
    factorized_prompt_digest,
)


def _write_rgba_png(path: Path, boxes: list[tuple[int, int, int, int]]) -> Path:
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for x0, y0, x1, y1 in boxes:
        for y in range(y0, y1):
            for x in range(x0, x1):
                img.putpixel((x, y), (80, 180, 90, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _synthetic_split_case(tmp_path: Path) -> MvoikCase:
    frames = [
        _write_rgba_png(tmp_path / "in" / "0000.png", [(20, 20, 44, 44)]),
        _write_rgba_png(tmp_path / "in" / "0001.png", [(20, 20, 44, 44)]),
        _write_rgba_png(tmp_path / "in" / "0002.png", [(8, 20, 24, 44), (40, 20, 56, 44)]),
        _write_rgba_png(tmp_path / "in" / "0003.png", [(6, 20, 22, 44), (42, 20, 58, 44)]),
    ]
    return MvoikCase(
        case_id="0000_cut_apple_1",
        regime=PhysicalRegime.TOPOLOGICAL_SPLIT,
        input_dir=tmp_path / "in",
        eval_gt_dir=tmp_path / "gt",
        input_frames=frames,
        eval_views={},
        num_frames=len(frames),
        width=64,
        height=64,
    )


def test_slot_capabilities_distinguish_hunyuan3d_and_sam3d_scene_pose() -> None:
    caps = build_slot_capabilities()
    assert Hunyuan3DLifter().capability.provides_scene_pose is False
    assert Sam3DObjectsLifter().capability.provides_scene_pose is True
    assert caps["hunyuan3d_2"].provides_scene_pose is False
    assert caps["sam3d_objects"].provides_scene_pose is True
    assert caps["sam2_bidir"].provides_instance_id is True
    assert len(factorized_prompt_digest()) == 64


def test_tracker_lifter_decomposer_and_heuristic_reasoner_closed_loop(tmp_path: Path) -> None:
    case = _synthetic_split_case(tmp_path)
    tracker = AlphaConnectedComponentTracker(target_size=(64, 64))
    depth = CanonicalFloorDepthEstimator().estimate(case)
    tracks = tracker.track(case)
    assert tracks.detected_split_frame == 2

    # Prefix cutoff at frame 2 must not see the split occurring at frame 2.
    prefix_tracks = tracker.track(case, cutoff_frame=2)
    assert prefix_tracks.detected_split_frame is None

    assets = ProceduralProxyLifter().lift(case, tracks, depth)
    parts = PassthroughPartDecomposer().decompose(assets)
    reasoner = HeuristicFactorizedReasoner()
    ir = reasoner.propose(case, tracks, parts, depth=depth)

    assert any(c.kind == MechanicsConstraintKind.COHESIVE_INTERFACE for c in ir.constraints)
    assert len(ir.entities) == 2

    diag = PhysicsDiagnostics(
        backend_id="mujoco", num_steps=20, stable=True, cavity_conflict_detected=True
    )
    revised, changes = reasoner.refine(ir, diag, round_idx=1)
    assert changes
    assert revised.entities[0].parts[0].interface == InterfaceKind.HOLLOW_CAVITY


def test_vlm_factorized_reasoner_parses_structured_ir_and_anonymizes(tmp_path: Path) -> None:
    case = _synthetic_split_case(tmp_path)
    tracks = AlphaConnectedComponentTracker(target_size=(64, 64)).track(case)
    parts = PassthroughPartDecomposer().decompose(ProceduralProxyLifter().lift(case, tracks))
    expected_ir = HeuristicFactorizedReasoner().propose(case, tracks, parts)

    class _FakeChoice:
        def __init__(self, text: str) -> None:
            self.message = type("Msg", (), {"content": text})()

    class _FakeResp:
        def __init__(self, text: str) -> None:
            self.choices = [_FakeChoice(text)]
            self.usage = type("Usage", (), {"total_tokens": 128})()

    class _FakeClient:
        def __init__(self, payload: str) -> None:
            self.payload = payload
            self.chat = self
            self.completions = self

        def create(self, **_: Any) -> _FakeResp:
            return _FakeResp(self.payload)

    vlm_client = OpenAICompatVlmClient(
        VlmConfig(), client=_FakeClient(expected_ir.model_dump_json())
    )
    reasoner = VlmFactorizedReasoner(vlm_client)
    ir = reasoner.propose(case, tracks, parts)
    assert ir.case_token.startswith("clip_")
    assert ir.reasoner_tokens_used == 128
    assert ir.entities[0].entity_id == "obj_left"


def test_normalize_part_scales_continuum_spacing_and_depth_ray_snap() -> None:
    import numpy as np

    from real2sim_layered.schemas import ConstitutiveKind, ContinuumPartSpec, PartSpec
    from real2sim_layered.tools.depth_moge import (
        _camera_to_world_points,
        _estimate_table_pitch_rad,
        _ray_slide_to_y,
    )
    from real2sim_layered.tools.vlm import _normalize_part_spec

    part = PartSpec(
        part_id="apple",
        label="apple",
        constitutive=ConstitutiveKind.ELASTIC_SOLID,
        size_m=(0.20, 0.20, 0.20),
        continuum=ContinuumPartSpec(dim=3, grid_counts=(3, 3, 3), spacing_m=(0.025, 0.025, 0.025)),
    )
    normalized = _normalize_part_spec(part, "entity_0", ["entity_0"])
    assert normalized.continuum is not None
    assert normalized.continuum.spacing_m == (0.1, 0.1, 0.1)

    # Verify pinhole ray sliding preserves exact ray direction from camera origin.
    cam = (0.0, -1.0, 0.4)
    pt = (0.2, 0.4, 0.2)
    slid, lam = _ray_slide_to_y(pt, cam, 0.0)
    assert abs(slid[1] - 0.0) < 1e-6
    v_old = np.asarray(pt) - np.asarray(cam)
    v_new = np.asarray(slid) - np.asarray(cam)
    np.testing.assert_allclose(v_new, v_old * lam, atol=1e-6)

    # Verify pitched camera-to-world preserves z_world=0 on a tilted synthetic tabletop plane.
    pitch = float(np.deg2rad(20.0))
    yy, xx = np.mgrid[0:48, 0:64]
    pts = np.zeros((48, 64, 3), dtype=np.float32)
    z_c = 1.0 + (48 - yy) * 0.02
    # Plane: y_c * cos(pitch) + z_c * sin(pitch) = 0.5  -> horizontal tabletop in world coords!
    y_c = (0.5 - z_c * np.sin(pitch)) / np.cos(pitch)
    pts[..., 0] = (xx - 32) * 0.01
    pts[..., 1] = y_c
    pts[..., 2] = z_c
    fg = np.zeros((48, 64), dtype=bool)
    fg[12:24, 24:40] = True
    est_pitch = _estimate_table_pitch_rad(pts, np.ones((48, 64), dtype=bool), fg, True)
    assert abs(np.rad2deg(est_pitch) - 20.0) < 1.5
    world = _camera_to_world_points(pts, z_ref=1.0, z_floor=-0.5, pitch_rad=est_pitch)
    assert float(world[~fg, 2].std()) < 0.015


def test_mask_bbox_backprojection_contact_closure_and_bilateral_weld() -> None:
    import numpy as np

    from real2sim_layered.agent.orchestrator import SceneExecutionResult
    from real2sim_layered.cli import _committed_render_ir
    from real2sim_layered.schemas import (
        ActivationMode,
        EntitySpec,
        FactorizedSceneIR,
        KeyframePose,
        MechanicsConstraintKind,
        MechanicsConstraintSpec,
        PartSpec,
        PreflightOutcome,
        PreflightReport,
    )
    from real2sim_layered.tools.depth_moge import (
        MoGe2DepthEstimator,
        _mask_bbox_3d,
        _WorldCalibration,
    )
    from real2sim_layered.tools.vlm import _normalize_ir_mechanics

    calib = _WorldCalibration(
        z_ref=1.0,
        z_floor=-0.2,
        depth_lo=0.8,
        depth_hi=1.2,
        pitch_rad=0.0,
        cam_pos=(0.0, -1.0, 0.2),
        fov_y_deg=45.0,
    )
    mask = np.zeros((100, 100), dtype=bool)
    mask[30:70, 40:60] = True
    res = _mask_bbox_3d(mask, z_cam=1.0, fov_y_deg=45.0, calib=calib, pc_y_span=0.04)
    assert res is not None
    center, (w_m, d_m, h_m) = res
    assert abs(center[0]) < 1e-4
    # Full 3D thickness must never choke image-plane width/height.
    assert d_m >= max(w_m, h_m) - 1e-6
    assert h_m > w_m * 1.8

    # Residual 20mm vertical gap between touching tongs and cup closes to zero.
    shift = MoGe2DepthEstimator._close_residual_aabb_gap(
        (0.0, 0.0, 0.05), (0.06, 0.06, 0.08), (0.0, 0.0, 0.15), (0.06, 0.04, 0.08)
    )
    assert shift[2] < -0.02

    # Bilateral coupling keeps carried target dynamic and adds contact exclusion during grasp.
    ir = FactorizedSceneIR(
        case_token="clip_0029",
        num_frames=20,
        entities=[
            EntitySpec(
                entity_id="tongs",
                label="tongs",
                is_kinematic_carrier=True,
                parts=[PartSpec(part_id="tongs", label="tongs")],
                keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.14))],
            ),
            EntitySpec(
                entity_id="cup",
                label="cup",
                is_kinematic_carrier=True,
                parts=[PartSpec(part_id="cup", label="cup")],
                keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.06))],
            ),
        ],
        constraints=[
            MechanicsConstraintSpec(
                constraint_id="grasp",
                kind=MechanicsConstraintKind.BILATERAL_COUPLING,
                part_a="tongs",
                part_b="cup",
                persistent=True,
            )
        ],
    )
    norm = _normalize_ir_mechanics(ir)
    assert norm.entities[1].is_kinematic_carrier is False
    assert any(
        c.kind == MechanicsConstraintKind.PAIRWISE_CONTACT_EXCLUSION for c in norm.constraints
    )
    exec_res = SceneExecutionResult(
        ir=norm,
        committed_modes={"tongs": ActivationMode.L1_DRIVEN, "cup": ActivationMode.L1_DRIVEN},
        preflight=PreflightReport(outcome=PreflightOutcome.PASS),
        backend_id="mujoco",
    )
    render_ir = _committed_render_ir(exec_res)
    assert render_ir is not None
    assert render_ir.entities[0].is_kinematic_carrier is True
    assert render_ir.entities[1].is_kinematic_carrier is False


def test_seat_touching_meshes_closes_exact_3d_surface_gap(tmp_path: Path) -> None:
    import numpy as np
    import trimesh

    from real2sim_layered.schemas import (
        CameraDepthBundle,
        CameraSpec,
        InstanceTrackBundle,
        LiftedAssetBundle,
        LiftedAssetRecord,
    )
    from real2sim_layered.tools import seat_touching_meshes_in_depth

    cup_path = tmp_path / "cup.obj"
    tongs_path = tmp_path / "tongs.obj"
    far_path = tmp_path / "far.obj"
    trimesh.creation.cylinder(radius=0.04, height=0.10, sections=16).export(str(cup_path))
    trimesh.creation.box(extents=(0.04, 0.02, 0.08)).export(str(tongs_path))
    trimesh.creation.box(extents=(0.05, 0.05, 0.05)).export(str(far_path))

    # Masks: cup and tongs share exact 1-px touching boundary; far is 10px away (not touching).
    m_cup = np.zeros((64, 64), dtype=np.uint8)
    m_cup[30:55, 20:40] = 255
    m_tongs = np.zeros((64, 64), dtype=np.uint8)
    m_tongs[10:30, 24:36] = 255
    m_far = np.zeros((64, 64), dtype=np.uint8)
    m_far[30:50, 50:62] = 255
    p_cup, p_tongs, p_far = tmp_path / "mc.png", tmp_path / "mt.png", tmp_path / "mf.png"
    for arr, path in ((m_cup, p_cup), (m_tongs, p_tongs), (m_far, p_far)):
        Image.fromarray(arr, mode="L").save(path)

    tracks = InstanceTrackBundle(
        cutoff_frame=2,
        frame_indices=[0, 1],
        instance_ids=["cup", "tongs", "far"],
        mask_paths_by_instance={"cup": {0: p_cup}, "tongs": {0: p_tongs}, "far": {0: p_far}},
    )
    # Cup top z = 0.05 + 0.05 = 0.10; tongs bottom z = 0.15 - 0.04 = 0.11 -> 10mm empty gap!
    depth = CameraDepthBundle(
        estimator_id="moge2_metric",
        camera=CameraSpec(name="input", position=(0.0, -1.0, 0.2)),
        positions_3d_by_instance={
            "cup": [(0, (0.0, 0.0, 0.05)), (1, (0.0, 0.0, 0.08))],
            "tongs": [(0, (0.0, 0.0, 0.15)), (1, (0.0, 0.0, 0.18))],
            "far": [(0, (0.12, 0.0, 0.05)), (1, (0.12, 0.0, 0.05))],
        },
    )
    assets = LiftedAssetBundle(
        lifter_id="hunyuan3d_2_full",
        assets={
            "cup": LiftedAssetRecord(entity_id="cup", mesh_path=cup_path),
            "tongs": LiftedAssetRecord(entity_id="tongs", mesh_path=tongs_path),
            "far": LiftedAssetRecord(entity_id="far", mesh_path=far_path),
        },
    )
    seated = seat_touching_meshes_in_depth(tracks, depth, assets, seat_margin_m=0.004)
    # Tongs should shift downward by 14mm (10mm gap + 4mm seat) across all frames; far untouched!
    assert seated.positions_3d_by_instance["tongs"][0][1][2] == pytest.approx(0.136, abs=1e-3)
    assert seated.positions_3d_by_instance["tongs"][1][1][2] == pytest.approx(0.166, abs=1e-3)
    assert seated.positions_3d_by_instance["far"][0][1] == (0.12, 0.0, 0.05)
