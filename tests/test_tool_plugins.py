"""Unit tests for capability-declared perception, geometry, and factorized reasoner plugins."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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

    from real2sim_layered.schemas import (
        ConstitutiveKind,
        ContinuumPartSpec,
        MechanicalDomainKind,
        PartSpec,
    )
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
    # Reasoning layer must not rewrite engine-specific continuum discretization; it emits engine-agnostic MechanicalDomainSpec.
    assert normalized.mechanical_domain is not None
    assert normalized.mechanical_domain.domain_kind == MechanicalDomainKind.SOLID
    assert normalized.continuum is not None
    assert normalized.continuum.spacing_m == (0.025, 0.025, 0.025)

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


def test_mask_bbox_backprojection_and_bilateral_weld_preservation() -> None:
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
    from real2sim_layered.tools.depth_moge import _mask_bbox_3d, _WorldCalibration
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
    assert d_m >= max(w_m, h_m) - 1e-6
    assert h_m > w_m * 1.8

    # Bilateral coupling keeps carried target dynamic without silently muting collisions.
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
    assert not any(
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


def test_ray_contact_invariant_non_circular_and_non_penetrating() -> None:
    import numpy as np

    from real2sim_layered.agent import resolve_ray_consistent_contacts
    from real2sim_layered.schemas import (
        CameraDepthBundle,
        CameraSpec,
        EntitySpec,
        FactorizedSceneIR,
        KeyframePose,
        MechanicsConstraintKind,
        MechanicsConstraintSpec,
        PartSpec,
    )
    from real2sim_layered.sim.backends import MuJoCoBackend

    cam_pos = np.array([0.0, -1.0, 0.15])
    depth = CameraDepthBundle(
        estimator_id="moge2_metric",
        camera=CameraSpec(name="input", position=(0.0, -1.0, 0.15)),
    )

    # 1. Pure 2D occlusion along the exact same ray (static rear box on floor): MUST NOT pull together.
    occluded_ir = FactorizedSceneIR(
        case_token="clip_occ",
        num_frames=10,
        fps=10.0,
        entities=[
            EntitySpec(
                entity_id="front_hand_tool",
                label="tool",
                is_kinematic_carrier=True,
                parts=[PartSpec(part_id="tool", label="tool", size_m=(0.06, 0.06, 0.06))],
                keyframes=[
                    KeyframePose(frame_idx=0, position=(0.0, -0.20, 0.06)),
                    KeyframePose(frame_idx=5, position=(0.05, -0.20, 0.06)),
                ],
            ),
            EntitySpec(
                entity_id="static_bg_box",
                label="box",
                is_kinematic_carrier=False,
                parts=[PartSpec(part_id="box", label="box", size_m=(0.06, 0.06, 0.06))],
                keyframes=[
                    KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.03)),
                    KeyframePose(frame_idx=5, position=(0.0, 0.0, 0.03)),
                ],
            ),
        ],
    )
    occ_res = resolve_ray_consistent_contacts(occluded_ir, depth)
    assert occ_res.resolved_pairs == ()
    assert occ_res.ir.entities[0].keyframes[0].position == (0.0, -0.20, 0.06)

    # 2. Newtonian anti-gravity lift with bilateral_coupling: MUST solve strictly on-ray with d >= 0.
    lifted_ir = FactorizedSceneIR(
        case_token="clip_lift",
        num_frames=10,
        fps=10.0,
        entities=[
            EntitySpec(
                entity_id="tongs",
                label="tongs",
                is_kinematic_carrier=True,
                parts=[PartSpec(part_id="tongs", label="tongs", size_m=(0.06, 0.06, 0.06))],
                keyframes=[
                    KeyframePose(frame_idx=0, position=(0.0, -0.15, 0.0735)),
                    KeyframePose(frame_idx=5, position=(0.0, -0.15, 0.14)),
                ],
            ),
            EntitySpec(
                entity_id="cup",
                label="cup",
                is_kinematic_carrier=False,
                parts=[PartSpec(part_id="cup", label="cup", size_m=(0.06, 0.06, 0.06))],
                keyframes=[
                    KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.03)),
                    KeyframePose(frame_idx=5, position=(0.0, 0.0, 0.095)),
                ],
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
    old_p = np.asarray(lifted_ir.entities[0].keyframes[0].position)
    lift_res = resolve_ray_consistent_contacts(lifted_ir, depth)
    assert len(lift_res.resolved_pairs) == 1
    new_p = np.asarray(lift_res.ir.entities[0].keyframes[0].position)
    # Strictly on calibrated camera ray (zero off-ray translation).
    assert float(np.linalg.norm(np.cross(new_p - cam_pos, old_p - cam_pos))) < 1e-8
    # Strictly non-penetrating tangent contact verified in MuJoCo.
    sess = MuJoCoBackend().compile(lift_res.ir)
    dist = sess.pair_signed_distance("tongs", "cup")
    assert 0.0 <= dist <= 0.001

    # 3. Unresolvable lateral mismatch (rays 10cm apart in X): NEVER teleport off-ray; emit diagnostic.
    miss_ir = lifted_ir.model_copy(deep=True)
    miss_ir.entities[0].keyframes[0].position = (0.14, -0.10, 0.08)
    miss_ir.entities[0].keyframes[1].position = (0.14, -0.10, 0.14)
    old_miss = np.asarray(miss_ir.entities[0].keyframes[0].position)
    miss_res = resolve_ray_consistent_contacts(miss_ir, depth)
    new_miss = np.asarray(miss_res.ir.entities[0].keyframes[0].position)
    assert float(np.linalg.norm(np.cross(new_miss - cam_pos, old_miss - cam_pos))) < 1e-8
    assert miss_res.residual_diagnostics
    assert "ray_contact_residual" in miss_res.residual_diagnostics[0]
