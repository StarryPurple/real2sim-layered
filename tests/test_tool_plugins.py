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
