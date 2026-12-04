"""Tests for anonymization, prefix truncation, dynamic cue extraction, and physics routers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from PIL import Image

from real2sim_layered.agent import run_layered_hybrid_rollout
from real2sim_layered.schemas import (
    AssetBackend,
    DynamicCueSummary,
    InteractionGraph,
    InteractionInterval,
    LayeredMode,
    LineageKind,
    MvoikCase,
    ObjectEntity,
    PhysicalRegime,
    PhysicsRouter,
    PhysicsRouterOutput,
    VlmConfig,
)
from real2sim_layered.sim._mujoco import load_mjcf_model
from real2sim_layered.tools import (
    DEFAULT_PROBE_MANIFEST,
    HeuristicColdStartRouter,
    OpenAICompatVlmClient,
    VlmExtractionResult,
    ZeroShotVlmRouter,
    anonymize_case_token,
    extract_case_dynamic_cues,
    extract_dynamic_cues,
    truncate_case_prefix,
)
from real2sim_layered.tools.vlm import _build_ikg_prompt


def _save_rgba(path: Path, arr: np.ndarray) -> Path:
    Image.fromarray(arr, mode="RGBA").save(path)
    return path


def _make_rect_frame(
    height: int,
    width: int,
    rects: list[tuple[int, int, int, int, tuple[int, int, int, int]]],
) -> np.ndarray:
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    for y0, y1, x0, x1, rgba in rects:
        arr[y0:y1, x0:x1, :] = rgba
    return arr


def _make_synthetic_case(tmp_path: Path, case_id: str, num_frames: int = 10) -> MvoikCase:
    in_dir = tmp_path / "with_gt" / "input" / case_id
    ev_dir = tmp_path / "with_gt" / "eval_gt" / case_id
    in_dir.mkdir(parents=True, exist_ok=True)
    eval_0 = ev_dir / "eval_0"
    eval_1 = ev_dir / "eval_1"
    eval_0.mkdir(parents=True, exist_ok=True)
    eval_1.mkdir(parents=True, exist_ok=True)

    frame_arr = _make_rect_frame(48, 64, [(12, 36, 16, 48, (200, 120, 60, 255))])
    input_frames: list[Path] = []
    eval_0_frames: list[Path] = []
    eval_1_frames: list[Path] = []
    for idx in range(num_frames):
        input_frames.append(_save_rgba(in_dir / f"{idx:06d}.png", frame_arr))
        eval_0_frames.append(_save_rgba(eval_0 / f"{idx:06d}.png", frame_arr))
        eval_1_frames.append(_save_rgba(eval_1 / f"{idx:06d}.png", frame_arr))

    return MvoikCase(
        case_id=case_id,
        split="with_gt",
        regime=PhysicalRegime.TOPOLOGICAL_SPLIT,
        input_dir=in_dir,
        eval_gt_dir=ev_dir,
        input_frames=input_frames,
        eval_views={"eval_0": eval_0_frames, "eval_1": eval_1_frames},
        num_frames=num_frames,
        width=64,
        height=48,
    )


def _route_via_protocol(
    router: PhysicsRouter,
    case: MvoikCase,
    cues: DynamicCueSummary,
    *,
    max_frames: int = 8,
) -> PhysicsRouterOutput:
    return router.route(case, cues, max_frames=max_frames)


def test_anonymize_case_token_strips_case_and_regime_names() -> None:
    forbidden_words = (
        "brick",
        "fall",
        "cups",
        "uncover",
        "press",
        "ball",
        "cut",
        "apple",
        "syringe",
        "cola",
        "rigid",
        "deformable",
        "topological",
        "split",
        "multiphysics",
        "ood",
        "occluded",
    )
    for spec in DEFAULT_PROBE_MANIFEST.cases:
        token = anonymize_case_token(spec.case_id)
        assert re.fullmatch(r"clip_\d{4}", token), f"Unexpected token format: {token}"
        for word in forbidden_words:
            assert word not in token

    assert anonymize_case_token("0004_brick_fall_1") == "clip_0004"
    assert anonymize_case_token("0000_cut_apple_1") == "clip_0000"
    assert anonymize_case_token("clip_0004") == "clip_0004"

    non_numeric = anonymize_case_token("cut_apple_topological_split")
    assert re.fullmatch(r"clip_[0-9a-f]{4}", non_numeric)
    for word in forbidden_words:
        assert word not in non_numeric


def test_truncate_case_prefix_drops_tail_frames_and_eval_views(tmp_path: Path) -> None:
    case = _make_synthetic_case(tmp_path, "0000_cut_apple_1", num_frames=10)
    truncated, cutoff = truncate_case_prefix(case, prefix_ratio=0.8)

    assert cutoff == 8
    assert truncated.num_frames == 8
    assert len(truncated.input_frames) == 8
    assert truncated.input_frames == case.input_frames[:8]
    assert truncated.eval_views == {}

    # Original case must remain untouched.
    assert case.num_frames == 10
    assert len(case.input_frames) == 10
    assert set(case.eval_views.keys()) == {"eval_0", "eval_1"}

    for bad_ratio in (0.0, 1.0, -0.1, 1.2):
        with pytest.raises(ValueError, match="prefix_ratio"):
            truncate_case_prefix(case, prefix_ratio=bad_ratio)


def test_extract_dynamic_cues_detects_split_component_increase(tmp_path: Path) -> None:
    frames: list[Path] = []
    for idx in range(6):
        if idx < 3:
            rects = [(14, 34, 16, 48, (220, 60, 60, 255))]
        else:
            rects = [
                (14, 34, 8, 22, (220, 60, 60, 255)),
                (14, 34, 42, 56, (220, 60, 60, 255)),
            ]
        frames.append(
            _save_rgba(tmp_path / f"split_{idx:02d}.png", _make_rect_frame(48, 64, rects))
        )

    cues = extract_dynamic_cues(frames, max_frames=6, target_size=(64, 48))
    assert cues.cutoff_frame == 6
    assert cues.detected_split_frame == 3


def test_extract_dynamic_cues_detects_area_compression_peak(tmp_path: Path) -> None:
    rect_by_frame = [
        [(8, 40, 16, 48, (80, 160, 220, 255))],
        [(8, 40, 16, 48, (80, 160, 220, 255))],
        [(16, 32, 22, 42, (80, 160, 220, 255))],
        [(10, 38, 18, 46, (80, 160, 220, 255))],
        [(8, 40, 16, 48, (80, 160, 220, 255))],
    ]
    frames = [
        _save_rgba(tmp_path / f"comp_{idx:02d}.png", _make_rect_frame(48, 64, rects))
        for idx, rects in enumerate(rect_by_frame)
    ]

    cues = extract_dynamic_cues(frames, max_frames=5, target_size=(64, 48))
    assert cues.detected_split_frame is None
    assert cues.detected_compression_peak == 2


def test_extract_dynamic_cues_respects_cutoff_frame_strictly(tmp_path: Path) -> None:
    case = _make_synthetic_case(tmp_path, "0004_brick_fall_1", num_frames=10)
    frames = list(case.input_frames)

    cues_before = extract_dynamic_cues(frames, max_frames=8, target_size=(64, 48), cutoff_frame=8)
    assert cues_before.cutoff_frame == 8
    assert all(idx < 8 for idx in cues_before.frame_indices)
    assert cues_before.detected_split_frame is None
    assert cues_before.detected_compression_peak is None

    # Mutate tail frames after cutoff_frame into a split + tiny compressed blob.
    mutated_tail = _make_rect_frame(
        48,
        64,
        [
            (2, 10, 2, 10, (10, 250, 10, 255)),
            (36, 44, 52, 60, (250, 10, 250, 255)),
        ],
    )
    for tail_path in frames[8:]:
        _save_rgba(tail_path, mutated_tail)

    cues_after = extract_dynamic_cues(frames, max_frames=8, target_size=(64, 48), cutoff_frame=8)
    assert cues_after == cues_before

    truncated, cutoff = truncate_case_prefix(case, prefix_ratio=0.8)
    cues_from_case = extract_case_dynamic_cues(truncated, max_frames=8, target_size=(64, 48))
    assert cutoff == 8
    assert cues_from_case == cues_before


def test_heuristic_cold_start_router_protocol_and_no_case_leak(tmp_path: Path) -> None:
    case = _make_synthetic_case(tmp_path, "0000_cut_apple_1", num_frames=10)
    router = HeuristicColdStartRouter()

    split_cues = DynamicCueSummary(cutoff_frame=8, detected_split_frame=4)
    split_out = _route_via_protocol(router, case, split_cues, max_frames=6)
    assert split_out.case_token == "clip_0000"
    assert split_out.dominant_regime == PhysicalRegime.TOPOLOGICAL_SPLIT
    assert split_out.object_decisions[0].lineage == LineageKind.PRE_BISECTED
    assert len(split_out.constraints) == 1
    assert split_out.constraints[0].release_frame == 4
    assert len(split_out.handover_windows) == 1
    assert "apple" not in split_out.case_token
    assert "apple" not in split_out.ikg.case_id
    assert "apple" not in split_out.ikg.summary
    assert "cut" not in split_out.ikg.case_id

    comp_cues = DynamicCueSummary(cutoff_frame=8, detected_compression_peak=3)
    comp_out = _route_via_protocol(router, case, comp_cues)
    assert comp_out.dominant_regime == PhysicalRegime.DEFORMABLE
    assert comp_out.object_decisions[0].lineage == LineageKind.FLEX_CAGE
    assert comp_out.object_decisions[0].mode == LayeredMode.L3_FLEX
    assert len(comp_out.flex_cages) == 1

    rigid_cues = DynamicCueSummary(cutoff_frame=8)
    rigid_out = _route_via_protocol(router, case, rigid_cues)
    assert rigid_out.dominant_regime == PhysicalRegime.RIGID
    assert rigid_out.object_decisions[0].lineage == LineageKind.RIGID_FREE


def test_heuristic_split_children_are_live_mujoco_payloads(tmp_path: Path) -> None:
    case = _make_synthetic_case(tmp_path, "0000_cut_apple_1")
    split = _make_rect_frame(
        48, 64, [(12, 36, 8, 22, (220, 60, 60, 255)), (12, 36, 42, 56, (220, 60, 60, 255))]
    )
    for frame in case.input_frames[4:]:
        _save_rgba(frame, split)
    cues = extract_case_dynamic_cues(case)
    assert cues.detected_split_frame == 4

    result = run_layered_hybrid_rollout(
        case, HeuristicColdStartRouter(), cues=cues, base_objects=[], num_steps=20
    )
    assert result.diagnostics is not None
    assert result.diagnostics.stable
    assert result.diagnostics.warning_flags == {}
    left, right = result.plan.objects
    assert (left.object_id, right.object_id) == ("obj_primary_left", "obj_primary_right")
    assert left.keyframes[0].position[0] < right.keyframes[0].position[0]
    [weld] = result.plan.constraints
    assert (weld.body_a, weld.body_b, weld.release_frame) == (left.object_id, right.object_id, 4)
    assert result.plan.handover_windows[0].object_ids == [left.object_id, right.object_id]
    model = load_mjcf_model(result.mjcf_xml)
    assert model.neq == 1
    assert model.body(left.object_id).id != model.body(right.object_id).id


class _MockVlmClient:
    """Mock client matching OpenAICompatVlmClient.extract_ikg and capturing prompt inputs."""

    def __init__(self) -> None:
        self.received_case_ids: list[str] = []
        self.received_prompts: list[str] = []
        self.received_blind_flags: list[bool] = []
        self.received_max_frames: list[int] = []

    def extract_ikg(
        self,
        case: MvoikCase,
        max_frames: int = 6,
        *,
        blind_case_id: bool = True,
    ) -> VlmExtractionResult:
        self.received_case_ids.append(case.case_id)
        self.received_blind_flags.append(blind_case_id)
        self.received_max_frames.append(max_frames)
        self.received_prompts.append(
            _build_ikg_prompt(case, [0, 2, 4], blind_case_id=blind_case_id)
        )

        graph = InteractionGraph(
            case_id=case.case_id,
            summary="A sharp blade slices a round object into two halves.",
            dominant_regime=PhysicalRegime.TOPOLOGICAL_SPLIT,
            recommended_backend=AssetBackend.SIM_PROXY,
            objects=[
                ObjectEntity(
                    object_id="obj_target",
                    label="round_fruit",
                    primitive_proxy="sphere",
                    is_dynamic=True,
                    material_hint="fruit_cuttable",
                )
            ],
            intervals=[
                InteractionInterval(
                    start_frame=0,
                    end_frame=max(0, case.num_frames - 1),
                    subject_id="blade",
                    object_id="obj_target",
                    action="slices",
                    contact_expected=True,
                    requires_physics_escalation=True,
                    regime=PhysicalRegime.TOPOLOGICAL_SPLIT,
                )
            ],
            confidence=0.9,
        )
        return VlmExtractionResult(
            graph=graph,
            prompt_tokens=110,
            completion_tokens=40,
            total_tokens=150,
            raw_text="{}",
        )


class _RecordingCompletions:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.messages_log: list[list[dict[str, Any]]] = []

    def create(self, **kwargs: Any) -> Any:
        self.messages_log.append(kwargs["messages"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self._payload)))],
            usage=SimpleNamespace(prompt_tokens=90, completion_tokens=30),
        )


class _RecordingChat:
    def __init__(self, completions: _RecordingCompletions) -> None:
        self.completions = completions


class _RecordingOpenAIClient:
    def __init__(self, completions: _RecordingCompletions) -> None:
        self.chat = _RecordingChat(completions)


def test_zero_shot_vlm_router_protocol_and_no_prompt_leak(tmp_path: Path) -> None:
    raw_case_id = "0000_cut_apple_1"
    case = _make_synthetic_case(tmp_path, raw_case_id, num_frames=10)
    truncated, _ = truncate_case_prefix(case, prefix_ratio=0.8)
    cues = DynamicCueSummary(cutoff_frame=8, detected_split_frame=5)

    mock_client = _MockVlmClient()
    router = ZeroShotVlmRouter(client=cast(OpenAICompatVlmClient, mock_client))

    output = _route_via_protocol(router, truncated, cues, max_frames=6)

    assert mock_client.received_case_ids == ["clip_0000"]
    assert mock_client.received_blind_flags == [True]
    assert mock_client.received_max_frames == [6]
    assert len(mock_client.received_prompts) == 1
    blind_prompt = mock_client.received_prompts[0]
    assert "Clip ID: clip_0000" in blind_prompt
    assert raw_case_id not in blind_prompt
    assert "apple" not in blind_prompt.lower()
    assert "cut_apple" not in blind_prompt.lower()

    assert output.case_token == "clip_0000"
    assert output.router_tag == "zero_shot_vlm"
    assert output.tokens_used == 150
    assert output.dominant_regime == PhysicalRegime.TOPOLOGICAL_SPLIT
    assert len(output.constraints) == 1
    assert output.constraints[0].release_frame == 5

    # End-to-end check through real OpenAICompatVlmClient.extract_ikg.
    completions = _RecordingCompletions(
        {
            "case_id": "clip_0000",
            "summary": "An object splits into two rigid halves.",
            "dominant_regime": "topological_split",
            "recommended_backend": "sim_proxy",
            "objects": [
                {
                    "object_id": "obj_target",
                    "label": "round_object",
                    "primitive_proxy": "sphere",
                    "is_dynamic": True,
                    "material_hint": "fruit_cuttable",
                }
            ],
            "intervals": [
                {
                    "start_frame": 0,
                    "end_frame": 7,
                    "subject_id": "blade",
                    "object_id": "obj_target",
                    "action": "splits",
                    "contact_expected": True,
                    "occlusion_expected": False,
                    "requires_physics_escalation": True,
                    "regime": "topological_split",
                }
            ],
            "confidence": 0.85,
        }
    )
    real_client = OpenAICompatVlmClient(VlmConfig(), client=_RecordingOpenAIClient(completions))
    e2e_out = _route_via_protocol(
        ZeroShotVlmRouter(client=real_client), truncated, cues, max_frames=4
    )
    assert e2e_out.case_token == "clip_0000"
    assert e2e_out.tokens_used == 120
    user_text = completions.messages_log[0][1]["content"][0]["text"]
    assert "Clip ID: clip_0000" in user_text
    assert raw_case_id not in user_text
    assert "apple" not in user_text.lower()
