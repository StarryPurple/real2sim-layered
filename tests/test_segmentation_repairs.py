"""Unit tests for Track S segmentation, identity, crop cleanliness, and topology repairs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from real2sim_layered.schemas import InstanceProvenance, MvoikCase, PhysicalRegime
from real2sim_layered.tools.sam2_tracker import (
    GroundedSam2Tracker,
    _resolve_exclusive_masks,
    _save_isolated_crop,
    admit_residual_candidates,
    compute_crop_occlusion_ratio,
    deduplicate_ghost_tracks,
    detect_topological_split_for_instance,
    detect_topological_splits,
    discover_residual_foreground,
    raw_prob_iou,
    select_best_crop_frame,
    trim_shared_border,
)
from real2sim_layered.tools.trackers import AlphaConnectedComponentTracker


def _write_rgba(path: Path, rgba: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(path)
    return path


def _make_case(tmp_path: Path, frames: list[np.ndarray], case_id: str = "0000_test") -> MvoikCase:
    paths = [_write_rgba(tmp_path / "in" / f"{i:04d}.png", arr) for i, arr in enumerate(frames)]
    h, w = frames[0].shape[:2]
    return MvoikCase(
        case_id=case_id,
        regime=PhysicalRegime.RIGID,
        input_dir=tmp_path / "in",
        eval_gt_dir=tmp_path / "gt",
        input_frames=paths,
        eval_views={},
        num_frames=len(paths),
        width=w,
        height=h,
    )


def _rect_mask(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def _rect_score(h: int, w: int, y0: int, y1: int, x0: int, x1: int, val: float = 0.9) -> np.ndarray:
    s = np.zeros((h, w), dtype=np.float32)
    s[y0:y1, x0:x1] = val
    return s


def test_pre_exclusive_ghost_deduplication_merges_overlapping_cup_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h, w = 80, 120
    # Two real cups: left cup [20:60, 10:45], right cup [20:60, 70:105].
    cup_a = _rect_score(h, w, 20, 60, 10, 45, 0.92)
    # Ghost duplicate shifted by 2 px on the SAME left cup (high IoU > 0.80).
    cup_a_ghost = _rect_score(h, w, 22, 58, 12, 43, 0.85)
    cup_b = _rect_score(h, w, 20, 60, 70, 105, 0.90)

    iou, cont = raw_prob_iou(cup_a, cup_a_ghost)
    assert iou >= 0.55
    assert cont >= 0.80

    seeds = [
        {
            "label": "white cup",
            "sampled_pos": 0,
            "box_px": (10.0, 20.0, 45.0, 60.0),
            "confidence": 0.8,
        },
        {
            "label": "object",
            "sampled_pos": 0,
            "box_px": (12.0, 22.0, 43.0, 58.0),
            "confidence": 0.4,
        },
        {
            "label": "orange cup",
            "sampled_pos": 0,
            "box_px": (70.0, 20.0, 105.0, 60.0),
            "confidence": 0.75,
        },
    ]
    raw_scores = [[cup_a, cup_a_ghost, cup_b] for _ in range(4)]
    dedup_seeds, dedup_scores = deduplicate_ghost_tracks(seeds, raw_scores)
    assert len(dedup_seeds) == 2
    assert [s["label"] for s in dedup_seeds] == ["white cup", "orange cup"]

    # After exclusive assignment, left cup stays intact (not carved into two halves).
    fg = (cup_a > 0) | (cup_b > 0)
    excl = _resolve_exclusive_masks(dedup_scores[0], fg)
    assert len(excl) == 2
    assert int(excl[0].sum()) == int((cup_a > 0).sum())
    assert int(excl[1].sum()) == int((cup_b > 0).sum())

    # Transient 1-of-6-frame overlap between distinct moving objects MUST NOT merge.
    transient_scores = []
    for t in range(6):
        if t == 3:
            transient_scores.append([cup_a, _rect_score(h, w, 22, 58, 12, 43, 0.85)])
        else:
            transient_scores.append([cup_a, cup_b])
    kept_distinct, _ = deduplicate_ghost_tracks(seeds[:2], transient_scores)
    assert len(kept_distinct) == 2

    # Verify full tracker pipeline collapses ghost cup before exclusive assignment.
    frames = []
    for _ in range(4):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[20:60, 10:45] = (230, 230, 230, 255)
        rgba[20:60, 70:105] = (230, 120, 30, 255)
        frames.append(rgba)
    case = _make_case(tmp_path, frames, case_id="0031_cups_change_position")
    tracker = GroundedSam2Tracker(device="cpu", mask_out_dir=tmp_path / "masks")
    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", lambda *_a, **_k: raw_scores)
    bundle = tracker.track(case)
    assert bundle.instance_ids == ["entity_0", "entity_1"]
    assert bundle.labels_by_instance == {"entity_0": "white cup", "entity_1": "orange cup"}


def test_select_best_crop_frame_and_shared_border_trim_preserve_tracking_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h, w = 80, 120
    # Frame 0: entity_0 [20:50, 20:50] directly touches entity_1 [20:50, 50:80] (glued border).
    # Frame 1: entity_0 [20:49, 18:47] (slightly smaller, 93% area) cleanly separated from entity_1 [20:50, 65:95].
    # Frame 2: entity_0 [0:30, 0:30] touches top-left image border.
    m0_frames = [
        _rect_mask(h, w, 20, 50, 20, 50),
        _rect_mask(h, w, 20, 49, 18, 47),
        _rect_mask(h, w, 0, 30, 0, 30),
    ]
    m1_frames = [
        _rect_mask(h, w, 20, 50, 50, 80),
        _rect_mask(h, w, 20, 50, 65, 95),
        _rect_mask(h, w, 20, 50, 65, 95),
    ]
    occ_touching = compute_crop_occlusion_ratio(m0_frames[0], m1_frames[0])
    occ_clean = compute_crop_occlusion_ratio(m0_frames[1], m1_frames[1])
    assert occ_touching > 0.20
    assert occ_clean == 0.0

    best_t, best_occ, top_pos = select_best_crop_frame(m0_frames, m1_frames, top_k=3)
    assert best_t == 1
    assert best_occ == 0.0
    assert top_pos[0] == 1
    assert len(top_pos) == 3

    # Shared-border trim removes ONLY columns 48..49 adjacent to m1_frames[0], leaving outer edges intact.
    trimmed = trim_shared_border(m0_frames[0], m1_frames[0], trim_px=2)
    assert not trimmed[:, 48:50].any()  # Shared right edge trimmed by 2 px
    assert trimmed[20, 20]  # Free top-left corner untouched
    assert trimmed[49, 20]  # Free bottom-left corner untouched
    assert trimmed[20, 47]  # Interior adjacent to trim untouched
    # Original tracking mask is untouched.
    assert m0_frames[0][20:50, 48:50].all()

    # End-to-end check: touching on ALL frames -> tracking mask un-eroded, crop removes neighbor edge.
    frames = []
    for _ in range(3):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[20:50, 20:50] = (200, 40, 40, 255)  # red object
        rgba[20:50, 50:80] = (30, 190, 60, 255)  # green neighbor touching at x=50
        # Paint distinctive bleed marker right on the touching edge (x=48..49)
        rgba[20:50, 48:50] = (250, 250, 0, 255)
        frames.append(rgba)
    case = _make_case(tmp_path, frames, case_id="0019_flip_lid")
    tracker = GroundedSam2Tracker(
        device="cpu", mask_out_dir=tmp_path / "masks", crop_out_dir=tmp_path / "crops"
    )
    raw_scores = [
        [
            _rect_score(h, w, 20, 50, 20, 50, 0.9),
            _rect_score(h, w, 20, 50, 50, 80, 0.9),
        ]
        for _ in range(3)
    ]
    seeds = [
        {"label": "lid", "sampled_pos": 0, "box_px": (20.0, 20.0, 50.0, 50.0), "confidence": 0.9},
        {
            "label": "gripper",
            "sampled_pos": 0,
            "box_px": (50.0, 20.0, 80.0, 50.0),
            "confidence": 0.9,
        },
    ]
    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", lambda *_a, **_k: raw_scores)

    bundle = tracker.track(case)
    assert bundle.crop_occlusion_ratio_by_instance["entity_0"] == pytest.approx(occ_touching)
    assert len(bundle.multi_crop_paths_by_instance["entity_0"]) == 3
    assert (
        bundle.multi_crop_paths_by_instance["entity_0"][0] == bundle.cropped_rgba_paths["entity_0"]
    )

    # Saved tracking mask is UN-ERODED (full 30x30 = 900 px).
    with Image.open(bundle.mask_paths_by_instance["entity_0"][0]) as img:
        saved_track_mask = np.asarray(img) > 127
    assert int(saved_track_mask.sum()) == 900
    assert saved_track_mask[20:50, 48:50].all()

    # Saved crop has the 2px touching-border bleed marker removed while keeping red object pixels.
    with Image.open(bundle.cropped_rgba_paths["entity_0"]) as img:
        crop_rgba = np.asarray(img.convert("RGBA"))
    fg_rgb = crop_rgba[crop_rgba[..., 3] > 0, :3]
    assert fg_rgb.size > 0
    assert not np.any((fg_rgb[:, 0] == 250) & (fg_rgb[:, 1] == 250) & (fg_rgb[:, 2] == 0))
    assert np.all((fg_rgb[:, 0] == 200) & (fg_rgb[:, 1] == 40) & (fg_rgb[:, 2] == 40))


def test_residual_foreground_discovery_promotes_revealed_ball_at_frame_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h, w = 80, 120
    frames = []
    cup_scores = []
    for t in range(8):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        # Cup stays at [15:45, 15:45] (lifted slightly at t>=5).
        rgba[15:45, 15:45] = (220, 220, 220, 255)
        # 1-px thin sliver outside cup mask (must NOT trigger false residual object).
        rgba[15:45, 45:46] = (220, 220, 220, 255)
        # Hidden green ball revealed starting at frame 5 at [50:66, 70:86] (256 px).
        if t >= 5:
            rgba[50:66, 70:86] = (40, 200, 70, 255)
        frames.append(rgba)
        cup_scores.append([_rect_score(h, w, 15, 45, 15, 45, 0.92)])

    # Direct helper check.
    fg_alphas = [f[..., 3] >= 100 for f in frames]
    tracked = [[_rect_mask(h, w, 15, 45, 15, 45)] for _ in range(8)]
    discovered = discover_residual_foreground(fg_alphas, tracked)
    assert len(discovered) == 1
    assert all(not discovered[0][t].any() for t in range(5))
    assert all(int(discovered[0][t].sum()) == 256 for t in range(5, 8))

    # Full pipeline check.
    case = _make_case(tmp_path, frames, case_id="0033_uncovered_ball")
    tracker = GroundedSam2Tracker(device="cpu", mask_out_dir=tmp_path / "masks")
    seeds = [
        {
            "label": "white cup",
            "sampled_pos": 0,
            "box_px": (15.0, 15.0, 45.0, 45.0),
            "confidence": 0.9,
        }
    ]
    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", lambda *_a, **_k: cup_scores)

    bundle = tracker.track(case)
    assert bundle.instance_ids == ["entity_0", "entity_1"]
    assert bundle.first_visible_frame_by_instance["entity_0"] == 0
    assert bundle.first_visible_frame_by_instance["entity_1"] == 5
    assert bundle.visibility_by_instance["entity_1"] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def test_strict_two_cc_split_detection_vs_transient_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h, w = 80, 120
    # True sustained split: 1 CC on frames 0..2, 2 well-separated CCs on frames 3..5.
    split_frames = []
    split_scores = []
    for t in range(6):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        score = np.zeros((h, w), dtype=np.float32)
        if t < 3:
            rgba[25:55, 45:75] = (210, 60, 60, 255)
            score[25:55, 45:75] = 0.9
        else:
            shift = (t - 2) * 4
            rgba[25:55, 30 - shift : 46 - shift] = (210, 60, 60, 255)
            rgba[25:55, 74 + shift : 90 + shift] = (210, 60, 60, 255)
            score[25:55, 30 - shift : 46 - shift] = 0.9
            score[25:55, 74 + shift : 90 + shift] = 0.9
        split_frames.append(rgba)
        split_scores.append([score])

    case = _make_case(tmp_path / "split", split_frames, case_id="0023_card_deck")
    tracker = GroundedSam2Tracker(device="cpu")
    seeds = [
        {
            "label": "card deck",
            "sampled_pos": 0,
            "box_px": (45.0, 25.0, 75.0, 55.0),
            "confidence": 0.9,
        }
    ]
    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", lambda *_a, **_k: split_scores)

    bundle = tracker.track(case)
    assert bundle.detected_split_frame == 3
    assert "entity_0_split_1" in bundle.instance_ids
    assert bundle.split_parent_by_instance == {"entity_0_split_1": "entity_0"}
    assert bundle.first_visible_frame_by_instance["entity_0_split_1"] == 3
    assert bundle.visibility_by_instance["entity_0_split_1"] == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    assert bundle.provenance_by_instance == {
        "entity_0": InstanceProvenance.SEEDED,
        "entity_0_split_1": InstanceProvenance.SPLIT_CHILD,
    }

    # Transient 1-frame gap (frame 2 only, then re-merged on frames 3..4) -> NO false split!
    transient_masks = [
        [_rect_mask(h, w, 25, 55, 45, 75)],
        [_rect_mask(h, w, 25, 55, 45, 75)],
        [_rect_mask(h, w, 25, 55, 25, 41) | _rect_mask(h, w, 25, 55, 79, 95)],
        [_rect_mask(h, w, 25, 55, 45, 75)],
        [_rect_mask(h, w, 25, 55, 45, 75)],
    ]
    out_ids, _, _, split_parent, split_frame = detect_topological_splits(
        ["entity_0"], {"entity_0": "card deck"}, transient_masks, [0, 1, 2, 3, 4]
    )
    assert split_frame is None
    assert split_parent == {}
    assert out_ids == ["entity_0"]

    # AlphaConnectedComponentTracker also rejects transient 1-frame gaps.
    transient_rgba = []
    for m_list in transient_masks:
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[m_list[0]] = (180, 90, 40, 255)
        transient_rgba.append(arr)
    transient_case = _make_case(tmp_path / "transient", transient_rgba)
    alpha_tracks = AlphaConnectedComponentTracker(target_size=(120, 80)).track(transient_case)
    assert alpha_tracks.detected_split_frame is None
    assert alpha_tracks.first_visible_frame_by_instance == {"entity_0": 0}


def test_empty_occluded_mask_does_not_fallback_to_union_foreground(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h, w = 80, 100
    frames = []
    raw_scores = []
    for t in range(4):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[15:45, 15:45] = (200, 60, 60, 255)  # entity_0 always visible
        if t != 2:
            rgba[45:65, 65:85] = (40, 180, 90, 255)  # entity_1 occluded on frame 2
        frames.append(rgba)
        s0 = _rect_score(h, w, 15, 45, 15, 45, 0.92)
        if t == 2:
            # Tiny 9-px noisy sliver (< 16 px threshold) while occluded.
            s1 = _rect_score(h, w, 50, 53, 70, 73, 0.6)
        else:
            s1 = _rect_score(h, w, 45, 65, 65, 85, 0.90)
        raw_scores.append([s0, s1])

    case = _make_case(tmp_path, frames, case_id="0029_occluded")
    tracker = GroundedSam2Tracker(
        device="cpu", mask_out_dir=tmp_path / "masks", crop_out_dir=tmp_path / "crops"
    )
    seeds = [
        {"label": "cup", "sampled_pos": 0, "box_px": (15.0, 15.0, 45.0, 45.0), "confidence": 0.9},
        {"label": "ball", "sampled_pos": 0, "box_px": (65.0, 45.0, 85.0, 65.0), "confidence": 0.9},
    ]
    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", lambda *_a, **_k: raw_scores)

    bundle = tracker.track(case)
    assert bundle.visibility_by_instance["entity_1"] == [1.0, 1.0, 0.0, 1.0]
    # Saved mask on frame 2 is explicit all-zero (NEVER union foreground).
    with Image.open(bundle.mask_paths_by_instance["entity_1"][2]) as img:
        occluded_mask = np.asarray(img)
    assert int(occluded_mask.sum()) == 0

    # _save_isolated_crop on empty mask must stay transparent, never leaking union foreground.
    empty_crop_path = _save_isolated_crop(
        frames[0], np.zeros((h, w), dtype=bool), tmp_path / "empty_crop.png"
    )
    with Image.open(empty_crop_path) as img:
        empty_rgba = np.asarray(img.convert("RGBA"))
    assert int(empty_rgba[..., 3].sum()) == 0


def test_strict_cutoff_frame_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h, w = 80, 100
    frames = []
    for t in range(8):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        if t < 4:
            rgba[20:50, 35:65] = (200, 80, 50, 255)
        else:
            # Split + new residual ball ONLY after cutoff_frame=4.
            rgba[20:50, 10:28] = (200, 80, 50, 255)
            rgba[20:50, 72:90] = (200, 80, 50, 255)
            rgba[55:72, 42:58] = (40, 200, 80, 255)
        frames.append(rgba)

    case = _make_case(tmp_path, frames, case_id="0099_prefix_leak_guard")
    # Replace post-cutoff files with unreadable sentinel paths to prove they are NEVER touched.
    forbidden = [tmp_path / "in" / f"forbidden_{t}.png" for t in range(4, 8)]
    case = case.model_copy(update={"input_frames": case.input_frames[:4] + forbidden})

    tracker = GroundedSam2Tracker(device="cpu")
    seeds = [
        {"label": "block", "sampled_pos": 0, "box_px": (35.0, 20.0, 65.0, 50.0), "confidence": 0.9}
    ]
    seen_frame_counts: list[int] = []

    def fake_video_prop(
        _s: list[dict[str, Any]],
        rgb_pils: list[Image.Image],
        _fg: list[np.ndarray],
        width: int,
        height: int,
    ) -> list[list[np.ndarray]]:
        seen_frame_counts.append(len(rgb_pils))
        return [[_rect_score(height, width, 20, 50, 35, 65, 0.9)] for _ in rgb_pils]

    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", fake_video_prop)

    bundle = tracker.track(case, cutoff_frame=4)
    assert bundle.cutoff_frame == 4
    assert bundle.frame_indices == [0, 1, 2, 3]
    assert seen_frame_counts == [4]
    assert bundle.instance_ids == ["entity_0"]
    assert bundle.detected_split_frame is None


def test_sam2_video_bidirectional_propagation_and_framewise_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h, w = 40, 60
    n_frames = 5
    rgb_pils = [Image.new("RGB", (w, h), (255, 255, 255)) for _ in range(n_frames)]
    fg_alphas = [_rect_mask(h, w, 10, 30, 15, 45) for _ in range(n_frames)]
    seeds = [
        {"label": "cup", "sampled_pos": 2, "box_px": (15.0, 10.0, 45.0, 30.0), "confidence": 0.9}
    ]

    visited_calls: list[tuple[int, bool | None]] = []

    class _FakeSession:
        def __init__(self) -> None:
            self.resets = 0

        def reset_tracking_data(self) -> None:
            self.resets += 1

    class _FakeVideoProc:
        def init_video_session(self, **_kwargs: Any) -> _FakeSession:
            return _FakeSession()

        def add_inputs_to_inference_session(self, **_kwargs: Any) -> None:
            return None

        def post_process_masks(
            self, masks: list[torch.Tensor], original_sizes: list[tuple[int, int]], **_kwargs: Any
        ) -> list[torch.Tensor]:
            oh, ow = original_sizes[0]
            return [torch.nn.functional.interpolate(masks[0], size=(oh, ow), mode="bilinear")]

    class _FakeVideoModel:
        def __call__(self, *, inference_session: Any, frame_idx: int) -> Any:
            _ = inference_session
            visited_calls.append((frame_idx, None))
            logits = torch.full((1, 1, h, w), -5.0)
            logits[:, :, 10:30, 15:45] = 4.0
            return SimpleNamespace(
                frame_idx=frame_idx, pred_masks=logits, object_score_logits=torch.tensor([3.0])
            )

        def propagate_in_video_iterator(
            self,
            inference_session: Any,
            *,
            start_frame_idx: int,
            reverse: bool = False,
        ) -> Any:
            _ = inference_session
            seq = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, n_frames)
            for f_idx in seq:
                visited_calls.append((f_idx, reverse))
                # Mark frame 4 occluded via negative object_score_logits.
                obj_score = torch.tensor([-4.0] if f_idx == 4 else [3.0])
                logits = torch.full((1, 1, h, w), -5.0)
                logits[:, :, 10:30, 15:45] = 4.0
                yield SimpleNamespace(
                    frame_idx=f_idx, pred_masks=logits, object_score_logits=obj_score
                )

    tracker = GroundedSam2Tracker(device="cpu")
    monkeypatch.setattr(tracker, "_load_sam2_video", lambda: (_FakeVideoModel(), _FakeVideoProc()))
    scores = tracker._propagate_scores_video(seeds, rgb_pils, fg_alphas, w, h)
    assert scores is not None
    # Conditioned at frame 2, propagated forward to 3,4 and backward to 1,0.
    assert (2, None) in visited_calls
    assert (3, False) in visited_calls
    assert (1, True) in visited_calls
    assert (0, True) in visited_calls
    for t in (0, 1, 2, 3):
        assert int((scores[t][0] > 0.0).sum()) == 20 * 30
    # Frame 4 gated out by object_score_logits < -2.0.
    assert int((scores[4][0] > 0.0).sum()) == 0

    # Graceful fallback to framewise propagation when video model is unavailable.
    fallback_called = False

    def fake_framewise(*_a: Any, **_k: Any) -> list[list[np.ndarray]]:
        nonlocal fallback_called
        fallback_called = True
        return [[_rect_score(h, w, 10, 30, 15, 45, 0.9)] for _ in range(n_frames)]

    monkeypatch.setattr(tracker, "_load_sam2_video", lambda: None)
    monkeypatch.setattr(tracker, "_propagate_scores_framewise", fake_framewise)
    _, masks = tracker._propagate_masks(seeds, rgb_pils, fg_alphas, w, h)
    assert fallback_called
    assert len(masks) == n_frames
    assert int(masks[0][0].sum()) == 20 * 30


def test_narrow_occluding_strip_does_not_trigger_false_split_and_transient_glitch_does_not_poison(
    tmp_path: Path,
) -> None:
    """A 2-px occluding strip must not trigger a split, and a transient 2-CC glitch must not hide a later real split."""
    h, w = 80, 120
    # 1. Sustained 2-px narrow occluding strip across a 60x40 rectangle -> NOT a split.
    strip_masks = []
    for t in range(5):
        m = np.zeros((h, w), dtype=bool)
        m[20:60, 30:90] = True
        if t >= 1:
            m[20:60, 59:61] = False  # 2-px narrow vertical occluder strip
        strip_masks.append(m)
    assert detect_topological_split_for_instance(strip_masks, list(range(5))) is None

    # 2. Sequence 1 -> 2 (transient 1-frame) -> 1 -> 2 (sustained) -> 2 (sustained) in Alpha tracker.
    frames = []
    for t in range(5):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        if t in (0, 2):
            rgba[25:55, 45:75] = (200, 70, 70, 255)
        else:
            rgba[25:55, 22:42] = (200, 70, 70, 255)
            rgba[25:55, 78:98] = (200, 70, 70, 255)
        frames.append(rgba)
    case = _make_case(tmp_path / "late_split", frames, case_id="late_split")
    alpha_bundle = AlphaConnectedComponentTracker(crop_out_dir=tmp_path / "late_crops").track(case)
    assert alpha_bundle.detected_split_frame == 3
    assert alpha_bundle.provenance_by_instance == {"entity_0": InstanceProvenance.SEEDED}


def test_last_frame_single_flash_rejected_into_unconfirmed_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 1-frame last-frame residual flash must stay unconfirmed and never become an entity."""
    h, w = 80, 120
    frames = []
    cup_scores = []
    for t in range(6):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[15:55, 15:55] = (230, 130, 40, 255)
        if t == 5:
            rgba[55:71, 80:96] = (240, 160, 50, 255)  # 1-frame last-frame flash (256 px)
        frames.append(rgba)
        cup_scores.append([_rect_score(h, w, 15, 55, 15, 55, 0.92)])

    fg_alphas = [f[..., 3] >= 100 for f in frames]
    tracked = [[_rect_mask(h, w, 15, 55, 15, 55)] for _ in range(6)]
    confirmed, provs, unconfirmed = admit_residual_candidates(
        fg_alphas, tracked, existing_instance_ids=["entity_0"]
    )
    assert confirmed == []
    assert provs == []
    assert len(unconfirmed) == 1
    assert unconfirmed[0].confirmed is False
    assert unconfirmed[0].reason == "single_frame_unconfirmed"
    assert unconfirmed[0].visible_frame_count == 1
    assert unconfirmed[0].first_frame == 5
    assert unconfirmed[0].last_frame == 5

    case = _make_case(tmp_path, frames, case_id="0029_last_frame_flash")
    tracker = GroundedSam2Tracker(device="cpu")
    seeds = [
        {
            "label": "orange cup",
            "sampled_pos": 0,
            "box_px": (15.0, 15.0, 55.0, 55.0),
            "confidence": 0.9,
        }
    ]
    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", lambda *_a, **_k: cup_scores)

    bundle = tracker.track(case)
    assert bundle.instance_ids == ["entity_0"]
    assert bundle.provenance_by_instance == {"entity_0": InstanceProvenance.SEEDED}
    assert len(bundle.unconfirmed_candidates) == 1
    assert bundle.unconfirmed_candidates[0].confirmed is False
    assert bundle.unconfirmed_candidates[0].reason == "single_frame_unconfirmed"


def test_co_moving_border_sliver_rejected_including_trailing_edge_lag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thin co-moving slivers glued to a parent edge (leading or trailing lag) stay unconfirmed."""
    h, w = 100, 160
    frames = []
    parent_scores = []
    for t in range(5):
        shift = 6 * t
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        # Moving peeler/toy parent (50x50 = 2500 px).
        rgba[20:70, 24 + shift : 74 + shift] = (180, 180, 190, 255)
        # Leading-edge glued sliver (40x4 = 160 px, 6.4% of parent area, contact ~0.476 >= 0.45).
        rgba[25:65, 74 + shift : 78 + shift] = (180, 180, 190, 255)
        # Trailing-edge SAM2 lag sliver on t>=1 (overlaps previous frame's parent mask).
        if t >= 1:
            rgba[25:65, 20 + shift : 24 + shift] = (180, 180, 190, 255)
        frames.append(rgba)
        parent_scores.append([_rect_score(h, w, 20, 70, 24 + shift, 74 + shift, 0.92)])

    case = _make_case(tmp_path, frames, case_id="0010_peeler_sliver")
    tracker = GroundedSam2Tracker(device="cpu")
    seeds = [
        {
            "label": "peeler",
            "sampled_pos": 0,
            "box_px": (24.0, 20.0, 74.0, 70.0),
            "confidence": 0.9,
        }
    ]
    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", lambda *_a, **_k: parent_scores)

    bundle = tracker.track(case)
    assert bundle.instance_ids == ["entity_0"]
    assert bundle.provenance_by_instance == {"entity_0": InstanceProvenance.SEEDED}
    assert len(bundle.unconfirmed_candidates) == 2
    for cand in bundle.unconfirmed_candidates:
        assert cand.confirmed is False
        assert cand.reason == "co_moving_border_sliver"
        assert cand.boundary_contact_ratio >= 0.45
        assert cand.parent_entity_id == "entity_0"


def test_small_revealed_object_from_under_moved_occluder_admitted_as_revealed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tiny revealed object (49 px < min_area_px=120) uncovered by a lifted cup is confirmed as REVEALED."""
    h, w = 120, 160
    frames = []
    raw_scores = []
    for t in range(6):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        # White cup covers [45:95, 20:60] (2000 px) on frames 0..2, lifts to [5:55, 20:60] on 3..5.
        cup_y0, cup_y1 = (45, 95) if t < 3 else (5, 55)
        rgba[cup_y0:cup_y1, 20:60] = (235, 235, 235, 255)
        # Stationary second cup [45:95, 100:140] (2000 px) makes total fg ~4049 px.
        rgba[45:95, 100:140] = (230, 120, 30, 255)
        # Tiny green ball (7x7 = 49 px < 120 px and < 1.5% of 4049 px) revealed on frames 3..5.
        if t >= 3:
            rgba[72:79, 36:43] = (40, 200, 70, 255)
        frames.append(rgba)
        raw_scores.append(
            [
                _rect_score(h, w, cup_y0, cup_y1, 20, 60, 0.92),
                _rect_score(h, w, 45, 95, 100, 140, 0.90),
            ]
        )

    case = _make_case(tmp_path, frames, case_id="0029_revealed_green_ball")
    tracker = GroundedSam2Tracker(device="cpu")
    seeds = [
        {
            "label": "white cup",
            "sampled_pos": 0,
            "box_px": (20.0, 45.0, 60.0, 95.0),
            "confidence": 0.9,
        },
        {
            "label": "orange cup",
            "sampled_pos": 0,
            "box_px": (100.0, 45.0, 140.0, 95.0),
            "confidence": 0.9,
        },
    ]
    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", lambda *_a, **_k: raw_scores)

    bundle = tracker.track(case)
    assert bundle.instance_ids == ["entity_0", "entity_1", "entity_2"]
    assert bundle.provenance_by_instance == {
        "entity_0": InstanceProvenance.SEEDED,
        "entity_1": InstanceProvenance.SEEDED,
        "entity_2": InstanceProvenance.REVEALED,
    }
    assert bundle.first_visible_frame_by_instance["entity_2"] == 3
    assert bundle.visibility_by_instance["entity_2"] == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    assert bundle.unconfirmed_candidates == []


def test_deduplicate_preserves_distinct_touching_objects_but_merges_ghost_cups() -> None:
    """Distinct specific labels with low box IoU resist containment merging, while ghost cups still merge."""
    h, w = 90, 110
    # Large outer mask (60x60 = 3600 px) and smaller enclosed/touching mask (30x34 = 1020 px)
    # with 900 px overlap -> containment = 0.882 >= 0.80, IoU = 0.242 < 0.65.
    large_score = _rect_score(h, w, 10, 70, 10, 70, 0.92)
    small_score = _rect_score(h, w, 25, 55, 40, 74, 0.88)
    iou, cont = raw_prob_iou(large_score, small_score)
    assert cont >= 0.85
    assert iou == pytest.approx(900 / 3720, abs=1e-3)
    raw_scores = [[large_score, small_score] for _ in range(4)]

    # 1. 0023 gripper + card deck: distinct specific labels and low box IoU (0.1875 < 0.35) -> keep 2.
    gripper_deck_seeds = [
        {
            "label": "gripper",
            "sampled_pos": 0,
            "box_px": (10.0, 10.0, 90.0, 70.0),
            "confidence": 0.9,
        },
        {
            "label": "card deck",
            "sampled_pos": 0,
            "box_px": (35.0, 25.0, 65.0, 55.0),
            "confidence": 0.85,
        },
    ]
    kept_gd, _ = deduplicate_ghost_tracks(gripper_deck_seeds, raw_scores)
    assert [s["label"] for s in kept_gd] == ["gripper", "card deck"]

    # 2. 0014 green stick + green wire ball: distinct specific labels and low box IoU -> keep 2.
    stick_ball_seeds = [
        {
            "label": "green stick",
            "sampled_pos": 0,
            "box_px": (10.0, 15.0, 60.0, 45.0),
            "confidence": 0.9,
        },
        {
            "label": "green wire ball",
            "sampled_pos": 0,
            "box_px": (55.0, 25.0, 85.0, 55.0),
            "confidence": 0.85,
        },
    ]
    kept_sb, _ = deduplicate_ghost_tracks(stick_ball_seeds, raw_scores)
    assert [s["label"] for s in kept_sb] == ["green stick", "green wire ball"]

    # 3. Same label ghost duplicate cup -> still merges via containment >= 0.80.
    same_label_ghost = [
        {
            "label": "white cup",
            "sampled_pos": 0,
            "box_px": (10.0, 10.0, 90.0, 70.0),
            "confidence": 0.9,
        },
        {
            "label": "white cup",
            "sampled_pos": 0,
            "box_px": (35.0, 25.0, 65.0, 55.0),
            "confidence": 0.6,
        },
    ]
    kept_same, _ = deduplicate_ghost_tracks(same_label_ghost, raw_scores)
    assert len(kept_same) == 1
    assert kept_same[0]["label"] == "white cup"

    # 4. Different specific labels with HIGH box IoU (>= 0.35) on same cup -> still merges.
    high_box_iou_ghost = [
        {
            "label": "white cup",
            "sampled_pos": 0,
            "box_px": (10.0, 10.0, 70.0, 70.0),
            "confidence": 0.9,
        },
        {
            "label": "plastic cup",
            "sampled_pos": 0,
            "box_px": (14.0, 14.0, 68.0, 68.0),
            "confidence": 0.7,
        },
    ]
    kept_high_iou, _ = deduplicate_ghost_tracks(high_box_iou_ghost, raw_scores)
    assert len(kept_high_iou) == 1
    assert kept_high_iou[0]["label"] == "white cup"

    # 5. Distinct specific labels + low box IoU that truly collapse to the same mask (IoU >= 0.65) -> merges.
    collapsed_scores = [[large_score, _rect_score(h, w, 12, 68, 12, 68, 0.88)] for _ in range(4)]
    kept_collapsed, _ = deduplicate_ghost_tracks(stick_ball_seeds, collapsed_scores)
    assert len(kept_collapsed) == 1


def test_slowly_moving_occluder_admits_stationary_narrow_revealed_object() -> None:
    """A stationary newly uncovered object next to a slowly moving occluder (2 px/frame) is REVEALED."""
    h, w = 100, 140
    fg_alphas: list[np.ndarray] = []
    tracked: list[list[np.ndarray]] = []
    # Stationary narrow object at [30:60, 20:24] (30x4 = 120 px) uncovered as parent moves +2 px/frame.
    for t in range(4):
        shift = 2 * t
        parent = _rect_mask(h, w, 20, 75, 20 + shift, 70 + shift)
        fg = parent.copy()
        if t >= 1:
            # Stationary revealed object touching parent's left boundary at t=1 (contact >= 0.45).
            fg[30:60, 20:24] = True
            parent[30:60, 20:24] = False
        fg_alphas.append(fg)
        tracked.append([parent])

    confirmed, provs, unconfirmed = admit_residual_candidates(
        fg_alphas, tracked, existing_instance_ids=["entity_0"]
    )
    assert len(confirmed) == 1
    assert provs == [InstanceProvenance.REVEALED]
    assert unconfirmed == []


def test_no_max_instances_cap_admits_all_valid_objects_ordered_by_area() -> None:
    """Default admission has no 6-entity cap and ranks large objects ahead of tiny slivers (0031)."""
    h, w = 180, 320
    fg_alphas: list[np.ndarray] = []
    tracked: list[list[np.ndarray]] = []
    for t in range(5):
        parent = _rect_mask(h, w, 20, 70, 20 + 4 * t, 70 + 4 * t)
        # Large uncaptured second cup (45x40 = 1800 px) visible across all 5 frames.
        big_cup = _rect_mask(h, w, 90, 135, 160, 200)
        # Three additional persistent objects so total exceeds legacy cap=3.
        obj_a = _rect_mask(h, w, 20, 55, 220, 255)
        obj_b = _rect_mask(h, w, 120, 155, 240, 275)
        obj_c = _rect_mask(h, w, 120, 150, 40, 70)
        fg = parent | big_cup | obj_a | obj_b | obj_c
        fg_alphas.append(fg)
        tracked.append([parent])

    confirmed, _, unconfirmed = admit_residual_candidates(
        fg_alphas, tracked, existing_instance_ids=["entity_0"]
    )
    assert len(confirmed) == 4
    assert unconfirmed == []
    # Largest persistent object (big_cup, 1800 px) is ranked first.
    first_area = int(confirmed[0][0].sum())
    assert first_area == 45 * 40


def test_residual_linking_rejects_cross_screen_teleport_speckles() -> None:
    """Distant unrelated speckles on different frames must not chain into a persistent track (0029)."""
    h, w = 360, 640
    fg_alphas: list[np.ndarray] = []
    tracked: list[list[np.ndarray]] = []
    parent = _rect_mask(h, w, 120, 220, 260, 360)
    for t in range(4):
        fg = parent.copy()
        if t == 0:
            fg[30:54, 40:64] = True  # top-left speckle (24x24 = 576 px)
        elif t == 1:
            fg[280:304, 540:564] = True  # bottom-right speckle >500 px away
        fg_alphas.append(fg)
        tracked.append([parent])

    confirmed, _, unconfirmed = admit_residual_candidates(
        fg_alphas, tracked, existing_instance_ids=["entity_0"]
    )
    assert confirmed == []
    assert len(unconfirmed) == 2
    assert all(cand.reason == "single_frame_unconfirmed" for cand in unconfirmed)


def test_occlusion_cut_bridge_and_overlapping_sibling_suppress_false_splits() -> None:
    """Visual occlusion by another entity (0010) or sibling overlap (0023) must not spawn splits."""
    h, w = 120, 180
    # Case 1: Peeler bar (entity_0) visually bisected by pear (entity_1) covering the gap.
    occ_masks: list[list[np.ndarray]] = []
    for t in range(4):
        pear = _rect_mask(h, w, 35, 85, 70, 110)
        peeler = _rect_mask(h, w, 50, 70, 20, 160)
        if t >= 1:
            peeler = peeler & ~pear  # cleanly bisected by pear across 40 px gap
        occ_masks.append([peeler, pear])
    out_ids, _, _, split_parent, split_frame = detect_topological_splits(
        ["entity_0", "entity_1"],
        {"entity_0": "orange peeler", "entity_1": "green pear"},
        occ_masks,
        list(range(4)),
    )
    assert out_ids == ["entity_0", "entity_1"]
    assert split_parent == {}
    assert split_frame is None

    # Case 2: Card stack (entity_0) splits a second component directly overlapping tracked card (entity_1).
    dup_masks: list[list[np.ndarray]] = []
    for t in range(4):
        stack = _rect_mask(h, w, 40, 80, 20, 70)
        card = _rect_mask(h, w, 42, 78, 105, 150)
        if t >= 1:
            stack = stack | _rect_mask(h, w, 44, 76, 108, 148)
        dup_masks.append([stack, card])
    out_ids_2, _, _, split_parent_2, split_frame_2 = detect_topological_splits(
        ["entity_0", "entity_1"],
        {"entity_0": "card stack", "entity_1": "single gold card"},
        dup_masks,
        list(range(4)),
    )
    assert out_ids_2 == ["entity_0", "entity_1"]
    assert split_parent_2 == {}
    assert split_frame_2 is None


def test_som_adjudication_records_attached_part_and_rejects_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SoM adjudication maps hinged lids to ATTACHED_PART and drops noise candidates (0019)."""
    from real2sim_layered.schemas import TrackRelationKind, VlmConfig

    h, w = 120, 160
    frames = []
    bag_scores = []
    for _ in range(4):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[60:105, 30:130] = (40, 80, 170, 255)  # entity_0 wipes bag
        rgba[30:55, 55:105] = (230, 230, 235, 255)  # C0 flip-top lid (1250 px)
        rgba[10:28, 12:30] = (90, 90, 90, 255)  # C1 background corner noise (324 px)
        frames.append(rgba)
        bag_scores.append([_rect_score(h, w, 60, 105, 30, 130, 0.92)])

    case = _make_case(tmp_path, frames, case_id="0019_som_part")
    tracker = GroundedSam2Tracker(
        device="cpu",
        vlm_config=VlmConfig(base_url="http://127.0.0.1:9/v1", model="mock-vlm"),
    )
    seeds = [
        {
            "label": "wipes package",
            "sampled_pos": 0,
            "box_px": (30.0, 60.0, 130.0, 105.0),
            "confidence": 0.9,
        }
    ]
    monkeypatch.setattr(tracker, "_discover_objects_vlm", lambda *_a, **_k: list(seeds))
    monkeypatch.setattr(tracker, "_refine_seeds", lambda s, *_a, **_k: s)
    monkeypatch.setattr(tracker, "_propagate_scores_video", lambda *_a, **_k: bag_scores)
    monkeypatch.setattr(
        tracker,
        "_adjudicate_candidates_som",
        lambda *_a, **_k: {
            "C0": {
                "candidate_id": "C0",
                "verdict": "attached_part",
                "label": "plastic flip lid",
                "parent_entity_id": "entity_0",
                "link_kind": "revolute_joint",
            },
            "C1": {
                "candidate_id": "C1",
                "verdict": "noise",
                "label": "shadow",
                "parent_entity_id": None,
                "link_kind": None,
            },
        },
    )

    bundle = tracker.track(case)
    assert bundle.instance_ids == ["entity_0", "entity_1"]
    assert bundle.labels_by_instance["entity_1"] == "plastic flip lid"
    rel = bundle.relations_by_instance["entity_1"]
    assert rel.relation_kind == TrackRelationKind.ATTACHED_PART
    assert rel.parent_entity_id == "entity_0"
    assert rel.link_kind == "revolute_joint"
    assert any(
        c.reason == "som_rejected_noise" and not c.confirmed for c in bundle.unconfirmed_candidates
    )
