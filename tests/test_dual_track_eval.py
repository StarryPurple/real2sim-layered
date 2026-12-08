"""Unit tests for leak-free dual-track evaluation, lineage penalties, and report formatting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from real2sim_layered.eval import (
    DualTrackRunMeta,
    assemble_dual_track_report,
    compute_lineage_missing_child_penalty,
    compute_prefix_cutoff,
    evaluate_prefix_tail_forecast,
    format_dual_track_markdown,
    run_leak_free_prefix_check,
)
from real2sim_layered.schemas import (
    ActivationMode,
    MvoikCase,
    PerturbationMetrics,
    PhysicalRegime,
    PhysicsDiagnostics,
)


def _make_rgba_frame(
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    rgb: tuple[float, float, float] = (0.7, 0.3, 0.2),
) -> np.ndarray:
    """Create a synthetic (32, 32, 4) float32 RGBA frame with one foreground rectangle."""
    frame = np.zeros((32, 32, 4), dtype=np.float32)
    frame[y0:y1, x0:x1, :3] = rgb
    frame[y0:y1, x0:x1, 3] = 1.0
    return frame


def _make_case(case_id: str, regime: PhysicalRegime, num_frames: int = 20) -> MvoikCase:
    """Create a minimal synthetic MvoikCase metadata instance."""
    root = Path(f"/tmp/{case_id}")
    return MvoikCase(
        case_id=case_id,
        regime=regime,
        input_dir=root / "input",
        eval_gt_dir=root / "gt",
        input_frames=[root / "input" / f"{i:04d}.png" for i in range(num_frames)],
        eval_views={"eval_0": [root / "gt" / f"{i:04d}.png" for i in range(num_frames)]},
        num_frames=num_frames,
        width=32,
        height=32,
    )


def test_compute_prefix_cutoff_bounds_and_validation() -> None:
    assert compute_prefix_cutoff(10, 0.8) == 8
    assert compute_prefix_cutoff(50, 0.8) == 40
    assert compute_prefix_cutoff(2, 0.8) == 1
    assert compute_prefix_cutoff(10, 0.05) == 1
    assert compute_prefix_cutoff(10, 0.99) == 9

    with pytest.raises(ValueError, match="num_frames"):
        compute_prefix_cutoff(1, 0.8)
    with pytest.raises(ValueError, match="prefix_ratio"):
        compute_prefix_cutoff(10, 0.0)
    with pytest.raises(ValueError, match="prefix_ratio"):
        compute_prefix_cutoff(10, 1.0)


def test_missing_split_child_strictly_penalizes_tail_score() -> None:
    tail_frame = _make_rgba_frame(8, 24, 8, 24, rgb=(0.2, 0.7, 0.3))
    views = {"eval_0": [tail_frame, tail_frame], "eval_1": [tail_frame, tail_frame]}
    expected = ["melon_left", "melon_right"]

    full = evaluate_prefix_tail_forecast(
        views,
        views,
        total_frames=10,
        prefix_ratio=0.8,
        expected_child_ids=expected,
        predicted_child_ids=["melon_left", "melon_right"],
    )
    missing_one = evaluate_prefix_tail_forecast(
        views,
        views,
        total_frames=10,
        prefix_ratio=0.8,
        expected_child_ids=expected,
        predicted_child_ids=["melon_left"],
    )
    duplicate_spoof = evaluate_prefix_tail_forecast(
        views,
        views,
        total_frames=10,
        prefix_ratio=0.8,
        expected_child_ids=expected,
        predicted_child_ids=["melon_left", "melon_left"],
    )
    missing_all = evaluate_prefix_tail_forecast(
        views,
        views,
        total_frames=10,
        prefix_ratio=0.8,
        expected_child_ids=expected,
        predicted_child_ids=[],
    )

    assert full.cutoff_frame == 8
    assert full.tail_frames_scored == 2
    assert full.expected_child_count == 2
    assert full.matched_child_count == 2
    assert full.missing_child_penalty == 0.0
    assert full.penalized_tail_score == pytest.approx(full.tail_mean_iou)

    assert missing_one.matched_child_count == 1
    assert missing_one.missing_child_penalty == pytest.approx(0.25)
    assert missing_one.missing_child_penalty > full.missing_child_penalty
    assert missing_one.penalized_tail_score < full.penalized_tail_score
    assert missing_one.penalized_tail_score == pytest.approx(full.tail_mean_iou - 0.25)

    assert duplicate_spoof.matched_child_count == 1
    assert duplicate_spoof.missing_child_penalty == pytest.approx(0.25)

    assert missing_all.matched_child_count == 0
    assert missing_all.missing_child_penalty == pytest.approx(0.50)
    assert missing_all.penalized_tail_score == pytest.approx(max(0.0, full.tail_mean_iou - 0.50))

    with pytest.raises(ValueError, match="expected_ids"):
        compute_lineage_missing_child_penalty([], ["a"])
    with pytest.raises(ValueError, match="penalty_per_missing"):
        compute_lineage_missing_child_penalty(["a"], ["a"], penalty_per_missing=-0.1)
    with pytest.raises(ValueError, match="exceeds held-out tail length"):
        evaluate_prefix_tail_forecast(
            {"eval_0": [tail_frame, tail_frame, tail_frame]},
            {"eval_0": [tail_frame, tail_frame, tail_frame]},
            total_frames=10,
            prefix_ratio=0.8,
            expected_child_ids=["a"],
            predicted_child_ids=["a"],
        )
    with pytest.raises(ValueError, match="synchronized"):
        evaluate_prefix_tail_forecast(
            {"eval_0": [tail_frame], "eval_1": [tail_frame, tail_frame]},
            {"eval_0": [tail_frame], "eval_1": [tail_frame, tail_frame]},
            total_frames=10,
            prefix_ratio=0.8,
            expected_child_ids=["a"],
            predicted_child_ids=["a"],
        )


def test_leak_free_prefix_check_tail_corruption_and_deletion_invariance() -> None:
    full_frames: list[Any] = [
        _make_rgba_frame(4 + idx, 14 + idx, 6, 16, rgb=(0.1 * idx, 0.5, 0.8)) for idx in range(10)
    ]
    snapshot_bytes = [frame.tobytes() for frame in full_frames]
    cutoff = compute_prefix_cutoff(len(full_frames), prefix_ratio=0.8)
    assert cutoff == 8

    def clean_prefix_forecaster(prefix_frames: list[Any]) -> dict[str, Any]:
        assert len(prefix_frames) == cutoff
        last_two_mean = (prefix_frames[-1] + prefix_frames[-2]) * np.float32(0.5)
        tail_pred = [last_two_mean.copy(), (last_two_mean * np.float32(0.9)).astype(np.float32)]
        return {
            "cutoff": len(prefix_frames),
            "tail_rgba": tail_pred,
            "checksum": float(np.sum(last_two_mean, dtype=np.float64)),
        }

    is_identical, artifact_from_full = run_leak_free_prefix_check(
        clean_prefix_forecaster,
        full_frames,
        prefix_ratio=0.8,
    )
    assert is_identical is True
    # Original full_frames must be restored byte-for-byte after the check.
    assert [frame.tobytes() for frame in full_frames] == snapshot_bytes

    # Deleting the tail 20% frames altogether must yield bit-identical forecast output.
    deleted_tail_prefix = [frame.copy() for frame in full_frames[:cutoff]]
    artifact_from_deleted = clean_prefix_forecaster(deleted_tail_prefix)
    assert artifact_from_full["cutoff"] == artifact_from_deleted["cutoff"]
    assert artifact_from_full["checksum"] == artifact_from_deleted["checksum"]
    for left, right in zip(
        artifact_from_full["tail_rgba"], artifact_from_deleted["tail_rgba"], strict=True
    ):
        assert left.tobytes() == right.tobytes()

    # Counter-example: a leaky forecaster reading full_frames[-1] must be caught.
    def leaky_forecaster(prefix_frames: list[Any]) -> np.ndarray:
        return (prefix_frames[-1] + full_frames[-1]).astype(np.float32)

    leaky_ok, _ = run_leak_free_prefix_check(
        leaky_forecaster,
        full_frames,
        prefix_ratio=0.8,
    )
    assert leaky_ok is False
    assert [frame.tobytes() for frame in full_frames] == snapshot_bytes


def test_dual_track_report_assembly_and_markdown_across_regimes() -> None:
    gt_frame = _make_rgba_frame(6, 26, 6, 26, rgb=(0.8, 0.2, 0.2))
    pred_good = _make_rgba_frame(6, 26, 6, 26, rgb=(0.78, 0.22, 0.2))
    pred_shifted = _make_rgba_frame(10, 28, 10, 28, rgb=(0.7, 0.3, 0.2))

    rigid_case = _make_case("0004_brick_fall_1", PhysicalRegime.RIGID, num_frames=10)
    rigid_forecast = evaluate_prefix_tail_forecast(
        {"eval_0": [pred_good, pred_good]},
        {"eval_0": [gt_frame, gt_frame]},
        total_frames=10,
        expected_child_ids=["brick"],
        predicted_child_ids=["brick"],
    )
    rigid_report = assemble_dual_track_report(
        rigid_case,
        method_tag="factorized",
        committed_modes={"brick": ActivationMode.L3_AUTONOMOUS},
        recon_pred_by_view={"eval_0": [pred_good, pred_good]},
        recon_gt_by_view={"eval_0": [gt_frame, gt_frame]},
        physics=PhysicsDiagnostics(
            backend_id="mujoco",
            num_steps=100,
            stable=True,
            scale_normalized_max_pen=0.012,
            handover_max_vel_jump_mps=0.15,
            perturbation=PerturbationMetrics(
                eligible_bodies=1,
                survived_bodies=1,
                survival_rate=1.0,
            ),
        ),
        prefix_forecast=rigid_forecast,
        meta=DualTrackRunMeta(wall_time_s=3.45, reasoner_tokens_used=512),
    )

    split_case = _make_case("0021_melon_cut_1", PhysicalRegime.TOPOLOGICAL_SPLIT, num_frames=10)
    split_forecast = evaluate_prefix_tail_forecast(
        {"eval_0": [pred_shifted, pred_shifted]},
        {"eval_0": [gt_frame, gt_frame]},
        total_frames=10,
        expected_child_ids=["melon_a", "melon_b"],
        predicted_child_ids=["melon_a"],
    )
    split_report = assemble_dual_track_report(
        split_case,
        method_tag="factorized",
        committed_modes={
            "knife": ActivationMode.L1_DRIVEN,
            "melon_a": ActivationMode.L3_AUTONOMOUS,
        },
        recon_pred_by_view={"eval_0": [pred_shifted, pred_shifted]},
        recon_gt_by_view={"eval_0": [gt_frame, gt_frame]},
        physics=PhysicsDiagnostics(
            backend_id="mujoco",
            num_steps=100,
            stable=True,
            warning_flags={"BADQACC": 1},
            scale_normalized_max_pen=0.045,
            handover_max_vel_jump_mps=0.62,
            perturbation=PerturbationMetrics(
                eligible_bodies=1,
                survived_bodies=1,
                survival_rate=1.0,
                warning_count=1,
            ),
        ),
        prefix_forecast=split_forecast,
        meta=DualTrackRunMeta(wall_time_s=5.10, reasoner_tokens_used=640),
    )

    deform_case = _make_case("0013_sponge_press_1", PhysicalRegime.DEFORMABLE, num_frames=10)
    deform_forecast = evaluate_prefix_tail_forecast(
        {"eval_0": [pred_shifted, pred_shifted]},
        {"eval_0": [gt_frame, gt_frame]},
        total_frames=10,
        expected_child_ids=["sponge"],
        predicted_child_ids=["sponge"],
    )
    deform_report = assemble_dual_track_report(
        deform_case,
        method_tag="factorized",
        committed_modes={"sponge": ActivationMode.L3_AUTONOMOUS},
        recon_pred_by_view={"eval_0": [pred_shifted, pred_shifted]},
        recon_gt_by_view={"eval_0": [gt_frame, gt_frame]},
        physics=PhysicsDiagnostics(
            backend_id="mujoco",
            num_steps=120,
            stable=True,
            scale_normalized_max_pen=0.031,
            handover_max_vel_jump_mps=0.08,
            cavity_conflict_detected=True,
            perturbation=PerturbationMetrics(
                eligible_bodies=1,
                survived_bodies=0,
                survival_rate=0.0,
                failed_bodies=["sponge"],
            ),
        ),
        prefix_forecast=deform_forecast,
        meta=DualTrackRunMeta(wall_time_s=7.25, reasoner_tokens_used=700),
    )

    ood_case = _make_case("0042_water_pour_1", PhysicalRegime.MULTIPHYSICS_OOD, num_frames=10)
    ood_report = assemble_dual_track_report(
        ood_case,
        method_tag="factorized",
        committed_modes={"water": ActivationMode.L0_OOD},
        recon_pred_by_view=None,
        recon_gt_by_view={"eval_0": [gt_frame, gt_frame]},
        physics=PhysicsDiagnostics(
            backend_id="mujoco",
            num_steps=1,
            stable=True,
            perturbation=PerturbationMetrics(abstained_count=1),
        ),
        prefix_forecast=None,
        meta=DualTrackRunMeta(wall_time_s=0.40, reasoner_tokens_used=280),
    )

    assert rigid_report.recon_mean_iou == pytest.approx(1.0)
    assert rigid_report.wall_time_s == pytest.approx(3.45)
    assert rigid_report.reasoner_tokens_used == 512
    assert split_report.prefix_forecast is not None
    assert split_report.prefix_forecast.missing_child_penalty == pytest.approx(0.25)
    assert deform_report.physics is not None
    assert deform_report.physics.cavity_conflict_detected is True
    assert ood_report.recon_mean_iou == 0.0
    assert ood_report.prefix_forecast is None

    table = format_dual_track_markdown([rigid_report, split_report, deform_report, ood_report])
    lines = table.splitlines()
    assert len(lines) == 6  # header + separator + 4 report rows

    # Confirm escaped pipes in max\|\|dv\|\| keep Markdown table column count consistent.
    def _unescaped_pipe_count(line: str) -> int:
        return line.replace(r"\|", "").count("|")

    expected_pipes = _unescaped_pipe_count(lines[0])
    assert all(_unescaped_pipe_count(line) == expected_pipes for line in lines)

    assert "0004_brick_fall_1" in table
    assert "0021_melon_cut_1" in table
    assert "0013_sponge_press_1" in table
    assert "0042_water_pour_1" in table
    assert "L3_AUTONOMOUS" in table
    assert "L1_DRIVEN" in table
    assert "L0_OOD" in table
    assert "cavity_conflict" in table
    assert "abstain=1 (L0_OOD)" in table
    assert "warn=2" in table
    assert "0.25" in table
