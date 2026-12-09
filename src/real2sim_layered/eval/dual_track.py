"""Leak-free dual-track evaluation: 100% reconstruction + 80% prefix forecasting."""

from __future__ import annotations

import copy
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from real2sim_layered.eval.metrics import evaluate_multiview_rgba
from real2sim_layered.schemas import (
    ActivationMode,
    DualTrackReport,
    Geometry3DMetrics,
    MvoikCase,
    PhysicsDiagnostics,
    PrefixForecastMetrics,
)

_ABSTENTION_MODES = frozenset(
    {
        ActivationMode.L0_OOD,
        ActivationMode.L0_LOW_GAIN,
        ActivationMode.L0_INFEASIBLE,
    }
)


class _CorruptedTailSentinel:
    """Unique sentinel injected into tail slots during leak-free prefix checks."""


@dataclass(frozen=True)
class DualTrackRunMeta:
    """Execution cost and backend metadata attached to a dual-track evaluation report."""

    backend_id: str = "unspecified"
    wall_time_s: float = 0.0
    reasoner_tokens_used: int = 0
    refinement_rounds: int = 0
    plugin_shift_warnings: tuple[str, ...] = ()
    eval_camera_mode: str = "fixed_heuristic"
    eval_frame0_align_iou: float | None = None
    eval_dynamic_iou: float | None = None
    geometry_3d: Geometry3DMetrics | None = None


def compute_prefix_cutoff(num_frames: int, prefix_ratio: float = 0.8) -> int:
    """Return deterministic prefix cutoff index in [1, num_frames - 1]."""
    if num_frames < 2:
        raise ValueError(f"num_frames must be >= 2 for prefix/tail split, got {num_frames}")
    if not (0.0 < prefix_ratio < 1.0):
        raise ValueError(f"prefix_ratio must be strictly inside (0, 1), got {prefix_ratio}")
    return max(1, min(num_frames - 1, int(num_frames * prefix_ratio)))


def compute_lineage_missing_child_penalty(
    expected_ids: list[str],
    predicted_ids: list[str],
    *,
    penalty_per_missing: float = 0.25,
) -> tuple[int, float]:
    """Match predicted lineage IDs against fixed expected IDs and penalize missing children."""
    if not expected_ids:
        raise ValueError("expected_ids must contain at least one lineage identifier.")
    if penalty_per_missing < 0.0:
        raise ValueError(f"penalty_per_missing must be >= 0.0, got {penalty_per_missing}")

    expected_set = set(expected_ids)
    predicted_set = set(predicted_ids)
    matched_count = len(expected_set & predicted_set)
    missing_count = len(expected_set) - matched_count
    missing_penalty = float(missing_count) * penalty_per_missing
    return matched_count, missing_penalty


def evaluate_prefix_tail_forecast(
    pred_tail_by_view: dict[str, list[np.ndarray]],
    gt_tail_by_view: dict[str, list[np.ndarray]],
    *,
    total_frames: int,
    prefix_ratio: float = 0.8,
    expected_child_ids: list[str],
    predicted_child_ids: list[str],
    penalty_per_missing: float = 0.25,
) -> PrefixForecastMetrics:
    """Evaluate synchronized held-out tail views [cutoff, T) with missing-child penalty."""
    cutoff = compute_prefix_cutoff(total_frames, prefix_ratio=prefix_ratio)
    expected_tail_len = total_frames - cutoff
    visual = evaluate_multiview_rgba(pred_tail_by_view, gt_tail_by_view)

    view_lengths = {view.num_frames for view in visual.per_view}
    if len(view_lengths) != 1:
        raise ValueError(
            f"Held-out tail views must be synchronized with equal lengths, got {sorted(view_lengths)}"
        )
    tail_frames_scored = next(iter(view_lengths))
    if tail_frames_scored > expected_tail_len:
        raise ValueError(
            f"Tail frame count ({tail_frames_scored}) exceeds held-out tail length "
            f"({expected_tail_len}) for total_frames={total_frames}, cutoff={cutoff}."
        )

    matched_count, missing_penalty = (0, 0.0)
    if expected_child_ids:
        matched_count, missing_penalty = compute_lineage_missing_child_penalty(
            expected_child_ids,
            predicted_child_ids,
            penalty_per_missing=penalty_per_missing,
        )
    expected_count = len(set(expected_child_ids))
    penalized_tail_score = max(0.0, visual.mean_silhouette_iou - missing_penalty)

    return PrefixForecastMetrics(
        prefix_ratio=prefix_ratio,
        cutoff_frame=cutoff,
        tail_frames_scored=tail_frames_scored,
        tail_mean_iou=visual.mean_silhouette_iou,
        tail_masked_psnr_db=visual.mean_masked_psnr_db,
        tail_patch_cosine_sim=visual.mean_patch_cosine_sim,
        expected_child_count=expected_count,
        matched_child_count=matched_count,
        missing_child_penalty=missing_penalty,
        penalized_tail_score=penalized_tail_score,
    )


def _clone_frame(frame: Any) -> Any:
    """Return an isolated copy of one frame item."""
    if isinstance(frame, np.ndarray):
        return frame.copy()
    if isinstance(frame, BaseModel):
        return frame.model_copy(deep=True)
    return copy.deepcopy(frame)


def _corrupt_ndarray(arr: np.ndarray) -> np.ndarray:
    """Produce a same-shape, same-dtype array guaranteed to differ at every element."""
    if np.issubdtype(arr.dtype, np.floating):
        return np.where(arr > 0.5, 0.0, 1.0).astype(arr.dtype)
    if np.issubdtype(arr.dtype, np.integer):
        return np.bitwise_xor(arr, np.ones(1, dtype=arr.dtype)).astype(arr.dtype)
    if arr.dtype == np.bool_:
        return np.logical_not(arr)
    return np.empty_like(arr)


def _corrupt_frame(frame: Any) -> Any:
    """Return a deliberately corrupted replacement for a held-out tail frame."""
    corrupted: Any
    if isinstance(frame, np.ndarray):
        corrupted = _corrupt_ndarray(frame)
    elif isinstance(frame, Path):
        corrupted = frame.with_name(f"__corrupted_tail_{frame.name}")
    elif isinstance(frame, str):
        corrupted = f"__corrupted_tail_{frame}"
    elif isinstance(frame, bool):
        corrupted = not frame
    elif isinstance(frame, int):
        corrupted = frame ^ 1
    elif isinstance(frame, float):
        corrupted = 0.0 if frame != 0.0 else 1.0
    else:
        corrupted = _CorruptedTailSentinel()
    return corrupted


def _arrays_bit_identical(left: np.ndarray, right: np.ndarray) -> bool:
    """Check exact shape, dtype, and raw byte identity between two NumPy arrays."""
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    return np.ascontiguousarray(left).tobytes() == np.ascontiguousarray(right).tobytes()


def _floats_bit_identical(left: float | np.floating[Any], right: float | np.floating[Any]) -> bool:
    """Check exact IEEE-754 double-precision bit identity."""
    return struct.pack("!d", float(left)) == struct.pack("!d", float(right))


def _artifacts_bit_identical(left: Any, right: Any) -> bool:
    """Recursively verify bit-identical equality across arrays, models, and containers."""
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray):
        equal = _arrays_bit_identical(left, right)
    elif isinstance(left, (float, np.floating)):
        equal = _floats_bit_identical(left, right)
    elif isinstance(left, BaseModel):
        equal = _artifacts_bit_identical(left.model_dump(), right.model_dump())
    elif isinstance(left, dict):
        equal = left.keys() == right.keys() and all(
            _artifacts_bit_identical(left[k], right[k]) for k in left
        )
    elif isinstance(left, (list, tuple)):
        equal = len(left) == len(right) and all(
            _artifacts_bit_identical(a, b) for a, b in zip(left, right, strict=True)
        )
    else:
        equal = bool(left == right)
    return equal


def run_leak_free_prefix_check(
    build_forecast_fn: Callable[[list[Any]], Any],
    full_frames: list[Any],
    *,
    prefix_ratio: float = 0.8,
) -> tuple[bool, Any]:
    """Verify build_forecast_fn depends only on [0, cutoff) and is invariant to tail corruption."""
    cutoff = compute_prefix_cutoff(len(full_frames), prefix_ratio=prefix_ratio)
    prefix_clean = [_clone_frame(frame) for frame in full_frames[:cutoff]]
    artifact_clean = build_forecast_fn(prefix_clean)

    saved_tail = list(full_frames[cutoff:])
    corrupted_tail = [_corrupt_frame(frame) for frame in saved_tail]
    corrupted_full = [_clone_frame(frame) for frame in full_frames[:cutoff]] + corrupted_tail

    try:
        full_frames[cutoff:] = corrupted_tail
        artifact_corrupted = build_forecast_fn(corrupted_full[:cutoff])
    finally:
        full_frames[cutoff:] = saved_tail

    return _artifacts_bit_identical(artifact_clean, artifact_corrupted), artifact_clean


def assemble_dual_track_report(
    case: MvoikCase,
    *,
    method_tag: str,
    committed_modes: dict[str, ActivationMode],
    recon_pred_by_view: dict[str, list[np.ndarray]] | None = None,
    recon_gt_by_view: dict[str, list[np.ndarray]] | None = None,
    physics: PhysicsDiagnostics | None = None,
    prefix_forecast: PrefixForecastMetrics | None = None,
    meta: DualTrackRunMeta | None = None,
) -> DualTrackReport:
    """Assemble a decoupled DualTrackReport from Track A recon/physics and Track B forecast."""
    run_meta = meta or DualTrackRunMeta()
    backend_id = physics.backend_id if physics is not None else run_meta.backend_id
    input_view_iou: float | None = None
    input_view_psnr_db: float | None = None
    input_view_ssim: float | None = None
    recon_mean_iou = 0.0
    recon_masked_psnr_db = 0.0
    recon_masked_ssim: float | None = None
    recon_patch_cosine_sim = 0.0
    has_recon = False
    if recon_pred_by_view is not None and recon_gt_by_view is not None:
        if "input" in recon_pred_by_view and "input" in recon_gt_by_view:
            in_vis = evaluate_multiview_rgba(
                {"input": recon_pred_by_view["input"]},
                {"input": recon_gt_by_view["input"]},
            )
            input_view_iou = in_vis.mean_silhouette_iou
            input_view_psnr_db = in_vis.mean_masked_psnr_db
            input_view_ssim = in_vis.mean_masked_ssim
        eval_pred = {k: v for k, v in recon_pred_by_view.items() if k != "input"}
        eval_gt = {k: v for k, v in recon_gt_by_view.items() if k != "input"}
        shared_eval = set(eval_pred) & set(eval_gt)
        if shared_eval:
            visual = evaluate_multiview_rgba(eval_pred, eval_gt)
            recon_mean_iou = visual.mean_silhouette_iou
            recon_masked_psnr_db = visual.mean_masked_psnr_db
            recon_masked_ssim = visual.mean_masked_ssim
            recon_patch_cosine_sim = visual.mean_patch_cosine_sim
            has_recon = True
        elif input_view_iou is None:
            visual = evaluate_multiview_rgba(recon_pred_by_view, recon_gt_by_view)
            recon_mean_iou = visual.mean_silhouette_iou
            recon_masked_psnr_db = visual.mean_masked_psnr_db
            recon_masked_ssim = visual.mean_masked_ssim
            recon_patch_cosine_sim = visual.mean_patch_cosine_sim
            has_recon = True

    return DualTrackReport(
        case_id=case.case_id,
        regime=case.regime,
        method_tag=method_tag,
        backend_id=backend_id,
        committed_modes=dict(committed_modes),
        recon_available=has_recon,
        eval_camera_mode=run_meta.eval_camera_mode,
        eval_frame0_align_iou=run_meta.eval_frame0_align_iou,
        eval_dynamic_iou=run_meta.eval_dynamic_iou,
        input_view_iou=input_view_iou,
        input_view_psnr_db=input_view_psnr_db,
        input_view_ssim=input_view_ssim,
        recon_mean_iou=recon_mean_iou,
        recon_masked_psnr_db=recon_masked_psnr_db,
        recon_masked_ssim=recon_masked_ssim,
        recon_patch_cosine_sim=recon_patch_cosine_sim,
        geometry_3d=run_meta.geometry_3d,
        physics=physics,
        prefix_forecast=prefix_forecast,
        refinement_rounds=run_meta.refinement_rounds,
        plugin_shift_warnings=list(run_meta.plugin_shift_warnings),
        wall_time_s=run_meta.wall_time_s,
        reasoner_tokens_used=run_meta.reasoner_tokens_used,
    )


def _format_modes(committed_modes: dict[str, ActivationMode]) -> str:
    """Format committed per-entity activation modes compactly."""
    if not committed_modes:
        return "—"
    unique_modes = sorted({mode.value for mode in committed_modes.values()})
    return f"`{','.join(unique_modes)}`"


def _format_abstentions_and_warnings(rep: DualTrackReport) -> str:
    """Summarize L0 abstentions, solver warnings, cavity conflicts, and instability flags."""
    tags: list[str] = []
    abstain_modes = sorted(
        {mode.value for mode in rep.committed_modes.values() if mode in _ABSTENTION_MODES}
    )
    mode_abstentions = sum(1 for mode in rep.committed_modes.values() if mode in _ABSTENTION_MODES)
    phys_abstentions = rep.physics.perturbation.abstained_count if rep.physics else 0
    total_abstentions = max(mode_abstentions, phys_abstentions)
    if total_abstentions > 0:
        detail = f" ({','.join(abstain_modes)})" if abstain_modes else ""
        tags.append(f"abstain={total_abstentions}{detail}")

    if rep.physics is not None:
        warn_count = (
            sum(rep.physics.warning_flags.values()) + rep.physics.perturbation.warning_count
        )
        if warn_count > 0:
            tags.append(f"warn={warn_count}")
        if rep.physics.cavity_conflict_detected:
            tags.append("cavity_conflict")
        if not rep.physics.stable:
            tags.append("unstable")

    return ", ".join(tags) if tags else "none"


def _format_report_row(rep: DualTrackReport, *, rollout_only: bool) -> str:
    """Format one DualTrackReport as a single Markdown table row."""
    modes = _format_modes(rep.committed_modes)
    show_recon = rep.recon_available is not False and not rollout_only
    in_iou = "—" if (not show_recon or rep.input_view_iou is None) else f"{rep.input_view_iou:.3f}"
    recon_iou = "—" if not show_recon else f"{rep.recon_mean_iou:.3f}"
    recon_psnr = "—" if not show_recon else f"{rep.recon_masked_psnr_db:.1f}"
    recon_ssim = (
        "—" if (not show_recon or rep.recon_masked_ssim is None) else f"{rep.recon_masked_ssim:.3f}"
    )
    geom_3d = (
        "—"
        if rep.geometry_3d is None
        else f"{rep.geometry_3d.chamfer_l2_norm:.3f} / {rep.geometry_3d.fscore_5pct:.2f}"
    )
    max_pen = f"{rep.physics.scale_normalized_max_pen:.3f}" if rep.physics else "—"
    vel_jump = "—"
    perturb = "—"
    if rep.physics and not rollout_only:
        vel_jump = f"{rep.physics.handover_max_vel_jump_mps:.2f}"
        if rep.physics.perturbation.eligible_bodies:
            perturb = f"{rep.physics.perturbation.survival_rate * 100:.1f}%"
    tail_iou = f"{rep.prefix_forecast.tail_mean_iou:.3f}" if rep.prefix_forecast else "—"
    miss_pen = f"{rep.prefix_forecast.missing_child_penalty:.2f}" if rep.prefix_forecast else "—"
    pen_score = f"{rep.prefix_forecast.penalized_tail_score:.3f}" if rep.prefix_forecast else "—"
    flags = _format_abstentions_and_warnings(rep)
    return (
        f"| `{rep.case_id}` | `{rep.regime}` | `{rep.method_tag}` | {modes} | "
        f"{in_iou} | {recon_iou} | {recon_psnr} | {recon_ssim} | {geom_3d} | "
        f"{max_pen} | {vel_jump} | {perturb} | "
        f"{tail_iou} | {miss_pen} | {pen_score} | {flags} | {rep.wall_time_s:.2f} |"
    )


def format_dual_track_markdown(
    reports: list[DualTrackReport], *, rollout_only: bool = False
) -> str:
    """Render a compact dual-track (Track A recon/physics + Track B 80% forecast) Markdown table."""
    header = (
        "| Case | Regime | Method | Modes | Input IoU | Recon IoU | Recon PSNR | Recon SSIM | "
        r"3D CD / F5 | MaxPen | max\|\|dv\|\| | Perturb-Surv% | Tail IoU | MissPen | PenScore | "
        "Abstain/Warn | Time(s) |\n"
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |"
    )
    rows = [header, *(_format_report_row(rep, rollout_only=rollout_only) for rep in reports)]
    return "\n".join(rows)
