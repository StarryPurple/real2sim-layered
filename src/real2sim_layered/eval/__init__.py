"""Dual-axis and dual-track visual and physical evaluation harness."""

from __future__ import annotations

from real2sim_layered.eval.dual_track import (
    DualTrackRunMeta,
    assemble_dual_track_report,
    compute_lineage_missing_child_penalty,
    compute_prefix_cutoff,
    evaluate_prefix_tail_forecast,
    format_dual_track_markdown,
    run_leak_free_prefix_check,
)
from real2sim_layered.eval.metrics import (
    EvalRunMeta,
    compute_frame_visual_metrics,
    evaluate_case_dual_axis,
    evaluate_multiview_rgba,
    format_reports_markdown,
)

__all__ = [
    "DualTrackRunMeta",
    "EvalRunMeta",
    "assemble_dual_track_report",
    "compute_frame_visual_metrics",
    "compute_lineage_missing_child_penalty",
    "compute_prefix_cutoff",
    "evaluate_case_dual_axis",
    "evaluate_multiview_rgba",
    "evaluate_prefix_tail_forecast",
    "format_dual_track_markdown",
    "format_reports_markdown",
    "run_leak_free_prefix_check",
]
