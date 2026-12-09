"""Evaluation metrics and leak-free dual-track benchmark harness."""

from __future__ import annotations

from real2sim_layered.eval.artifacts import (
    CaseArtifactPaths,
    CaseStageArtifacts,
    ExtraMediaInputs,
    composite_rgba_on_studio_bg,
    estimate_clean_static_background,
    export_case_artifacts,
    export_comparison_video_mp4,
    export_diagnostic_contact_sheet,
    export_orthogonal_debug_video_mp4,
    export_real_bg_composite_video_mp4,
    export_rgba_video_mp4,
)
from real2sim_layered.eval.camera_align import (
    align_eval_camera_frame0,
    compute_frame0_and_dynamic_iou,
)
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
    compute_frame_visual_metrics,
    compute_masked_ssim,
    evaluate_multiview_rgba,
)
from real2sim_layered.eval.metrics_3d import (
    apply_sim3,
    compute_chamfer_and_fscore,
    evaluate_3d_sequence,
    fit_frame0_sim3,
    load_ply_xyz,
)

__all__ = [
    "CaseArtifactPaths",
    "CaseStageArtifacts",
    "DualTrackRunMeta",
    "ExtraMediaInputs",
    "align_eval_camera_frame0",
    "apply_sim3",
    "assemble_dual_track_report",
    "composite_rgba_on_studio_bg",
    "compute_chamfer_and_fscore",
    "compute_frame0_and_dynamic_iou",
    "compute_frame_visual_metrics",
    "compute_lineage_missing_child_penalty",
    "compute_masked_ssim",
    "compute_prefix_cutoff",
    "estimate_clean_static_background",
    "evaluate_3d_sequence",
    "evaluate_multiview_rgba",
    "evaluate_prefix_tail_forecast",
    "export_case_artifacts",
    "export_comparison_video_mp4",
    "export_diagnostic_contact_sheet",
    "export_orthogonal_debug_video_mp4",
    "export_real_bg_composite_video_mp4",
    "export_rgba_video_mp4",
    "fit_frame0_sim3",
    "format_dual_track_markdown",
    "load_ply_xyz",
    "run_leak_free_prefix_check",
]
