"""Evaluation metrics and full-video benchmark harness."""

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
from real2sim_layered.eval.protocol import (
    EvaluationRunMeta,
    assemble_evaluation_report,
    format_evaluation_markdown,
)

__all__ = [
    "CaseArtifactPaths",
    "CaseStageArtifacts",
    "EvaluationRunMeta",
    "ExtraMediaInputs",
    "align_eval_camera_frame0",
    "apply_sim3",
    "assemble_evaluation_report",
    "composite_rgba_on_studio_bg",
    "compute_chamfer_and_fscore",
    "compute_frame0_and_dynamic_iou",
    "compute_frame_visual_metrics",
    "compute_masked_ssim",
    "estimate_clean_static_background",
    "evaluate_3d_sequence",
    "evaluate_multiview_rgba",
    "export_case_artifacts",
    "export_comparison_video_mp4",
    "export_diagnostic_contact_sheet",
    "export_orthogonal_debug_video_mp4",
    "export_real_bg_composite_video_mp4",
    "export_rgba_video_mp4",
    "fit_frame0_sim3",
    "format_evaluation_markdown",
    "load_ply_xyz",
]
