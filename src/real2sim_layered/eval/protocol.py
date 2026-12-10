"""Full-video reconstruction and physics evaluation report assembly."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from real2sim_layered.eval.metrics import evaluate_multiview_rgba
from real2sim_layered.schemas import (
    ActivationMode,
    EvaluationReport,
    Geometry3DMetrics,
    MvoikCase,
    PhysicsDiagnostics,
)

_ABSTENTION_MODES = frozenset(
    {
        ActivationMode.L0_OOD,
        ActivationMode.L0_LOW_GAIN,
        ActivationMode.L0_INFEASIBLE,
    }
)


@dataclass(frozen=True)
class EvaluationRunMeta:
    """Execution cost and backend metadata attached to a full-video evaluation report."""

    backend_id: str = "unspecified"
    wall_time_s: float = 0.0
    reasoner_tokens_used: int = 0
    refinement_rounds: int = 0
    plugin_shift_warnings: tuple[str, ...] = ()
    eval_camera_mode: str = "fixed_heuristic"
    eval_frame0_align_iou: float | None = None
    eval_dynamic_iou: float | None = None
    geometry_3d: Geometry3DMetrics | None = None


def assemble_evaluation_report(
    case: MvoikCase,
    *,
    method_tag: str,
    committed_modes: dict[str, ActivationMode],
    recon_pred_by_view: dict[str, list[np.ndarray]] | None = None,
    recon_gt_by_view: dict[str, list[np.ndarray]] | None = None,
    physics: PhysicsDiagnostics | None = None,
    meta: EvaluationRunMeta | None = None,
) -> EvaluationReport:
    """Assemble an EvaluationReport from full-video reconstruction and physics diagnostics."""
    run_meta = meta or EvaluationRunMeta()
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

    return EvaluationReport(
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


def _format_abstentions_and_warnings(rep: EvaluationReport) -> str:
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


def _format_report_row(rep: EvaluationReport, *, rollout_only: bool) -> str:
    """Format one EvaluationReport as a single Markdown table row."""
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
    flags = _format_abstentions_and_warnings(rep)
    return (
        f"| `{rep.case_id}` | `{rep.regime}` | `{rep.method_tag}` | {modes} | "
        f"{in_iou} | {recon_iou} | {recon_psnr} | {recon_ssim} | {geom_3d} | "
        f"{max_pen} | {vel_jump} | {perturb} | {flags} | {rep.wall_time_s:.2f} |"
    )


def format_evaluation_markdown(
    reports: list[EvaluationReport], *, rollout_only: bool = False
) -> str:
    """Render a compact full-video reconstruction and physics Markdown table."""
    header = (
        "| Case | Regime | Method | Modes | Input IoU | Recon IoU | Recon PSNR | Recon SSIM | "
        r"3D CD / F5 | MaxPen | max\|\|dv\|\| | Perturb-Surv% | Abstain/Warn | Time(s) |"
        "\n"
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: | :---: | :--- | :---: |"
    )
    rows = [header, *(_format_report_row(rep, rollout_only=rollout_only) for rep in reports)]
    return "\n".join(rows)
