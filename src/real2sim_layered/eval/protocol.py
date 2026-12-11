"""Full-video reconstruction and physics evaluation report assembly."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from real2sim_layered.eval.metrics import evaluate_multiview_rgba
from real2sim_layered.schemas import (
    ActivationMode,
    EvaluationReport,
    FactorizedSceneIR,
    Geometry3DMetrics,
    MvoikCase,
    PhysicalRegime,
    PhysicsDiagnostics,
    PsiDiagnostics,
)
from real2sim_layered.verify import compute_psi_diagnostics

ALL_ACTIVATION_MODES: tuple[ActivationMode, ...] = (
    ActivationMode.L3_AUTONOMOUS,
    ActivationMode.L2_BRIDGE,
    ActivationMode.L1_DRIVEN,
    ActivationMode.L0_OOD,
    ActivationMode.L0_LOW_GAIN,
    ActivationMode.L0_INFEASIBLE,
    ActivationMode.L0_UNVERIFIABLE,
    ActivationMode.L0_INCONSISTENT,
)

DEFAULT_PHYS_ALPHA: float = 5.0
DEFAULT_PHYS_BETA: float = 0.5
DEFAULT_PHYS_GAMMA: float = 2.0

_ABSTENTION_MODES = frozenset(
    {
        ActivationMode.L0_OOD,
        ActivationMode.L0_LOW_GAIN,
        ActivationMode.L0_INFEASIBLE,
        ActivationMode.L0_UNVERIFIABLE,
        ActivationMode.L0_INCONSISTENT,
    }
)


class CompositeScore(BaseModel):
    """Post-hoc composite reconstruction and physics score for one EvaluationReport."""

    case_id: str
    regime: PhysicalRegime
    method_tag: str
    ssim_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    s_geo: float = Field(ge=0.0, le=1.0)
    s_phys: float = Field(ge=0.0, le=1.0)
    s_recon: float = Field(ge=0.0, le=1.0)
    e_pen: float = Field(default=0.0, ge=0.0)
    e_jump: float = Field(default=0.0, ge=0.0)
    e_float: float | None = Field(default=None, ge=0.0, le=1.0)
    e_float_available: bool = False
    finite: bool = True
    mode_counts: dict[str, int] = Field(default_factory=dict)
    total_entities: int = Field(default=0, ge=0)
    l3_count: int = Field(default=0, ge=0)
    l0_count: int = Field(default=0, ge=0)


def _clip01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


def _compute_s_geo(report: EvaluationReport) -> tuple[float | None, float]:
    ssim_norm = (
        _clip01((float(report.recon_masked_ssim) + 1.0) / 2.0)
        if report.recon_masked_ssim is not None
        else None
    )
    geo_terms: list[float] = []
    if report.recon_available is not False:
        geo_terms.append(_clip01(float(report.recon_mean_iou)))
        if ssim_norm is not None:
            geo_terms.append(ssim_norm)
    if report.geometry_3d is not None:
        geo_terms.append(_clip01(float(report.geometry_3d.fscore_5pct)))
    s_geo = _clip01(sum(geo_terms) / len(geo_terms)) if geo_terms else 0.0
    return ssim_norm, s_geo


def _compute_s_phys(
    report: EvaluationReport,
    psi: PsiDiagnostics | None,
    *,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[float, float, float, float | None, bool, bool]:
    if psi is not None:
        e_pen_raw = float(psi.e_pen)
        e_jump_raw = float(psi.e_jump)
        e_float = float(psi.e_float) if psi.e_float is not None else None
    elif report.physics is not None:
        e_pen_raw = float(report.physics.scale_normalized_max_pen)
        # Normalize raw velocity jump (m/s) by canonical characteristic speed sqrt(g * 0.1 m).
        e_jump_raw = float(report.physics.handover_max_vel_jump_mps) / math.sqrt(9.81 * 0.1)
        e_float = None
    else:
        return 0.0, 0.0, 0.0, None, False, False

    e_float_available = e_float is not None
    physics_stable = report.physics is None or (
        report.physics.stable and not report.physics.fatal_error
    )
    terms_finite = (
        math.isfinite(e_pen_raw)
        and math.isfinite(e_jump_raw)
        and (e_float is None or math.isfinite(e_float))
    )
    finite = physics_stable and terms_finite
    e_pen = max(0.0, e_pen_raw) if math.isfinite(e_pen_raw) else 0.0
    e_jump = max(0.0, e_jump_raw) if math.isfinite(e_jump_raw) else 0.0
    if not finite:
        return 0.0, e_pen, e_jump, e_float, e_float_available, False
    s_phys = math.exp(-alpha * e_pen) * math.exp(-beta * e_jump)
    if e_float is not None:
        s_phys *= math.exp(-gamma * max(0.0, e_float))
    return _clip01(s_phys), e_pen, e_jump, e_float, e_float_available, True


def _count_activation_modes(
    committed_modes: dict[str, ActivationMode],
) -> tuple[dict[str, int], int, int, int]:
    counts: dict[str, int] = {mode.value: 0 for mode in ALL_ACTIVATION_MODES}
    for mode in committed_modes.values():
        counts[mode.value] = counts.get(mode.value, 0) + 1
    total = len(committed_modes)
    l3_count = counts[ActivationMode.L3_AUTONOMOUS.value]
    l0_count = sum(counts[mode.value] for mode in _ABSTENTION_MODES)
    return counts, total, l3_count, l0_count


def compute_composite_scores(
    report: EvaluationReport,
    *,
    psi: PsiDiagnostics | None = None,
    alpha: float = DEFAULT_PHYS_ALPHA,
    beta: float = DEFAULT_PHYS_BETA,
    gamma: float = DEFAULT_PHYS_GAMMA,
) -> CompositeScore:
    """Compute post-hoc Selective Real2Sim composite scores (S_geo, S_phys, S_recon, modes)."""
    for name, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")

    ssim_norm, s_geo = _compute_s_geo(report)
    s_phys, e_pen, e_jump, e_float, e_float_available, finite = _compute_s_phys(
        report,
        psi,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    s_recon = _clip01(0.5 * s_geo + 0.5 * s_phys)
    mode_counts, total_entities, l3_count, l0_count = _count_activation_modes(
        report.committed_modes
    )
    return CompositeScore(
        case_id=report.case_id,
        regime=report.regime,
        method_tag=report.method_tag,
        ssim_norm=ssim_norm,
        s_geo=s_geo,
        s_phys=s_phys,
        s_recon=s_recon,
        e_pen=e_pen,
        e_jump=e_jump,
        e_float=e_float,
        e_float_available=e_float_available,
        finite=finite,
        mode_counts=mode_counts,
        total_entities=total_entities,
        l3_count=l3_count,
        l0_count=l0_count,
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


def evaluate_ir_psi(ir: FactorizedSceneIR) -> PsiDiagnostics:
    """Compute solver-independent PsiDiagnostics directly from a FactorizedSceneIR."""
    trajs = {
        ent.entity_id: [
            (
                kf.frame_idx,
                np.asarray(kf.position, dtype=np.float64),
                np.asarray(kf.quat_wxyz, dtype=np.float64),
            )
            for kf in ent.keyframes
        ]
        for ent in ir.entities
        if ent.keyframes
    }
    return compute_psi_diagnostics(ir, trajs, fps=ir.fps)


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
