"""Unit tests for post-hoc Selective Real2Sim composite scoring, lane summaries, and counterfactual demo."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import imageio
import pytest

from real2sim_layered.eval.protocol import (
    ALL_ACTIVATION_MODES,
    DEFAULT_PHYS_ALPHA,
    DEFAULT_PHYS_BETA,
    DEFAULT_PHYS_GAMMA,
    CompositeScore,
    EvaluationRunMeta,
    assemble_evaluation_report,
    compute_composite_scores,
    format_evaluation_markdown,
)
from real2sim_layered.schemas import (
    ActivationMode,
    EntitySpec,
    EvaluationReport,
    FactorizedSceneIR,
    Geometry3DMetrics,
    KeyframePose,
    MvoikCase,
    PartSpec,
    PhysicalRegime,
    PhysicsDiagnostics,
    PsiDiagnostics,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(script_name: str) -> Any:
    path = _REPO_ROOT / "scripts" / f"{script_name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_{script_name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_report(
    *,
    case_id: str = "0005_brick_fall_2",
    committed_modes: dict[str, ActivationMode] | None = None,
    recon_mean_iou: float = 0.60,
    recon_masked_ssim: float | None = 0.20,
    fscore_5pct: float | None = 0.70,
    max_pen: float = 0.05,
    vel_jump: float = 0.40,
    stable: bool = True,
) -> EvaluationReport:
    geom3d = (
        Geometry3DMetrics(
            chamfer_l2_norm=0.04,
            fscore_5pct=fscore_5pct,
            fscore_10pct=min(1.0, fscore_5pct + 0.15),
            num_frames=10,
        )
        if fscore_5pct is not None
        else None
    )
    physics = PhysicsDiagnostics(
        backend_id="mujoco",
        num_steps=60,
        stable=stable,
        scale_normalized_max_pen=max_pen,
        handover_max_vel_jump_mps=vel_jump,
    )
    return EvaluationReport(
        case_id=case_id,
        regime=PhysicalRegime.RIGID,
        method_tag="selective_r2s",
        backend_id="mujoco",
        committed_modes=committed_modes or {"e0": ActivationMode.L3_AUTONOMOUS},
        recon_available=True,
        recon_mean_iou=recon_mean_iou,
        recon_masked_ssim=recon_masked_ssim,
        geometry_3d=geom3d,
        physics=physics,
    )


def test_compute_composite_scores_normalized_ssim_and_s_geo() -> None:
    report = _make_report(
        recon_mean_iou=0.60,
        recon_masked_ssim=-0.20,
        fscore_5pct=0.80,
        max_pen=0.0,
        vel_jump=0.0,
    )
    score = compute_composite_scores(report)
    assert isinstance(score, CompositeScore)
    assert score.ssim_norm == pytest.approx(0.40)
    assert score.s_geo == pytest.approx((0.60 + 0.40 + 0.80) / 3.0)
    assert score.s_phys == pytest.approx(1.0)
    assert score.s_recon == pytest.approx(0.5 * score.s_geo + 0.5 * score.s_phys)
    assert score.e_float is None
    assert score.e_float_available is False

    # Boundary SSIM=-1.0 -> ssim_norm=0.0, without 3D geometry -> 2-term mean
    report_min = _make_report(
        recon_mean_iou=0.50,
        recon_masked_ssim=-1.0,
        fscore_5pct=None,
    )
    score_min = compute_composite_scores(report_min)
    assert score_min.ssim_norm == pytest.approx(0.0)
    assert score_min.s_geo == pytest.approx(0.25)

    # Missing SSIM -> ssim_norm=None, 1-term s_geo=IoU
    report_no_ssim = _make_report(
        recon_mean_iou=0.72,
        recon_masked_ssim=None,
        fscore_5pct=None,
    )
    score_no_ssim = compute_composite_scores(report_no_ssim)
    assert score_no_ssim.ssim_norm is None
    assert score_no_ssim.s_geo == pytest.approx(0.72)


def test_compute_composite_scores_s_phys_fallback_and_psi_override() -> None:
    report = _make_report(max_pen=0.10, vel_jump=1.20)
    score_fb = compute_composite_scores(report)
    norm_jump = 1.20 / math.sqrt(9.81 * 0.1)
    expected_fb = math.exp(-DEFAULT_PHYS_ALPHA * 0.10) * math.exp(-DEFAULT_PHYS_BETA * norm_jump)
    assert score_fb.e_pen == pytest.approx(0.10)
    assert score_fb.e_jump == pytest.approx(norm_jump)
    assert score_fb.e_float is None
    assert score_fb.e_float_available is False
    assert score_fb.s_phys == pytest.approx(expected_fb)
    assert score_fb.s_recon == pytest.approx(0.5 * score_fb.s_geo + 0.5 * expected_fb)

    # Explicit PsiDiagnostics with e_float=None
    psi_no_float = PsiDiagnostics(e_pen=0.04, e_jump=0.50, e_float=None)
    score_psi_none = compute_composite_scores(report, psi=psi_no_float)
    expected_psi_none = math.exp(-DEFAULT_PHYS_ALPHA * 0.04) * math.exp(-DEFAULT_PHYS_BETA * 0.50)
    assert score_psi_none.e_float_available is False
    assert score_psi_none.s_phys == pytest.approx(expected_psi_none)

    # Explicit PsiDiagnostics with e_float populated
    psi_with_float = PsiDiagnostics(e_pen=0.04, e_jump=0.50, e_float=0.25)
    score_psi_float = compute_composite_scores(report, psi=psi_with_float)
    expected_psi_float = expected_psi_none * math.exp(-DEFAULT_PHYS_GAMMA * 0.25)
    assert score_psi_float.e_float_available is True
    assert score_psi_float.e_float == pytest.approx(0.25)
    assert score_psi_float.s_phys == pytest.approx(expected_psi_float)

    # Unstable solver forces finite=False and s_phys=0.0
    unstable = _make_report(max_pen=0.0, vel_jump=0.0, stable=False)
    score_unstable = compute_composite_scores(unstable)
    assert score_unstable.finite is False
    assert score_unstable.s_phys == 0.0


def test_compute_composite_scores_all_eight_activation_modes() -> None:
    assert len(ALL_ACTIVATION_MODES) == 8
    committed = {f"ent_{idx}": mode for idx, mode in enumerate(ALL_ACTIVATION_MODES)}
    committed["ent_extra_l3"] = ActivationMode.L3_AUTONOMOUS
    report = _make_report(committed_modes=committed)
    score = compute_composite_scores(report)

    assert set(score.mode_counts.keys()) == {m.value for m in ActivationMode}
    assert score.mode_counts[ActivationMode.L3_AUTONOMOUS.value] == 2
    for mode in ALL_ACTIVATION_MODES:
        if mode != ActivationMode.L3_AUTONOMOUS:
            assert score.mode_counts[mode.value] == 1
    assert score.total_entities == 9
    assert score.l3_count == 2
    assert score.l0_count == 5


def test_existing_protocol_apis_remain_backwards_compatible(tmp_path: Path) -> None:
    case = MvoikCase(
        case_id="0005_brick_fall_2",
        regime=PhysicalRegime.RIGID,
        input_dir=tmp_path,
        eval_gt_dir=tmp_path,
        input_frames=[tmp_path / "00000.png"],
        eval_views={},
        num_frames=1,
        width=64,
        height=64,
    )
    meta = EvaluationRunMeta(backend_id="mujoco", wall_time_s=1.25)
    rep = assemble_evaluation_report(
        case,
        method_tag="legacy_check",
        committed_modes={"e0": ActivationMode.L3_AUTONOMOUS},
        meta=meta,
    )
    md = format_evaluation_markdown([rep])
    assert "0005_brick_fall_2" in md
    assert "L3_AUTONOMOUS" in md


def test_posthoc_metrics_script_on_synthetic_lanes(tmp_path: Path) -> None:
    posthoc = _load_script_module("posthoc_metrics")
    lanes_root = tmp_path / "lanes"
    r11_dir = tmp_path / "r11"
    out_dir = tmp_path / "summary_out"

    def _write_case(
        root: Path,
        case_id: str,
        *,
        modes: dict[str, ActivationMode],
        iou: float,
        ssim: float | None,
        pen: float,
        jump: float = 0.0,
        psi: PsiDiagnostics | None = None,
    ) -> None:
        case_dir = root / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        rep = _make_report(
            case_id=case_id,
            committed_modes=modes,
            recon_mean_iou=iou,
            recon_masked_ssim=ssim,
            max_pen=pen,
            vel_jump=jump,
        )
        (case_dir / "report.json").write_text(rep.model_dump_json(indent=2), encoding="utf-8")
        (case_dir / "provenance.json").write_text(
            json.dumps({"case_id": case_id, "baseline_mode": root.name}),
            encoding="utf-8",
        )
        if psi is not None:
            (case_dir / "psi.json").write_text(psi.model_dump_json(indent=2), encoding="utf-8")

    # R11 reference (1 hard9 + 1 non-hard9)
    _write_case(
        r11_dir,
        "0005_brick_fall_2",
        modes={"e0": ActivationMode.L0_LOW_GAIN, "e1": ActivationMode.L0_INFEASIBLE},
        iou=0.42,
        ssim=0.14,
        pen=0.02,
    )
    _write_case(
        r11_dir,
        "0001_cut_banana_1",
        modes={"e0": ActivationMode.L1_DRIVEN},
        iou=0.55,
        ssim=0.30,
        pen=0.01,
    )

    # Lanes W, C, F across main + 4 baselines
    for lane in ("W", "C", "F"):
        _write_case(
            lanes_root / lane / "none",
            "0005_brick_fall_2",
            modes={"e0": ActivationMode.L3_AUTONOMOUS, "e1": ActivationMode.L1_DRIVEN},
            iou=0.62,
            ssim=0.40,
            pen=0.01,
            psi=PsiDiagnostics(e_pen=0.01, e_jump=0.10, e_float=None),
        )
        _write_case(
            lanes_root / lane / "none",
            "0001_cut_banana_1",
            modes={"e0": ActivationMode.L0_OOD, "e1": ActivationMode.L0_UNVERIFIABLE},
            iou=0.58,
            ssim=0.35,
            pen=0.02,
        )
        for baseline, mode_map, pen in (
            ("always_rigid", {"e0": ActivationMode.L3_AUTONOMOUS}, 0.25),
            ("always_l1", {"e0": ActivationMode.L1_DRIVEN}, 0.12),
            ("no_cavity", {"e0": ActivationMode.L0_INCONSISTENT}, 0.18),
            ("no_refiner", {"e0": ActivationMode.L2_BRIDGE}, 0.15),
        ):
            _write_case(
                lanes_root / lane / baseline,
                "0005_brick_fall_2",
                modes=mode_map,
                iou=0.50,
                ssim=0.20,
                pen=pen,
            )

    posthoc.main(
        [
            "--lanes-root",
            str(lanes_root),
            "--r11-dir",
            str(r11_dir),
            "--out-dir",
            str(out_dir),
        ]
    )

    json_path = out_dir / "summary_all_lanes.json"
    md_path = out_dir / "summary_all_lanes.md"
    assert json_path.is_file()
    assert md_path.is_file()

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["total_scored_cases"] == 2 + 3 * (2 + 4)
    assert summary["e_float_available_cases"] == 0
    assert "R11/none" in summary["groups"]
    assert "W/none" in summary["groups"]
    assert "W/always_rigid" in summary["groups"]
    assert "C/always_l1" in summary["groups"]
    assert "F/no_cavity" in summary["groups"]
    assert "F/no_refiner" in summary["groups"]
    assert summary["groups"]["W/none"]["all"]["n_cases"] == 2
    assert summary["groups"]["W/none"]["hard9"]["n_cases"] == 1
    assert summary["groups"]["W/none"]["all"]["mode_counts"]["L3_AUTONOMOUS"] == 1
    assert summary["groups"]["W/none"]["all"]["mode_counts"]["L0_OOD"] == 1
    assert summary["groups"]["W/none"]["all"]["mode_counts"]["L0_UNVERIFIABLE"] == 1

    md_text = md_path.read_text(encoding="utf-8")
    for token in (
        "R11",
        "always_rigid",
        "always_l1",
        "no_cavity",
        "no_refiner",
        "Hard-9",
        "L3_AUTONOMOUS",
        "L0_INFEASIBLE",
        "L0_UNVERIFIABLE",
        "L0_INCONSISTENT",
    ):
        assert token in md_text


@pytest.mark.parametrize("perturbation", ["impulse", "remove_support"])
def test_counterfactual_demo_renders_valid_mp4_with_l3_response(
    tmp_path: Path, perturbation: str
) -> None:
    demo = _load_script_module("counterfactual_demo")
    case_dir = tmp_path / "case_synth"
    (case_dir / "03_factorized_ir").mkdir(parents=True, exist_ok=True)

    ir = FactorizedSceneIR(
        case_token="clip_9999",
        num_frames=30,
        fps=30.0,
        floor_z_m=0.0,
        entities=[
            EntitySpec(
                entity_id="l3_block",
                label="autonomous block",
                parts=[
                    PartSpec(
                        part_id="l3_block_body",
                        label="block",
                        size_m=(0.08, 0.08, 0.08),
                        mass_kg=0.25,
                        rgba=(0.15, 0.72, 0.50, 1.0),
                    )
                ],
                keyframes=[
                    KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.045)),
                    KeyframePose(frame_idx=29, position=(0.0, 0.0, 0.045)),
                ],
            ),
            EntitySpec(
                entity_id="l1_anchor",
                label="kinematic anchor",
                is_kinematic_carrier=True,
                parts=[
                    PartSpec(
                        part_id="l1_anchor_body",
                        label="anchor",
                        size_m=(0.08, 0.08, 0.08),
                        mass_kg=0.5,
                        rgba=(0.85, 0.55, 0.15, 1.0),
                    )
                ],
                keyframes=[
                    KeyframePose(frame_idx=0, position=(-0.22, 0.0, 0.045)),
                    KeyframePose(frame_idx=29, position=(-0.22, 0.0, 0.045)),
                ],
            ),
        ],
    )
    report = _make_report(
        case_id="9999_synth_cf",
        committed_modes={
            "l3_block": ActivationMode.L3_AUTONOMOUS,
            "l1_anchor": ActivationMode.L1_DRIVEN,
        },
    )
    (case_dir / "03_factorized_ir" / "ir_final.json").write_text(
        ir.model_dump_json(indent=2), encoding="utf-8"
    )
    (case_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    out_mp4 = tmp_path / f"cf_{perturbation}.mp4"
    result = demo.run_counterfactual_demo(
        case_dir,
        out_mp4,
        perturbation=perturbation,
        num_steps=18,
    )
    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 4096
    assert result.l3_entity_ids == ("l3_block",)
    assert result.max_l3_position_delta_m > 0.05

    reader = imageio.get_reader(out_mp4, format="FFMPEG")
    try:
        first_frame = reader.get_data(0)
        assert first_frame.ndim == 3
        assert first_frame.shape[2] == 3
    finally:
        reader.close()
