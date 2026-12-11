#!/usr/bin/env python3
"""Post-hoc Selective Real2Sim composite scoring and cross-lane summary generator."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from real2sim_layered.eval.protocol import (
    ALL_ACTIVATION_MODES,
    DEFAULT_PHYS_ALPHA,
    DEFAULT_PHYS_BETA,
    DEFAULT_PHYS_GAMMA,
    CompositeScore,
    compute_composite_scores,
)
from real2sim_layered.schemas import ActivationMode, EvaluationReport, PsiDiagnostics

HARD_CASES: frozenset[str] = frozenset(
    {
        "0005_brick_fall_2",
        "0010_peel_pear_1",
        "0014_press_ball_1",
        "0016_press_toy_1",
        "0017_press_toy_2",
        "0019_press_plastic_bag_1",
        "0023_shuffle_5",
        "0029_cups_uncover_object",
        "0031_cups_change_position",
    }
)

_LANE_ORDER: dict[str, int] = {"R11": 0, "W": 1, "C": 2, "F": 3}
_MODE_ORDER: dict[str, int] = {
    "none": 0,
    "always_rigid": 1,
    "always_l1": 2,
    "no_cavity": 3,
    "no_refiner": 4,
}


@dataclass(frozen=True)
class ScoredCaseRecord:
    """One post-hoc scored case discovered under a (lane, mode) directory."""

    lane: str
    mode: str
    case_id: str
    is_hard9: bool
    report: EvaluationReport
    score: CompositeScore
    provenance: dict[str, Any] | None = None


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else None


def _load_optional_psi(case_dir: Path) -> PsiDiagnostics | None:
    for rel in ("psi.json", "04_simulation/psi.json"):
        payload = _load_optional_json(case_dir / rel)
        if payload is not None:
            return PsiDiagnostics.model_validate(payload)
    return None


def _score_case_dir(
    lane: str,
    mode: str,
    case_dir: Path,
    *,
    alpha: float,
    beta: float,
    gamma: float,
) -> ScoredCaseRecord | None:
    report_path = case_dir / "report.json"
    if not report_path.is_file():
        return None
    raw_report = json.loads(report_path.read_text(encoding="utf-8"))
    report = EvaluationReport.model_validate(raw_report)
    psi = _load_optional_psi(case_dir)
    score = compute_composite_scores(report, psi=psi, alpha=alpha, beta=beta, gamma=gamma)
    provenance = _load_optional_json(case_dir / "provenance.json")
    case_id = report.case_id or case_dir.name
    return ScoredCaseRecord(
        lane=lane,
        mode=mode,
        case_id=case_id,
        is_hard9=case_id in HARD_CASES,
        report=report,
        score=score,
        provenance=provenance,
    )


def scan_lanes(
    lanes_root: Path,
    *,
    r11_dir: Path | None = None,
    alpha: float = DEFAULT_PHYS_ALPHA,
    beta: float = DEFAULT_PHYS_BETA,
    gamma: float = DEFAULT_PHYS_GAMMA,
) -> list[ScoredCaseRecord]:
    """Scan `<lanes_root>/<lane>/<mode>/<case_id>/report.json` and optional `--r11-dir`."""
    records: list[ScoredCaseRecord] = []
    if lanes_root.is_dir():
        for lane_dir in sorted(p for p in lanes_root.iterdir() if p.is_dir()):
            for mode_dir in sorted(p for p in lane_dir.iterdir() if p.is_dir()):
                for case_dir in sorted(p for p in mode_dir.iterdir() if p.is_dir()):
                    rec = _score_case_dir(
                        lane_dir.name,
                        mode_dir.name,
                        case_dir,
                        alpha=alpha,
                        beta=beta,
                        gamma=gamma,
                    )
                    if rec is not None:
                        records.append(rec)

    if r11_dir is not None and r11_dir.is_dir():
        records.extend(_scan_r11_dir(r11_dir, alpha=alpha, beta=beta, gamma=gamma))
    return records


def _scan_r11_dir(
    r11_dir: Path,
    *,
    alpha: float,
    beta: float,
    gamma: float,
) -> list[ScoredCaseRecord]:
    records: list[ScoredCaseRecord] = []
    for child in sorted(p for p in r11_dir.iterdir() if p.is_dir()):
        if (child / "report.json").is_file():
            rec = _score_case_dir("R11", "none", child, alpha=alpha, beta=beta, gamma=gamma)
            if rec is not None:
                records.append(rec)
            continue
        for case_dir in sorted(p for p in child.iterdir() if p.is_dir()):
            rec = _score_case_dir("R11", child.name, case_dir, alpha=alpha, beta=beta, gamma=gamma)
            if rec is not None:
                records.append(rec)
    return records


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _aggregate_records(records: list[ScoredCaseRecord]) -> dict[str, Any]:
    mode_counts = {mode.value: 0 for mode in ALL_ACTIVATION_MODES}
    for rec in records:
        for key, count in rec.score.mode_counts.items():
            mode_counts[key] = mode_counts.get(key, 0) + count

    total_entities = sum(rec.score.total_entities for rec in records)
    l3_total = mode_counts[ActivationMode.L3_AUTONOMOUS.value]
    l0_total = sum(rec.score.l0_count for rec in records)
    ious = [rec.report.recon_mean_iou for rec in records if rec.report.recon_available is not False]
    ssims = [rec.score.ssim_norm for rec in records if rec.score.ssim_norm is not None]
    f5s = [
        rec.report.geometry_3d.fscore_5pct for rec in records if rec.report.geometry_3d is not None
    ]
    return {
        "n_cases": len(records),
        "mean_iou": _mean_or_none(ious),
        "mean_ssim_norm": _mean_or_none(ssims),
        "mean_fscore_5pct": _mean_or_none(f5s),
        "mean_s_geo": _mean_or_none([rec.score.s_geo for rec in records]),
        "mean_s_phys": _mean_or_none([rec.score.s_phys for rec in records]),
        "mean_s_recon": _mean_or_none([rec.score.s_recon for rec in records]),
        "mean_e_pen": _mean_or_none([rec.score.e_pen for rec in records]),
        "mean_e_jump": _mean_or_none([rec.score.e_jump for rec in records]),
        "e_float_available_cases": sum(1 for rec in records if rec.score.e_float_available),
        "finite_rate": _mean_or_none([1.0 if rec.score.finite else 0.0 for rec in records]),
        "total_entities": total_entities,
        "l3_ratio": (l3_total / total_entities) if total_entities > 0 else 0.0,
        "l0_ratio": (l0_total / total_entities) if total_entities > 0 else 0.0,
        "mode_counts": mode_counts,
    }


def _group_sort_key(key: tuple[str, str]) -> tuple[int, str, int, str]:
    lane, mode = key
    return (_LANE_ORDER.get(lane, 99), lane, _MODE_ORDER.get(mode, 99), mode)


def summarize_all_lanes(
    records: list[ScoredCaseRecord],
    *,
    lanes_root: Path,
    r11_dir: Path | None = None,
) -> dict[str, Any]:
    """Aggregate scored records by `(lane, mode)` across full and hard-9 splits."""
    grouped: dict[tuple[str, str], list[ScoredCaseRecord]] = {}
    for rec in records:
        grouped.setdefault((rec.lane, rec.mode), []).append(rec)

    groups_payload: dict[str, dict[str, Any]] = {}
    for lane, mode in sorted(grouped, key=_group_sort_key):
        items = sorted(grouped[(lane, mode)], key=lambda item: item.case_id)
        hard_items = [item for item in items if item.is_hard9]
        groups_payload[f"{lane}/{mode}"] = {
            "lane": lane,
            "mode": mode,
            "all": _aggregate_records(items),
            "hard9": _aggregate_records(hard_items),
        }

    cases_payload = [
        {
            "lane": rec.lane,
            "mode": rec.mode,
            "case_id": rec.case_id,
            "is_hard9": rec.is_hard9,
            "score": rec.score.model_dump(mode="json"),
            "provenance": rec.provenance,
        }
        for rec in sorted(
            records,
            key=lambda item: (*_group_sort_key((item.lane, item.mode)), item.case_id),
        )
    ]
    return {
        "lanes_root": str(lanes_root),
        "r11_dir": str(r11_dir) if r11_dir is not None else None,
        "hard_cases": sorted(HARD_CASES),
        "total_scored_cases": len(records),
        "e_float_available_cases": sum(1 for rec in records if rec.score.e_float_available),
        "groups": groups_payload,
        "cases": cases_payload,
    }


def _fmt_opt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100.0:.1f}%"


def _render_score_table(groups: dict[str, dict[str, Any]], split_key: str) -> str:
    lines = [
        "| Lane | Mode | N | IoU | SSIM_norm | F5 | S_geo | S_phys | S_recon | e_pen | e_jump | L3% | L0% |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for group in groups.values():
        agg = group[split_key]
        if agg["n_cases"] == 0:
            continue
        lines.append(
            f"| `{group['lane']}` | `{group['mode']}` | {agg['n_cases']} | "
            f"{_fmt_opt(agg['mean_iou'])} | {_fmt_opt(agg['mean_ssim_norm'])} | "
            f"{_fmt_opt(agg['mean_fscore_5pct'])} | {_fmt_opt(agg['mean_s_geo'])} | "
            f"{_fmt_opt(agg['mean_s_phys'])} | {_fmt_opt(agg['mean_s_recon'])} | "
            f"{_fmt_opt(agg['mean_e_pen'])} | {_fmt_opt(agg['mean_e_jump'], 2)} | "
            f"{_fmt_pct(agg['l3_ratio'])} | {_fmt_pct(agg['l0_ratio'])} |"
        )
    if len(lines) == 2:
        lines.append("| — | — | 0 | — | — | — | — | — | — | — | — | — | — |")
    return "\n".join(lines)


def _render_mode_breakdown_table(groups: dict[str, dict[str, Any]], split_key: str) -> str:
    mode_headers = " | ".join(mode.value for mode in ALL_ACTIVATION_MODES)
    aligns = " | ".join(":---:" for _ in ALL_ACTIVATION_MODES)
    lines = [
        f"| Lane | Mode | Entities | {mode_headers} |",
        f"| :--- | :--- | :---: | {aligns} |",
    ]
    for group in groups.values():
        agg = group[split_key]
        if agg["n_cases"] == 0:
            continue
        counts = agg["mode_counts"]
        cells = " | ".join(str(counts.get(mode.value, 0)) for mode in ALL_ACTIVATION_MODES)
        lines.append(
            f"| `{group['lane']}` | `{group['mode']}` | {agg['total_entities']} | {cells} |"
        )
    if len(lines) == 2:
        empty = " | ".join("0" for _ in ALL_ACTIVATION_MODES)
        lines.append(f"| — | — | 0 | {empty} |")
    return "\n".join(lines)


def render_summary_markdown(summary: dict[str, Any]) -> str:
    """Render clean cross-lane and baseline comparison tables in Markdown."""
    groups: dict[str, dict[str, Any]] = summary["groups"]
    total = int(summary["total_scored_cases"])
    efloat_count = int(summary["e_float_available_cases"])
    efloat_note = (
        f"`e_float` available in {efloat_count}/{total} cases (`e_float_available=False` "
        "omits the floating penalty term and falls back to `e_pen` + `e_jump`)."
    )
    sections = [
        "# Selective Real2Sim Post-Hoc Evaluation Summary",
        "",
        f"- **Lanes root**: `{summary['lanes_root']}`",
        f"- **R11 reference dir**: `{summary['r11_dir'] or 'none'}`",
        f"- **Scored cases**: `{total}`",
        f"- **Floating term status**: {efloat_note}",
        "",
        "## 1. Full-Suite Mean (All Discovered Cases, up to 30)",
        "",
        _render_score_table(groups, "all"),
        "",
        "## 2. Hard-9 Showcase Mean",
        "",
        _render_score_table(groups, "hard9"),
        "",
        "## 3. Activation & L0/L3 Reason Breakdown (All Cases)",
        "",
        _render_mode_breakdown_table(groups, "all"),
        "",
        "## 4. Activation & L0/L3 Reason Breakdown (Hard-9)",
        "",
        _render_mode_breakdown_table(groups, "hard9"),
        "",
    ]
    return "\n".join(sections)


def run_posthoc_metrics(
    lanes_root: Path,
    *,
    r11_dir: Path | None = None,
    out_dir: Path | None = None,
    alpha: float = DEFAULT_PHYS_ALPHA,
    beta: float = DEFAULT_PHYS_BETA,
    gamma: float = DEFAULT_PHYS_GAMMA,
) -> tuple[dict[str, Any], Path, Path]:
    """Compute post-hoc metrics across all lanes and write JSON + Markdown summaries."""
    records = scan_lanes(lanes_root, r11_dir=r11_dir, alpha=alpha, beta=beta, gamma=gamma)
    summary = summarize_all_lanes(records, lanes_root=lanes_root, r11_dir=r11_dir)
    target_dir = out_dir if out_dir is not None else lanes_root
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "summary_all_lanes.json"
    md_path = target_dir / "summary_all_lanes.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(render_summary_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compute post-hoc Selective Real2Sim composite scores across lanes."
    )
    parser.add_argument(
        "--lanes-root",
        type=Path,
        required=True,
        help="Root directory containing <lane>/<mode>/<case_id>/report.json.",
    )
    parser.add_argument(
        "--r11-dir",
        type=Path,
        default=None,
        help="Optional R11 reference directory (<case_id>/report.json or <mode>/<case_id>/report.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write summary_all_lanes.json and summary_all_lanes.md (defaults to --lanes-root).",
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_PHYS_ALPHA)
    parser.add_argument("--beta", type=float, default=DEFAULT_PHYS_BETA)
    parser.add_argument("--gamma", type=float, default=DEFAULT_PHYS_GAMMA)
    args = parser.parse_args(argv)
    summary, json_path, md_path = run_posthoc_metrics(
        args.lanes_root,
        r11_dir=args.r11_dir,
        out_dir=args.out_dir,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
    )
    print(
        f"Scored {summary['total_scored_cases']} cases across {len(summary['groups'])} lane/mode groups.\n"
        f"Wrote {json_path}\n"
        f"Wrote {md_path}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
