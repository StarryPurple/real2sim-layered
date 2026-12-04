"""CLI entrypoints for MVOIK-4D inspection, routing, rollouts, and evaluation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from real2sim_layered.agent import (
    LayeredRolloutResult,
    detect_and_apply_fallback,
    detect_escalation_windows,
    materialize_layer1_scene,
    render_layered_rollout,
    run_global_rigid_physics,
    run_layer2_escalation,
    run_layered_hybrid_rollout,
    synthesize_coarse_scene,
)
from real2sim_layered.eval import (
    DualTrackRunMeta,
    EvalRunMeta,
    assemble_dual_track_report,
    evaluate_case_dual_axis,
    evaluate_prefix_tail_forecast,
    format_dual_track_markdown,
    format_reports_markdown,
)
from real2sim_layered.schemas import (
    AssetBackend,
    CoarseSceneSpec,
    DualAxisReport,
    DualTrackEvalReport,
    ExecutionMode,
    InteractionGraph,
    MvoikCase,
    PhysicalRegime,
    PhysicsRouter,
    PrefixForecastMetrics,
    RuntimeConfig,
)
from real2sim_layered.tools import (
    HeuristicColdStartRouter,
    OpenAICompatVlmClient,
    ZeroShotVlmRouter,
    extract_case_dynamic_cues,
    list_cases,
    load_case,
    load_probe_cases,
    load_rgba_frame,
    sample_frame_indices,
    truncate_case_prefix,
)

_SMOKE_MJCF = """
<mujoco>
  <option gravity="0 0 -9.81" timestep="0.005"/>
  <worldbody>
    <light pos="0 0 2"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
    <body name="block" pos="0 0 0.06">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" mass="0.3" rgba="0.2 0.6 0.8 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _select_cases(
    cfg: RuntimeConfig,
    case_ids: list[str] | None = None,
    all_cases: bool = False,
) -> list[MvoikCase]:
    if all_cases:
        cases = [load_case(cfg.dataset_root, cid) for cid in list_cases(cfg.dataset_root)]
    else:
        cases = load_probe_cases(cfg.dataset_root)
    if not case_ids:
        return cases
    wanted = set(case_ids)
    return [c for c in cases if c.case_id in wanted]


def _load_gt_views(
    case: MvoikCase,
    indices: list[int],
    target_size: tuple[int, int] = (160, 120),
) -> dict[str, list[np.ndarray]]:
    views: dict[str, list[np.ndarray]] = {}
    for view_name, frames in sorted(case.eval_views.items()):
        if any(idx >= len(frames) for idx in indices):
            raise ValueError(
                f"View '{view_name}' in {case.case_id} has {len(frames)} frames, "
                f"cannot index {max(indices)}"
            )
        views[view_name] = [
            load_rgba_frame(frames[idx], target_size=target_size) for idx in indices
        ]
    return views


def _emit_reports(
    reports: list[DualAxisReport],
    json_path: Path | None = None,
    md_path: Path | None = None,
) -> None:
    md = format_reports_markdown(reports)
    print(md)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps([r.model_dump(mode="json") for r in reports], indent=2) + "\n",
            encoding="utf-8",
        )
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md + "\n", encoding="utf-8")


def _cmd_probe_inspect(cfg: RuntimeConfig) -> None:
    for case in _select_cases(cfg):
        views = sorted(case.eval_views.keys())
        print(
            f"{case.case_id:32s} regime={case.regime:20s} "
            f"frames={case.num_frames:3d} size={case.width}x{case.height} views={views}"
        )


def _cmd_eval_smoke(cfg: RuntimeConfig, out_path: Path | None) -> None:
    """Run an identity/upper-bound visual + MuJoCo physics smoke check on the 5 probe cases."""
    reports: list[DualAxisReport] = []
    for case in _select_cases(cfg):
        t0 = time.perf_counter()
        indices = sample_frame_indices(case.num_frames, max_frames=4)
        gt_by_view = _load_gt_views(case, indices)
        rep = evaluate_case_dual_axis(
            case=case,
            method_tag="smoke_oracle_check",
            pred_by_view=gt_by_view,
            gt_by_view=gt_by_view,
            mjcf_xml=_SMOKE_MJCF,
            meta=EvalRunMeta(physics_steps=120),
        )
        reports.append(rep.model_copy(update={"wall_time_s": time.perf_counter() - t0}))
    _emit_reports(reports, json_path=out_path)


def _cmd_extract_ikg(
    cfg: RuntimeConfig,
    case_ids: list[str] | None,
    max_frames: int,
    out_dir: Path | None,
    all_cases: bool = False,
    skip_existing: bool = True,
) -> None:
    client = OpenAICompatVlmClient(cfg.vlm)
    dest = out_dir or (cfg.outputs_root / "ikg_probe")
    dest.mkdir(parents=True, exist_ok=True)

    for case in _select_cases(cfg, case_ids, all_cases=all_cases):
        out_file = dest / f"{case.case_id}.json"
        if skip_existing and out_file.is_file():
            print(f"[SKIP] {case.case_id} already cached at {out_file}")
            continue
        t0 = time.perf_counter()
        result = client.extract_ikg(case, max_frames=max_frames)
        out_file.write_text(result.graph.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(
            f"[OK] {case.case_id} -> regime={result.graph.dominant_regime} "
            f"(gt={case.regime}) objects={len(result.graph.objects)} "
            f"intervals={len(result.graph.intervals)} tokens={result.total_tokens} "
            f"time={time.perf_counter() - t0:.1f}s saved={out_file}"
        )


def _load_or_extract_ikg(
    case: MvoikCase,
    cfg: RuntimeConfig,
    ikg_dir: Path | None,
    max_frames: int,
) -> tuple[InteractionGraph, int]:
    if ikg_dir is not None:
        cached = ikg_dir / f"{case.case_id}.json"
        if cached.is_file():
            return InteractionGraph.model_validate_json(cached.read_text(encoding="utf-8")), 0
    result = OpenAICompatVlmClient(cfg.vlm).extract_ikg(case, max_frames=max_frames)
    if ikg_dir is not None:
        ikg_dir.mkdir(parents=True, exist_ok=True)
        (ikg_dir / f"{case.case_id}.json").write_text(
            result.graph.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    return result.graph, result.total_tokens


@dataclass(frozen=True)
class _CaseEvalContext:
    case: MvoikCase
    ref_scene: CoarseSceneSpec
    eval_indices: list[int]
    gt_by_view: dict[str, list[np.ndarray]]
    tokens_used: int


def _materialize_and_eval(
    ctx: _CaseEvalContext,
    scene: CoarseSceneSpec,
    method_tag: str,
    execution_mode: ExecutionMode,
    out_dir: Path,
    t_start: float,
    anomaly_triggered: bool = False,
) -> DualAxisReport:
    artifacts = materialize_layer1_scene(
        scene=scene,
        frame_indices=ctx.eval_indices,
        views=list(ctx.gt_by_view.keys()),
        out_dir=out_dir,
        width=160,
        height=120,
    )
    report = evaluate_case_dual_axis(
        case=ctx.case,
        method_tag=method_tag,
        pred_by_view=artifacts.rendered_by_view,
        gt_by_view=ctx.gt_by_view,
        mjcf_xml=artifacts.mjcf_xml,
        scene=ctx.ref_scene,
        delivered_scene=scene,
        meta=EvalRunMeta(
            physics_steps=200,
            vlm_tokens_used=ctx.tokens_used,
            execution_mode=execution_mode,
            anomaly_triggered=anomaly_triggered,
        ),
    )
    return report.model_copy(update={"wall_time_s": time.perf_counter() - t_start})


def _cmd_run_layer1(
    cfg: RuntimeConfig,
    backend_arg: str,
    ikg_dir: Path | None,
    out_dir: Path,
    max_frames: int,
    case_ids: list[str] | None,
) -> None:
    if backend_arg == "both":
        backends = [AssetBackend.SIM_PROXY, AssetBackend.PROCEDURAL_BLENDER]
    elif backend_arg == "all":
        backends = [
            AssetBackend.SIM_PROXY,
            AssetBackend.PROCEDURAL_BLENDER,
            AssetBackend.IMAGE_TO_3D_SIM,
        ]
    else:
        backends = [AssetBackend(backend_arg)]
    reports: list[DualAxisReport] = []
    for case in _select_cases(cfg, case_ids):
        ikg, tokens_used = _load_or_extract_ikg(
            case, cfg=cfg, ikg_dir=ikg_dir, max_frames=max_frames
        )
        eval_indices = sample_frame_indices(case.num_frames, max_frames=max_frames)
        gt_by_view = _load_gt_views(case, eval_indices)

        for backend in backends:
            t0 = time.perf_counter()
            scene = synthesize_coarse_scene(
                case=case,
                ikg=ikg,
                backend=backend,
                max_frames=max_frames,
                asset_dir=cfg.outputs_root / "assets_image_to_3d" / case.case_id,
            )
            ctx = _CaseEvalContext(case, scene, eval_indices, gt_by_view, tokens_used)
            reports.append(
                _materialize_and_eval(
                    ctx=ctx,
                    scene=scene,
                    method_tag=f"L1_{backend.value}",
                    execution_mode="kinematic",
                    out_dir=out_dir / backend.value / case.case_id,
                    t_start=t0,
                )
            )
    _emit_reports(reports, json_path=out_dir / "reports.json", md_path=out_dir / "reports.md")


def _cmd_run_ablation(
    cfg: RuntimeConfig,
    backend: AssetBackend,
    ikg_dir: Path | None,
    out_dir: Path,
    max_frames: int,
    case_ids: list[str] | None,
    all_cases: bool,
) -> None:
    """Run controlled 4-way layering ablation: L1_only, L1_global_phys, L1_L2_local, L1_L2_L3_full."""
    reports: list[DualAxisReport] = []
    for case in _select_cases(cfg, case_ids, all_cases=all_cases):
        ikg, tokens_used = _load_or_extract_ikg(
            case, cfg=cfg, ikg_dir=ikg_dir, max_frames=max_frames
        )
        eval_indices = sample_frame_indices(case.num_frames, max_frames=max_frames)
        gt_by_view = _load_gt_views(case, eval_indices)

        # Arm 1: L1 only
        t1 = time.perf_counter()
        l1_scene = synthesize_coarse_scene(
            case=case,
            ikg=ikg,
            backend=backend,
            max_frames=max_frames,
            asset_dir=cfg.outputs_root / "assets_image_to_3d" / case.case_id,
        )
        ctx = _CaseEvalContext(case, l1_scene, eval_indices, gt_by_view, tokens_used)
        reports.append(
            _materialize_and_eval(
                ctx=ctx,
                scene=l1_scene,
                method_tag="L1_only",
                execution_mode="kinematic",
                out_dir=out_dir / "L1_only" / case.case_id,
                t_start=t1,
            )
        )

        # Arm 2: L1 + naive global rigid physics
        t2 = time.perf_counter()
        global_scene, _ = run_global_rigid_physics(l1_scene, eval_indices)
        reports.append(
            _materialize_and_eval(
                ctx=ctx,
                scene=global_scene,
                method_tag="L1_global_phys",
                execution_mode="physics_sim",
                out_dir=out_dir / "L1_global_phys" / case.case_id,
                t_start=t2,
            )
        )

        # Arm 3: L1 + L2 local physics escalation
        t3 = time.perf_counter()
        windows = detect_escalation_windows(case, ikg, eval_indices)
        l2_scene, l2_phys, _ = run_layer2_escalation(l1_scene, windows, eval_indices, case=case)
        reports.append(
            _materialize_and_eval(
                ctx=ctx,
                scene=l2_scene,
                method_tag="L1_L2_local",
                execution_mode="physics_sim",
                out_dir=out_dir / "L1_L2_local" / case.case_id,
                t_start=t3,
            )
        )

        # Arm 4: L1 + L2 + L3 anomaly detection and fallback
        t4 = time.perf_counter()
        l3_scene, anomaly = detect_and_apply_fallback(
            case=case,
            ikg=ikg,
            l1_scene=l1_scene,
            l2_scene=l2_scene,
            l2_phys=l2_phys,
            frame_indices=eval_indices,
        )
        print(
            f"[L3] {case.case_id:30s} triggered={anomaly.triggered!s:5s} "
            f"mode={anomaly.fallback_mode:20s} cv={anomaly.non_rigid_shape_cv:.2f} "
            f"sil_drop={anomaly.silhouette_drop:+.3f} reason={anomaly.reason}"
        )
        reports.append(
            _materialize_and_eval(
                ctx=ctx,
                scene=l3_scene,
                method_tag="L1_L2_L3_full",
                execution_mode=anomaly.fallback_mode,
                out_dir=out_dir / "L1_L2_L3_full" / case.case_id,
                t_start=t4,
                anomaly_triggered=anomaly.triggered,
            )
        )

    _emit_reports(reports, json_path=out_dir / "reports.json", md_path=out_dir / "reports.md")


def _rollout_v2(
    case: MvoikCase, router: PhysicsRouter, *, prefix_only: bool
) -> tuple[LayeredRolloutResult, int]:
    observed_case = truncate_case_prefix(case)[0] if prefix_only else case
    cues = extract_case_dynamic_cues(observed_case)
    result = run_layered_hybrid_rollout(
        case, router, cues=cues, base_objects=[], prefix_only=prefix_only, num_steps=None
    )
    return result, cues.cutoff_frame


def _cmd_run_layered_v2(
    cases: list[MvoikCase], router: PhysicsRouter, out_path: Path, *, prefix_only: bool
) -> None:
    summaries: list[dict[str, object]] = []
    for case in cases:
        result, visible_frames = _rollout_v2(case, router, prefix_only=prefix_only)
        summaries.append(
            {
                "case_id": case.case_id,
                "total_frames": case.num_frames,
                "visible_frames": visible_frames,
                **result.model_dump(mode="json", exclude={"plan", "mjcf_xml"}),
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(summaries)} rollout summaries to {out_path}")


def _dual_track_views(
    case: MvoikCase, result: LayeredRolloutResult, indices: list[int]
) -> tuple[dict[str, list[np.ndarray]] | None, dict[str, list[np.ndarray]] | None]:
    paths = {
        name: case.eval_views[name]
        for name in ("eval_0", "eval_1", "eval_2", "eval_3")
        if name in case.eval_views
    }
    if not indices or not paths or not result.mjcf_xml:
        return None, None
    gt_by_view = _load_gt_views(case.model_copy(update={"eval_views": paths}), indices)
    pred_by_view = render_layered_rollout(result, indices, list(paths))
    return pred_by_view, gt_by_view


def _tail_forecast(
    case: MvoikCase,
    result: LayeredRolloutResult,
    prediction: dict[str, list[np.ndarray]],
    truth: dict[str, list[np.ndarray]],
) -> PrefixForecastMetrics:
    # MVOIK-4D RGBA has no stable instance IDs. Score the two children of a bisection.
    slots = ["child_1", "child_2"] if case.regime == PhysicalRegime.TOPOLOGICAL_SPLIT else []
    child_count = len(set(result.split_child_ids))
    return evaluate_prefix_tail_forecast(
        prediction,
        truth,
        total_frames=case.num_frames,
        expected_child_ids=slots,
        predicted_child_ids=slots[:child_count],
    )


def _eval_dual_track_row(
    case: MvoikCase, router: PhysicsRouter, *, prefix_only: bool, render: bool
) -> tuple[DualTrackEvalReport, bool]:
    started = time.perf_counter()
    result, visible_frames = _rollout_v2(case, router, prefix_only=prefix_only)
    track = "B" if prefix_only else "A"
    prediction, truth, forecast = None, None, None
    if render:
        indices = (
            list(range(visible_frames, case.num_frames))
            if prefix_only
            else sample_frame_indices(case.num_frames)
        )
        try:
            prediction, truth = _dual_track_views(case, result, indices)
        except (ImportError, RuntimeError) as exc:
            print(f"[{case.case_id}] MuJoCo rendering unavailable: {exc}", file=sys.stderr)
            # A failed native OpenGL initialization can abort the process on retry.
            render = False
        if prefix_only and prediction is not None and truth is not None:
            forecast = _tail_forecast(case, result, prediction, truth)
    report = assemble_dual_track_report(
        case,
        method_tag=f"Track {track} ({visible_frames}/{case.num_frames} frames)",
        committed_modes=result.committed_modes,
        recon_pred_by_view=prediction if not prefix_only else None,
        recon_gt_by_view=truth if not prefix_only else None,
        physics=result.diagnostics,
        prefix_forecast=forecast,
        meta=DualTrackRunMeta(
            wall_time_s=time.perf_counter() - started,
            router_tokens_used=result.router_tokens_used,
        ),
    )
    return report, render


def _cmd_eval_dual_track(
    cases: list[MvoikCase], router: PhysicsRouter, *, render: bool = True
) -> None:
    reports = []
    for case in cases:
        for prefix_only in (False, True):
            report, render = _eval_dual_track_row(
                case, router, prefix_only=prefix_only, render=render
            )
            reports.append(report)
    print(format_dual_track_markdown(reports))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="real2sim-layered")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("probe-inspect", help="Inspect the 5 cross-regime MVOIK-4D probe cases.")

    p_smoke = sub.add_parser("eval-smoke", help="Run dual-axis smoke evaluation on probe cases.")
    p_smoke.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")

    p_ikg = sub.add_parser("extract-ikg", help="Extract structured G_int via configured VLM.")
    p_ikg.add_argument("--case", action="append", default=None, help="Optional case ID filter.")
    p_ikg.add_argument("--max-frames", type=int, default=6, help="Sampled frames per clip.")
    p_ikg.add_argument("--out-dir", type=Path, default=None, help="Output directory for JSONs.")
    p_ikg.add_argument("--all-cases", action="store_true", help="Run on all cases in with_gt.")
    p_ikg.add_argument(
        "--overwrite", action="store_true", help="Re-extract even when cached JSON exists."
    )

    p_l1 = sub.add_parser("run-layer1", help="Run Layer-1 coarse Real2Sim baseline on probe cases.")
    p_l1.add_argument(
        "--backend",
        choices=["sim_proxy", "procedural_blender", "image_to_3d_sim", "both", "all"],
        default="both",
        help="Geometry backend(s) to materialize and evaluate.",
    )
    p_l1.add_argument("--ikg-dir", type=Path, default=None, help="Cached InteractionGraph dir.")
    p_l1.add_argument("--out-dir", type=Path, default=Path("outputs/layer1_probe"))
    p_l1.add_argument("--max-frames", type=int, default=6)
    p_l1.add_argument("--case", action="append", default=None)

    p_ab = sub.add_parser(
        "run-ablation", help="Run 4-way layering ablation (L1 / Global / L2 / L3)."
    )
    p_ab.add_argument(
        "--backend",
        choices=["sim_proxy", "procedural_blender", "image_to_3d_sim"],
        default="sim_proxy",
    )
    p_ab.add_argument("--ikg-dir", type=Path, default=None, help="Cached InteractionGraph dir.")
    p_ab.add_argument("--out-dir", type=Path, default=Path("outputs/ablation_probe"))
    p_ab.add_argument("--max-frames", type=int, default=6)
    p_ab.add_argument("--case", action="append", default=None)
    p_ab.add_argument("--all-cases", action="store_true", help="Run on all cases in with_gt.")

    p_v2 = sub.add_parser("run-layered-v2", help="Run a layered-v2 rollout and save JSON.")
    p_v2.add_argument("--prefix-only", action="store_true", help="Observe only the first 80%%.")
    p_v2.add_argument("--out", type=Path, help="JSON output path.")
    p_dual = sub.add_parser(
        "eval-dual-track", help="Report v2 rollouts using full-video and 80%% prefix observations."
    )
    p_dual.add_argument(
        "--no-render", dest="render", action="store_false", help="Skip EGL rendering."
    )
    for layered_parser in (p_v2, p_dual):
        layered_parser.add_argument("--router", choices=["heuristic", "vlm"], default="heuristic")
        selection = layered_parser.add_mutually_exclusive_group()
        selection.add_argument(
            "--case", action="append", help="Case ID. Repeat for multiple cases."
        )
        selection.add_argument("--all-cases", action="store_true", help="Run all cases in with_gt.")

    return parser


def _run_v2_command(cfg: RuntimeConfig, args: argparse.Namespace) -> None:
    router: PhysicsRouter = (
        ZeroShotVlmRouter(OpenAICompatVlmClient(cfg.vlm))
        if args.router == "vlm"
        else HeuristicColdStartRouter()
    )
    cases = (
        [load_case(cfg.dataset_root, case_id) for case_id in dict.fromkeys(args.case)]
        if args.case
        else _select_cases(cfg, all_cases=args.all_cases)
    )
    if args.command == "run-layered-v2":
        out_path = args.out or (cfg.outputs_root / "layered_v2" / "summary.json")
        _cmd_run_layered_v2(cases, router, out_path, prefix_only=args.prefix_only)
    else:
        _cmd_eval_dual_track(cases, router, render=args.render)


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    cfg = RuntimeConfig.from_env()

    if args.command == "probe-inspect":
        _cmd_probe_inspect(cfg)
    elif args.command == "eval-smoke":
        _cmd_eval_smoke(cfg, out_path=args.out)
    elif args.command == "extract-ikg":
        _cmd_extract_ikg(
            cfg,
            case_ids=args.case,
            max_frames=args.max_frames,
            out_dir=args.out_dir,
            all_cases=args.all_cases,
            skip_existing=not args.overwrite,
        )
    elif args.command == "run-layer1":
        _cmd_run_layer1(
            cfg,
            backend_arg=args.backend,
            ikg_dir=args.ikg_dir,
            out_dir=args.out_dir,
            max_frames=args.max_frames,
            case_ids=args.case,
        )
    elif args.command == "run-ablation":
        _cmd_run_ablation(
            cfg,
            backend=AssetBackend(args.backend),
            ikg_dir=args.ikg_dir,
            out_dir=args.out_dir,
            max_frames=args.max_frames,
            case_ids=args.case,
            all_cases=args.all_cases,
        )
    elif args.command in {"run-layered-v2", "eval-dual-track"}:
        _run_v2_command(cfg, args)


if __name__ == "__main__":
    main()
