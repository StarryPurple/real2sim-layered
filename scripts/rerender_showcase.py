#!/usr/bin/env python3
"""Fast pose-refit + studio-lit MuJoCo re-renderer for showcase cases from cached stages."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from real2sim_layered.cli import _canonical_cameras, _load_gt, _post_inference_align_eval_cameras
from real2sim_layered.eval.artifacts import CaseStageArtifacts, export_comparison_video_mp4
from real2sim_layered.schemas import (
    ActivationMode,
    CameraDepthBundle,
    ConstitutiveKind,
    EvaluationReport,
    FactorizedSceneIR,
    InstanceTrackBundle,
    KeyframePose,
    LiftedAssetBundle,
    MultiGranularityPartGraph,
)
from real2sim_layered.sim.backends import MuJoCoBackend
from real2sim_layered.tools import load_case
from real2sim_layered.tools.pose_6dof import NativeSo3PoseTracker


def _load_model(path: Path, cls):
    raw = path.read_text(encoding="utf-8")
    if not Path("/mnt/workspace/wangziyu").exists():
        raw = raw.replace("/mnt/workspace/wangziyu/", "/home/wangziyu-s/pfs/personal/").replace(
            "/mnt/workspace/handzero-share/", "/home/wangziyu-s/pfs/project/handzero/"
        )
    return cls.model_validate(json.loads(raw))


def _apply_committed_modes(ir: FactorizedSceneIR, report: EvaluationReport) -> FactorizedSceneIR:
    """Enforce report.committed_modes (kinematic for non-L3/L2, rigid visual for OOD/non-L3)."""
    entities = []
    for entity in ir.entities:
        mode = report.committed_modes.get(entity.entity_id, ActivationMode.L1_DRIVEN)
        is_dynamic = mode in {ActivationMode.L3_AUTONOMOUS, ActivationMode.L2_BRIDGE}
        parts = []
        for part in entity.parts:
            if not is_dynamic or part.constitutive not in {
                ConstitutiveKind.RIGID,
                ConstitutiveKind.ELASTIC_SOLID,
                ConstitutiveKind.FLEXIBLE_1D_2D,
            }:
                parts.append(
                    part.model_copy(
                        update={
                            "constitutive": ConstitutiveKind.RIGID,
                            "mechanical_domain": None,
                            "continuum": None,
                            "attachments": [],
                        }
                    )
                )
            else:
                parts.append(part)
        entities.append(
            entity.model_copy(update={"is_kinematic_carrier": not is_dynamic, "parts": parts})
        )
    return ir.model_copy(update={"entities": entities, "constraints": []})


def _update_ir_poses(ir: FactorizedSceneIR, depth: CameraDepthBundle) -> FactorizedSceneIR:
    updated_entities = []
    for entity in ir.entities:
        pos_list = depth.positions_3d_by_instance.get(entity.entity_id)
        ori_list = depth.orientations_3d_by_instance.get(entity.entity_id)
        if not pos_list or not ori_list:
            updated_entities.append(entity)
            continue
        ori_map = dict(ori_list)
        scale_map = {kf.frame_idx: kf.scale for kf in entity.keyframes}
        new_kfs = [
            KeyframePose(
                frame_idx=int(frame_idx),
                position=pos,
                quat_wxyz=ori_map.get(frame_idx, (1.0, 0.0, 0.0, 0.0)),
                scale=scale_map.get(frame_idx, (1.0, 1.0, 1.0)),
            )
            for frame_idx, pos in pos_list
        ]
        updated_entities.append(entity.model_copy(update={"keyframes": new_kfs}))
    return ir.model_copy(update={"entities": updated_entities})


def _mean_iou(gt_frames: list[np.ndarray], pred_frames: list[np.ndarray]) -> float:
    ious = []
    for g, p in zip(gt_frames, pred_frames, strict=True):
        gm = g[..., 3] > 0.5
        pm = p[..., 3] > 0.5
        union = int(np.logical_or(gm, pm).sum())
        if union > 0:
            ious.append(float(np.logical_and(gm, pm).sum()) / union)
    return float(np.mean(ious)) if ious else 0.0


def rerender_case(
    case_dir: Path,
    dataset_root: Path,
    out_dir: Path,
    *,
    refit_pose: bool = True,
) -> None:
    report = _load_model(case_dir / "report.json", EvaluationReport)
    case_id = report.case_id or case_dir.name
    case = load_case(dataset_root, case_id)

    tracks = _load_model(case_dir / "01_perception" / "tracks.json", InstanceTrackBundle)
    depth = _load_model(case_dir / "01_perception" / "depth.json", CameraDepthBundle)
    assets = _load_model(case_dir / "02_assets_3d" / "assets_manifest.json", LiftedAssetBundle)
    pg_path = (
        case_dir / "02_assets_3d" / "part_graph.json"
        if (case_dir / "02_assets_3d" / "part_graph.json").is_file()
        else case_dir / "03_factorized_ir" / "part_graph.json"
    )
    part_graph = (
        _load_model(pg_path, MultiGranularityPartGraph)
        if pg_path.is_file()
        else MultiGranularityPartGraph(decomposer_id="none")
    )
    ir_initial = _load_model(case_dir / "03_factorized_ir" / "ir_initial.json", FactorizedSceneIR)
    ir_final = _load_model(case_dir / "03_factorized_ir" / "ir_final.json", FactorizedSceneIR)

    if refit_pose:
        depth = NativeSo3PoseTracker().track_poses(case, tracks, depth, assets)
        ir_final = _update_ir_poses(ir_final, depth)
    ir_final = _apply_committed_modes(ir_final, report)

    stages = CaseStageArtifacts(
        tracks=tracks,
        depth=depth,
        assets=assets,
        part_graph=part_graph,
        ir_initial=ir_initial,
        ir_final=ir_final,
        revisions=[],
        execution_result={},
    )
    indices = list(range(case.num_frames))
    gt_views = _load_gt(case, indices, include_input=True)
    cameras = _canonical_cameras(case, stages)
    # Render input + eval_0 only for crisp comparison videos.
    wanted = {name for name in ("input", "eval_0") if name in gt_views}
    cameras = [c for c in cameras if c.name in wanted]

    session = MuJoCoBackend().compile(ir_final)
    cameras, _ = _post_inference_align_eval_cameras(session, cameras, gt_views, [])
    bundle = session.render_views_with_passes(cameras, indices, include_shadows=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    fps = float(case.fps) if getattr(case, "fps", None) else 10.0
    if "input" in bundle.foreground_rgba and "input" in gt_views:
        export_comparison_video_mp4(
            gt_views["input"],
            bundle.foreground_rgba["input"],
            out_dir / "comparison_input_gt_vs_recon.mp4",
            fps=fps,
            title=f"{case_id} | input (calibrated)",
        )
        in_iou = _mean_iou(gt_views["input"], bundle.foreground_rgba["input"])
    else:
        in_iou = 0.0
    if "eval_0" in bundle.foreground_rgba and "eval_0" in gt_views:
        export_comparison_video_mp4(
            gt_views["eval_0"],
            bundle.foreground_rgba["eval_0"],
            out_dir / "comparison_gt_vs_recon.mp4",
            fps=fps,
            title=f"{case_id} | eval_0",
        )
        ev_iou = _mean_iou(gt_views["eval_0"], bundle.foreground_rgba["eval_0"])
    else:
        ev_iou = 0.0
    print(f"OK {case_id}: input_iou={in_iou:.3f} eval0_iou={ev_iou:.3f} -> {out_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Re-render showcase case with fixed lighting + pose prior."
    )
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-refit-pose", action="store_true")
    args = parser.parse_args(argv)
    rerender_case(
        args.case_dir,
        args.dataset_root,
        args.out_dir,
        refit_pose=not args.no_refit_pose,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
