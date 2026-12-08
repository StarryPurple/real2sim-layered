"""Stage-addressable reconstruction artifacts and headless diagnostic media."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import imageio
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from real2sim_layered.eval.dual_track import format_dual_track_markdown
from real2sim_layered.eval.metrics import compute_frame_visual_metrics
from real2sim_layered.schemas import (
    ActivationMode,
    CameraDepthBundle,
    DiagnosticRevision,
    DualTrackReport,
    FactorizedSceneIR,
    InstanceTrackBundle,
    LiftedAssetBundle,
    MultiGranularityPartGraph,
    PhysicsDiagnostics,
)


class CaseArtifactPaths(BaseModel):
    """Locations of stage outputs; absent optional media is represented by None."""

    root_dir: Path
    perception_dir: Path
    assets_dir: Path
    ir_dir: Path
    sim_dir: Path
    media_dir: Path
    tracks_json: Path
    depth_json: Path
    assets_manifest_json: Path
    part_graph_json: Path
    ir_initial_json: Path
    ir_final_json: Path
    revisions_json: Path
    mjcf_xml: Path | None = None
    execution_result_json: Path
    report_json: Path
    report_md: Path
    contact_sheet_png: Path | None = None
    view_videos: dict[str, Path] = Field(default_factory=dict)
    comparison_video_mp4: Path | None = None


class CaseStageArtifacts(BaseModel):
    """Serializable stage evidence, independent of the orchestration implementation."""

    tracks: InstanceTrackBundle
    depth: CameraDepthBundle
    assets: LiftedAssetBundle
    part_graph: MultiGranularityPartGraph
    ir_initial: FactorizedSceneIR
    ir_final: FactorizedSceneIR
    revisions: list[DiagnosticRevision]
    execution_result: dict[str, object]


def _rgba(frame: np.ndarray) -> np.ndarray:
    if frame.ndim != 3 or frame.shape[2] != 4 or min(frame.shape[:2]) < 1:
        raise ValueError("Expected a nonempty (H, W, 4) RGBA frame")
    if not np.issubdtype(frame.dtype, np.floating) or not np.isfinite(frame).all():
        raise ValueError("RGBA frames must contain finite floating-point values in [0, 1]")
    if np.any(frame < 0) or np.any(frame > 1):
        raise ValueError("RGBA values must lie in [0, 1]")
    return frame.astype(np.float32, copy=False)


def composite_rgba_on_studio_bg(
    frame_rgba: np.ndarray, bg_rgb: tuple[float, float, float] = (0.94, 0.95, 0.97)
) -> np.ndarray:
    """Composite straight RGBA and pad the bottom/right to even H.264 dimensions."""
    rgba = _rgba(frame_rgba)
    background = np.asarray(bg_rgb, dtype=np.float32)
    if background.shape != (3,) or not np.isfinite(background).all():
        raise ValueError("Background must be a finite RGB triple")
    if np.any(background < 0) or np.any(background > 1):
        raise ValueError("Background values must lie in [0, 1]")
    height, width = rgba.shape[:2]
    output = np.empty((height + height % 2, width + width % 2, 3), dtype=np.uint8)
    output[:] = np.rint(background * 255).astype(np.uint8)
    rgb = rgba[..., :3] * rgba[..., 3:4] + background * (1 - rgba[..., 3:4])
    output[:height, :width] = np.rint(rgb * 255).astype(np.uint8)
    return output


def _write_video(frames: list[np.ndarray], out_path: Path, fps: float) -> Path:
    if not frames or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Video requires nonempty frames and finite positive fps")
    if any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError("Video frames must have identical dimensions")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        out_path,
        format="FFMPEG",
        mode="I",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    with writer:
        for frame in frames:
            writer.append_data(frame)
    return out_path


def export_rgba_video_mp4(frames: list[np.ndarray], out_path: Path, *, fps: float = 10.0) -> Path:
    """Encode RGBA frames as a real H.264/yuv420p MP4 on a studio background."""
    return _write_video([composite_rgba_on_studio_bg(frame) for frame in frames], out_path, fps)


def _matched_frames(
    gt_frames: list[np.ndarray], pred_frames: list[np.ndarray]
) -> list[tuple[np.ndarray, np.ndarray]]:
    if not gt_frames or len(gt_frames) != len(pred_frames):
        raise ValueError("GT and prediction must have equal, nonzero frame counts")
    pairs = []
    for gt, pred in zip(gt_frames, pred_frames, strict=True):
        gt, pred = _rgba(gt), _rgba(pred)
        if gt.shape != pred.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        pairs.append((gt, pred))
    return pairs


def _comparison_frame(gt: np.ndarray, pred: np.ndarray, title: str) -> np.ndarray:
    gt_rgb = composite_rgba_on_studio_bg(gt)
    pred_rgb = composite_rgba_on_studio_bg(pred)
    overlay = np.ones_like(gt)
    overlay[..., :3] = 0.94
    for alpha, color in ((gt[..., 3:4], (1, 0, 1)), (pred[..., 3:4], (0, 1, 1))):
        overlay[..., :3] = overlay[..., :3] * (1 - alpha * 0.55) + np.asarray(color) * alpha * 0.55
    panels = np.concatenate((gt_rgb, pred_rgb, composite_rgba_on_studio_bg(overlay)), axis=1)
    header_height = 48
    image = Image.new("RGB", (panels.shape[1], panels.shape[0] + header_height), "#182333")
    image.paste(Image.fromarray(panels), (0, header_height))
    draw = ImageDraw.Draw(image)
    draw.text((8, 4), title, fill="white")
    for index, label in enumerate(("GT", "Reconstructed", "Overlay Diff")):
        draw.text((index * gt_rgb.shape[1] + 8, 27), label, fill="white")
    return np.asarray(image)


def export_comparison_video_mp4(
    gt_frames: list[np.ndarray],
    pred_frames: list[np.ndarray],
    out_path: Path,
    *,
    fps: float = 10.0,
    title: str = "",
) -> Path:
    """Encode GT, reconstruction, and magenta/cyan alpha overlays side by side."""
    frames = [
        _comparison_frame(gt, pred, title) for gt, pred in _matched_frames(gt_frames, pred_frames)
    ]
    return _write_video(frames, out_path, fps)


def _diagnostic_text(
    committed_modes: dict[str, ActivationMode],
    diagnostics: PhysicsDiagnostics | None,
    report: DualTrackReport | None,
) -> str:
    lines = [
        "Physics diagnostics",
        *(f"{key}: {mode.value}" for key, mode in committed_modes.items()),
    ]
    if diagnostics is None:
        lines.append("No physics diagnostics available")
    else:
        lines.extend(
            f"{key}: {value}"
            for key, value in diagnostics.model_dump().items()
            if isinstance(value, (bool, int, float, str))
        )
    if report is not None:
        lines.append(f"Track A available: {report.recon_available}")
        lines.append(f"Track B available: {report.prefix_forecast is not None}")
    return "\n".join(lines)


def export_diagnostic_contact_sheet(
    gt_views: dict[str, list[np.ndarray]],
    pred_views: dict[str, list[np.ndarray]],
    *,
    case_id: str,
    committed_modes: dict[str, ActivationMode],
    diagnostics: PhysicsDiagnostics | None,
    report: DualTrackReport | None,
    out_path: Path,
) -> Path:
    """Write sampled paired views, per-frame silhouette IoU, and physics diagnostics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shared = sorted(set(gt_views) & set(pred_views))
    figure, axes = plt.subplots(
        len(shared) + 1, 3, figsize=(15, 3 * len(shared) + 4), squeeze=False
    )
    try:
        figure.suptitle(f"{case_id} — GT / Reconstructed", fontsize=16)
        for row, name in enumerate(shared):
            pairs = _matched_frames(gt_views[name], pred_views[name])
            indices = np.linspace(0, len(pairs) - 1, min(3, len(pairs)), dtype=int)
            for column, index in enumerate(indices):
                gt, pred = pairs[index]
                axes[row, column].imshow(
                    np.concatenate(
                        (composite_rgba_on_studio_bg(gt), composite_rgba_on_studio_bg(pred))
                    )
                )
                axes[row, column].set_title(f"{name} · sample {index}")
            for axis in axes[row]:
                axis.axis("off")
            ious = [compute_frame_visual_metrics(pred, gt)[0] for gt, pred in pairs]
            axes[-1, 0].plot(range(len(ious)), ious, marker="o", markersize=3, label=name)
        axes[-1, 0].set(xlabel="Sample index", ylabel="Silhouette IoU", ylim=(-0.02, 1.02))
        axes[-1, 0].grid(alpha=0.2)
        if shared:
            axes[-1, 0].legend(fontsize=8)
        axes[-1, 1].axis("off")
        axes[-1, 2].axis("off")
        axes[-1, 1].text(
            0,
            1,
            _diagnostic_text(committed_modes, diagnostics, report),
            va="top",
            fontsize=8,
            family="monospace",
        )
        axes[-1, 2].text(
            0, 1, "GT: magenta\nReconstruction: cyan\nCanonical, uncalibrated views", va="top"
        )
        figure.tight_layout(rect=(0, 0, 1, 0.97))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(out_path, dpi=180, facecolor="white")
    finally:
        plt.close(figure)
    return out_path


def _case_paths(root: Path) -> CaseArtifactPaths:
    perception, assets, ir, sim, media = (
        root / name
        for name in (
            "01_perception",
            "02_assets_3d",
            "03_factorized_ir",
            "04_simulation",
            "05_renders_and_videos",
        )
    )
    for directory in (perception, assets, ir, sim, media):
        directory.mkdir(parents=True, exist_ok=True)
    return CaseArtifactPaths(
        root_dir=root,
        perception_dir=perception,
        assets_dir=assets,
        ir_dir=ir,
        sim_dir=sim,
        media_dir=media,
        tracks_json=perception / "tracks.json",
        depth_json=perception / "depth.json",
        assets_manifest_json=assets / "assets_manifest.json",
        part_graph_json=assets / "part_graph.json",
        ir_initial_json=ir / "ir_initial.json",
        ir_final_json=ir / "ir_final.json",
        revisions_json=ir / "revisions.json",
        execution_result_json=sim / "execution_result.json",
        report_json=root / "report.json",
        report_md=root / "report.md",
    )


def export_case_artifacts(
    out_dir: Path,
    *,
    stages: CaseStageArtifacts,
    report: DualTrackReport,
    gt_views: dict[str, list[np.ndarray]],
    pred_views: dict[str, list[np.ndarray]],
    mjcf_xml: str | None = None,
    fps: float = 10.0,
) -> CaseArtifactPaths:
    """Persist all five stages and available media without hiding encoding failures."""
    import json

    paths = _case_paths(out_dir)
    models = {
        paths.tracks_json: stages.tracks,
        paths.depth_json: stages.depth,
        paths.assets_manifest_json: stages.assets,
        paths.part_graph_json: stages.part_graph,
        paths.ir_initial_json: stages.ir_initial,
        paths.ir_final_json: stages.ir_final,
        paths.report_json: report,
    }
    for path, model in models.items():
        path.write_text(model.model_dump_json(indent=2), encoding="utf-8")
    paths.revisions_json.write_text(
        json.dumps(stages.model_dump(mode="json")["revisions"], indent=2), encoding="utf-8"
    )
    paths.execution_result_json.write_text(
        json.dumps(stages.execution_result, indent=2), encoding="utf-8"
    )
    paths.report_md.write_text(format_dual_track_markdown([report]) + "\n", encoding="utf-8")
    if mjcf_xml is not None:
        paths.mjcf_xml = paths.sim_dir / "scene.xml"
        paths.mjcf_xml.write_text(mjcf_xml, encoding="utf-8")
    for name, frames in sorted(pred_views.items()):
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Unsafe view name: {name!r}")
        paths.view_videos[name] = export_rgba_video_mp4(
            frames, paths.media_dir / f"{name}.mp4", fps=fps
        )
    shared = sorted(set(gt_views) & set(pred_views))
    if shared:
        primary = "eval_0" if "eval_0" in shared else shared[0]
        paths.comparison_video_mp4 = export_comparison_video_mp4(
            gt_views[primary],
            pred_views[primary],
            paths.media_dir / "comparison_gt_vs_recon.mp4",
            fps=fps,
            title=f"{report.case_id} · {primary}",
        )
    if pred_views:
        paths.contact_sheet_png = export_diagnostic_contact_sheet(
            gt_views,
            pred_views,
            case_id=report.case_id,
            committed_modes=report.committed_modes,
            diagnostics=report.physics,
            report=report,
            out_path=paths.media_dir / "contact_sheet.png",
        )
    (out_dir / "artifact_paths.json").write_text(paths.model_dump_json(indent=2), encoding="utf-8")
    return paths
