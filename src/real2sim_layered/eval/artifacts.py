"""Stage-addressable reconstruction artifacts and headless diagnostic media."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from real2sim_layered.eval.metrics import compute_frame_visual_metrics
from real2sim_layered.eval.protocol import format_evaluation_markdown
from real2sim_layered.schemas import (
    ActivationMode,
    BackendArtifact,
    CameraDepthBundle,
    DiagnosticRevision,
    EvaluationReport,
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
    backend_artifacts: dict[str, Path] = Field(default_factory=dict)
    execution_result_json: Path
    report_json: Path
    report_md: Path
    contact_sheet_png: Path | None = None
    view_videos: dict[str, Path] = Field(default_factory=dict)
    comparison_video_mp4: Path | None = None
    input_comparison_video_mp4: Path | None = None
    debug_orthogonal_video_mp4: Path | None = None
    real_bg_composite_video_mp4: Path | None = None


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


def _shadow_map(shadow: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    if shadow.ndim != 2 or min(shadow.shape) < 1:
        raise ValueError(f"Expected a nonempty (H, W) shadow transmittance map, got {shadow.shape}")
    if not np.issubdtype(shadow.dtype, np.floating) or not np.isfinite(shadow).all():
        raise ValueError("Shadow transmittance must contain finite floating-point values in [0, 1]")
    if np.any(shadow < 0) or np.any(shadow > 1):
        raise ValueError("Shadow transmittance values must lie in [0, 1]")
    out = shadow.astype(np.float32, copy=False)
    if out.shape != target_hw:
        out = cv2.resize(out, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(out, 0.0, 1.0)


def composite_rgba_on_studio_bg(
    frame_rgba: np.ndarray,
    bg_rgb: tuple[float, float, float] = (0.94, 0.95, 0.97),
    *,
    shadow_transmittance: np.ndarray | None = None,
) -> np.ndarray:
    """Composite straight RGBA over studio background (optionally modulated by shadow transmittance)."""
    rgba = _rgba(frame_rgba)
    background = np.asarray(bg_rgb, dtype=np.float32)
    if background.shape != (3,) or not np.isfinite(background).all():
        raise ValueError("Background must be a finite RGB triple")
    if np.any(background < 0) or np.any(background > 1):
        raise ValueError("Background values must lie in [0, 1]")
    height, width = rgba.shape[:2]
    output = np.empty((height + height % 2, width + width % 2, 3), dtype=np.uint8)
    output[:] = np.rint(background * 255).astype(np.uint8)
    if shadow_transmittance is not None:
        shadow = _shadow_map(shadow_transmittance, (height, width))
        bg_plate = background[None, None, :] * shadow[..., None]
    else:
        bg_plate = background
    rgb = rgba[..., :3] * rgba[..., 3:4] + bg_plate * (1 - rgba[..., 3:4])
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


def export_rgba_video_mp4(
    frames: list[np.ndarray],
    out_path: Path,
    *,
    fps: float = 10.0,
    shadow_transmittance: list[np.ndarray] | None = None,
) -> Path:
    """Encode RGBA frames as a real H.264/yuv420p MP4 on a studio background."""
    if shadow_transmittance is not None and len(shadow_transmittance) != len(frames):
        raise ValueError(
            f"Shadow transmittance count ({len(shadow_transmittance)}) must match frames ({len(frames)})"
        )
    composited = [
        composite_rgba_on_studio_bg(
            frame,
            shadow_transmittance=(
                shadow_transmittance[idx] if shadow_transmittance is not None else None
            ),
        )
        for idx, frame in enumerate(frames)
    ]
    return _write_video(composited, out_path, fps)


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


def estimate_clean_static_background(
    raw_rgba_paths: list[Path], target_size: tuple[int, int]
) -> np.ndarray | None:
    """Extract a static tabletop plate via temporal median over alpha==0 pixels when real RGB exists."""
    if not raw_rgba_paths:
        return None
    sample_idx = np.linspace(0, len(raw_rgba_paths) - 1, min(12, len(raw_rgba_paths)), dtype=int)
    picked = [raw_rgba_paths[int(i)] for i in sorted(set(sample_idx.tolist()))]
    rgbs: list[np.ndarray] = []
    bg_masks: list[np.ndarray] = []
    has_real_bg = False
    for path in picked:
        with Image.open(path) as img:
            rgba = img.convert("RGBA")
            if rgba.size != target_size:
                rgba = rgba.resize(target_size, Image.Resampling.BILINEAR)
            arr = np.asarray(rgba, dtype=np.uint8)
        bg_mask = arr[..., 3] < 16
        if int(bg_mask.sum()) >= 64 and float(arr[bg_mask, :3].std()) > 5.0:
            has_real_bg = True
        rgbs.append(arr[..., :3].astype(np.float32))
        bg_masks.append(bg_mask)
    if not has_real_bg:
        return None
    rgb_stack = np.stack(rgbs, axis=0)  # (N, H, W, 3)
    mask_stack = np.stack(bg_masks, axis=0)  # (N, H, W)
    masked = np.where(mask_stack[..., None], rgb_stack, np.nan)
    bg_med = np.nanmedian(masked, axis=0)
    fallback = np.median(rgb_stack, axis=0)
    clean = np.where(np.isfinite(bg_med), bg_med, fallback)
    return np.clip(np.rint(clean), 0, 255).astype(np.uint8)


def export_real_bg_composite_video_mp4(
    pred_frames: list[np.ndarray],
    static_bg_rgb: np.ndarray,
    out_path: Path,
    *,
    fps: float = 10.0,
    shadow_transmittance: list[np.ndarray] | None = None,
) -> Path:
    """Composite reconstructed foreground RGBA frames over a static photographed tabletop plate."""
    if not pred_frames:
        raise ValueError("Video requires nonempty frames")
    if shadow_transmittance is not None and len(shadow_transmittance) != len(pred_frames):
        raise ValueError(
            f"Shadow transmittance count ({len(shadow_transmittance)}) must match frames ({len(pred_frames)})"
        )
    bg_f = static_bg_rgb.astype(np.float32) / 255.0
    out_frames: list[np.ndarray] = []
    for idx, pred in enumerate(pred_frames):
        rgba = _rgba(pred)
        height, width = rgba.shape[:2]
        bg = (
            cv2.resize(bg_f, (width, height), interpolation=cv2.INTER_LINEAR)
            if bg_f.shape[:2] != (height, width)
            else bg_f
        )
        if shadow_transmittance is not None:
            shadow = _shadow_map(shadow_transmittance[idx], (height, width))
            bg_shaded = bg * shadow[..., None]
        else:
            bg_shaded = bg
        canvas = np.zeros((height + height % 2, width + width % 2, 3), dtype=np.uint8)
        canvas[:height, :width] = np.clip(np.rint(bg_shaded * 255.0), 0, 255).astype(np.uint8)
        comp = rgba[..., :3] * rgba[..., 3:4] + bg_shaded * (1.0 - rgba[..., 3:4])
        canvas[:height, :width] = np.clip(np.rint(comp * 255.0), 0, 255).astype(np.uint8)
        if height % 2:
            canvas[-1, :width] = canvas[-2, :width]
        if width % 2:
            canvas[:, -1] = canvas[:, -2]
        out_frames.append(canvas)
    return _write_video(out_frames, out_path, fps)


_DEBUG_PANEL_META: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    ("textured", "1. Textured Recon (Studio Tabletop)", ()),
    (
        "activation",
        "2. Derived Activation Mode",
        (
            ("L3 Auto", "#009E73"),
            ("L2 Bridge", "#56B4E9"),
            ("L1 Driven", "#E69F00"),
            ("L0 Abstain", "#D55E00"),
        ),
    ),
    (
        "constitutive",
        "3. Plane I: Constitutive Mechanics",
        (
            ("Rigid", "#0072B2"),
            ("Elastic", "#CC79A7"),
            ("Flex 1D/2D", "#F0E442"),
            ("Plastic", "#D55E00"),
            ("Fluid", "#737373"),
        ),
    ),
    (
        "interface_contacts",
        "4. Plane I/II: Interface + Obs + Contacts",
        (
            ("Hollow", "#00B8D9"),
            ("Convex", "#2EA694"),
            ("Occluded", "#EB80B8"),
            ("Enclosed", "#DB339E"),
        ),
    ),
)


def _decorate_debug_tile(
    tile_rgb: np.ndarray, header_title: str, legend: tuple[tuple[str, str], ...]
) -> np.ndarray:
    tile_h, tile_w = tile_rgb.shape[:2]
    top_h = 24
    bot_h = 22
    panel = Image.new("RGB", (tile_w, tile_h + top_h + bot_h), "#161F2E")
    panel.paste(Image.fromarray(tile_rgb, mode="RGB"), (0, top_h))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 5), header_title, fill="#F3F6FA")
    cursor_x = 8
    y_box = tile_h + top_h + 5
    for label, color_hex in legend:
        draw.rectangle([cursor_x, y_box, cursor_x + 11, y_box + 11], fill=color_hex)
        draw.text((cursor_x + 15, y_box - 1), label, fill="#DCE3EE")
        cursor_x += 22 + len(label) * 7
        if cursor_x > tile_w - 60:
            break
    return np.asarray(panel, dtype=np.uint8)


def export_orthogonal_debug_video_mp4(
    debug_passes: dict[str, list[np.ndarray]],
    telemetry: list[dict[str, float | int]],
    out_path: Path,
    *,
    fps: float = 10.0,
    title: str = "",
    committed_modes: dict[str, ActivationMode] | None = None,
) -> Path:
    """Encode a 2x2 orthogonal factorized debug split-screen MP4 with live physics HUD."""
    keys = [key for key, _, _ in _DEBUG_PANEL_META]
    if any(key not in debug_passes or not debug_passes[key] for key in keys):
        raise ValueError("Debug orthogonal video requires all four nonempty pass sequences")
    n_frames = len(debug_passes[keys[0]])
    if any(len(debug_passes[key]) != n_frames for key in keys):
        raise ValueError("All debug pass sequences must have identical frame counts")

    modes = committed_modes or {}
    l3_cnt = sum(1 for m in modes.values() if m == ActivationMode.L3_AUTONOMOUS)
    l1_cnt = sum(1 for m in modes.values() if m == ActivationMode.L1_DRIVEN)
    l0_cnt = sum(
        1
        for m in modes.values()
        if m
        in {
            ActivationMode.L0_OOD,
            ActivationMode.L0_LOW_GAIN,
            ActivationMode.L0_INFEASIBLE,
            ActivationMode.L0_UNVERIFIABLE,
            ActivationMode.L0_INCONSISTENT,
        }
    )

    frames: list[np.ndarray] = []
    for t in range(n_frames):
        tiles = [
            _decorate_debug_tile(debug_passes[key][t], label, legend)
            for key, label, legend in _DEBUG_PANEL_META
        ]
        top_row = np.concatenate((tiles[0], tiles[1]), axis=1)
        bot_row = np.concatenate((tiles[2], tiles[3]), axis=1)
        grid = np.concatenate((top_row, bot_row), axis=0)
        banner_h = 30
        out_h = grid.shape[0] + banner_h
        out_w = grid.shape[1]
        out_h += out_h % 2
        out_w += out_w % 2
        canvas = Image.new("RGB", (out_w, out_h), "#0E1420")
        canvas.paste(Image.fromarray(grid, mode="RGB"), (0, banner_h))
        draw = ImageDraw.Draw(canvas)
        info = (
            telemetry[t] if t < len(telemetry) else {"frame_idx": t, "ncon": 0, "max_pen_mm": 0.0}
        )
        hud = (
            f"{title}  |  frame={info.get('frame_idx', t)}  |  "
            f"ncon={info.get('ncon', 0)}  |  max_pen={float(info.get('max_pen_mm', 0.0)):.2f}mm  |  "
            f"L3:{l3_cnt} L1:{l1_cnt} L0:{l0_cnt}"
        )
        draw.text((10, 8), hud, fill="#FFFFFF")
        frames.append(np.asarray(canvas, dtype=np.uint8))
    return _write_video(frames, out_path, fps)


def _diagnostic_text(
    committed_modes: dict[str, ActivationMode],
    diagnostics: PhysicsDiagnostics | None,
    report: EvaluationReport | None,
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
        lines.append(f"Recon available: {report.recon_available}")
    return "\n".join(lines)


def export_diagnostic_contact_sheet(
    gt_views: dict[str, list[np.ndarray]],
    pred_views: dict[str, list[np.ndarray]],
    *,
    case_id: str,
    committed_modes: dict[str, ActivationMode],
    diagnostics: PhysicsDiagnostics | None,
    report: EvaluationReport | None,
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


@dataclass(frozen=True)
class ExtraMediaInputs:
    """Optional visual diagnostic media inputs kept strictly outside quantitative scoring."""

    debug_passes: dict[str, list[np.ndarray]] | None = None
    debug_telemetry: list[dict[str, float | int]] | None = None
    static_bg_rgb: np.ndarray | None = None
    shadow_transmittance: dict[str, list[np.ndarray]] | None = None
    backend_artifacts: tuple[BackendArtifact, ...] = ()


def _sanitize_artifact_name(raw_name: str) -> str:
    """Extract a safe single-segment filename confined to sim_dir."""
    normalized = raw_name.replace("\\", "/").strip()
    basename = Path(normalized).name
    if not basename or basename in {".", ".."}:
        raise ValueError(f"Unsafe backend artifact name: {raw_name!r}")
    return basename


def _persist_backend_artifacts(
    paths: CaseArtifactPaths,
    mjcf_xml: str | None,
    backend_artifacts: tuple[BackendArtifact, ...],
) -> None:
    if mjcf_xml is not None:
        paths.mjcf_xml = paths.sim_dir / "scene.xml"
        paths.mjcf_xml.write_text(mjcf_xml, encoding="utf-8")
    for artifact in backend_artifacts:
        safe_name = _sanitize_artifact_name(artifact.name)
        dest = paths.sim_dir / safe_name
        dest.write_text(artifact.content, encoding="utf-8")
        paths.backend_artifacts[safe_name] = dest
        if paths.mjcf_xml is None and safe_name.endswith(".xml"):
            paths.mjcf_xml = paths.sim_dir / "scene.xml"
            if paths.mjcf_xml != dest:
                paths.mjcf_xml.write_text(artifact.content, encoding="utf-8")


def export_case_artifacts(
    out_dir: Path,
    *,
    stages: CaseStageArtifacts,
    report: EvaluationReport,
    gt_views: dict[str, list[np.ndarray]],
    pred_views: dict[str, list[np.ndarray]],
    mjcf_xml: str | None = None,
    fps: float = 10.0,
    extra_media: ExtraMediaInputs | None = None,
) -> CaseArtifactPaths:
    """Persist all five stages and available media without hiding encoding failures."""
    import json

    paths = _case_paths(out_dir)
    extra = extra_media or ExtraMediaInputs()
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
    paths.report_md.write_text(format_evaluation_markdown([report]) + "\n", encoding="utf-8")
    _persist_backend_artifacts(paths, mjcf_xml, extra.backend_artifacts)
    shadow_by_view = extra.shadow_transmittance or {}
    for name, frames in sorted(pred_views.items()):
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Unsafe view name: {name!r}")
        paths.view_videos[name] = export_rgba_video_mp4(
            frames,
            paths.media_dir / f"{name}.mp4",
            fps=fps,
            shadow_transmittance=shadow_by_view.get(name),
        )
    shared = sorted(set(gt_views) & set(pred_views))
    if shared:
        primary = "eval_0" if "eval_0" in shared else shared[0]
        paths.comparison_video_mp4 = export_comparison_video_mp4(
            gt_views[primary],
            pred_views[primary],
            paths.media_dir / "comparison_gt_vs_recon.mp4",
            fps=fps,
            title=f"{report.case_id} | {primary}",
        )
        if "input" in shared and primary != "input":
            paths.input_comparison_video_mp4 = export_comparison_video_mp4(
                gt_views["input"],
                pred_views["input"],
                paths.media_dir / "comparison_input_gt_vs_recon.mp4",
                fps=fps,
                title=f"{report.case_id} | input (calibrated)",
            )
    if extra.debug_passes:
        paths.debug_orthogonal_video_mp4 = export_orthogonal_debug_video_mp4(
            extra.debug_passes,
            extra.debug_telemetry or [],
            paths.media_dir / "debug_orthogonal_axes.mp4",
            fps=fps,
            title=report.case_id,
            committed_modes=report.committed_modes,
        )
    if extra.static_bg_rgb is not None and "input" in pred_views and pred_views["input"]:
        paths.real_bg_composite_video_mp4 = export_real_bg_composite_video_mp4(
            pred_views["input"],
            extra.static_bg_rgb,
            paths.media_dir / "input_on_real_bg.mp4",
            fps=fps,
            shadow_transmittance=shadow_by_view.get("input"),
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
