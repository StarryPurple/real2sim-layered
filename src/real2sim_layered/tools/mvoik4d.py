"""MVOIK-4D dataset loader, regime taxonomy, and 5-case probe manifest."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from real2sim_layered.schemas import (
    EvaluationBundle,
    MvoikCase,
    ObservationScope,
    PhysicalRegime,
    ProbeCaseSpec,
    ProbeManifest,
)

_ANONYMIZED_TOKEN_RE = re.compile(r"^clip_[0-9a-fA-F]{4,}$")

DEFAULT_PROBE_MANIFEST = ProbeManifest(
    name="mvoik4d_with_gt_probe",
    split="with_gt",
    cases=[
        ProbeCaseSpec(
            case_id="0004_brick_fall_1",
            regime=PhysicalRegime.RIGID,
            rationale="Pure rigid-body gravity, tipping, and ground contact.",
        ),
        ProbeCaseSpec(
            case_id="0029_cups_uncover_object",
            regime=PhysicalRegime.OCCLUDED_KINEMATIC,
            rationale="Multi-object containment, occlusion, and object permanence.",
        ),
        ProbeCaseSpec(
            case_id="0014_press_ball_1",
            regime=PhysicalRegime.DEFORMABLE,
            rationale="Elastic contact compression where rigid-body physics fails.",
        ),
        ProbeCaseSpec(
            case_id="0000_cut_apple_1",
            regime=PhysicalRegime.TOPOLOGICAL_SPLIT,
            rationale="Cutting induces topological split into distinct sub-objects.",
        ),
        ProbeCaseSpec(
            case_id="0039_syringe_draw_eject_cola",
            regime=PhysicalRegime.MULTIPHYSICS_OOD,
            rationale="Fluid drawing/ejection outside rigid or elastic solver scope.",
        ),
    ],
)


def infer_regime_from_case_id(case_id: str) -> PhysicalRegime:
    """Classify an MVOIK-4D case ID into one of the five physical regimes."""
    name = case_id.lower()
    if any(tok in name for tok in ("cut_", "peel_")):
        return PhysicalRegime.TOPOLOGICAL_SPLIT
    if any(tok in name for tok in ("press_", "squeeze_", "fold_", "bend_", "stretch_")):
        return PhysicalRegime.DEFORMABLE
    if any(tok in name for tok in ("shuffle", "cups_", "cup_", "cover", "uncover", "box_open")):
        return PhysicalRegime.OCCLUDED_KINEMATIC
    if any(tok in name for tok in ("match_lit", "syringe", "pour_", "blow_", "cola", "fanta")):
        return PhysicalRegime.MULTIPHYSICS_OOD
    return PhysicalRegime.RIGID


def anonymize_case_token(case_id: str) -> str:
    """Strip object/action names and regime keywords into an anonymized `clip_XXXX` token."""
    cleaned = case_id.strip()
    if _ANONYMIZED_TOKEN_RE.match(cleaned):
        return cleaned.lower()
    prefix = cleaned.split("_", 1)[0]
    if prefix.isdigit():
        return f"clip_{prefix.zfill(4)}"
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:4]
    return f"clip_{digest}"


def compute_prefix_content_sha256(frame_paths: Sequence[Path]) -> str:
    """Compute a deterministic SHA-256 content fingerprint over ordered visible prefix frames."""
    digest = hashlib.sha256()
    for path in frame_paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(path.read_bytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def build_observation_scope(
    case: MvoikCase, *, cutoff_frame: int | None = None
) -> ObservationScope:
    """Build a leak-free inference view exposing only whitelisted visible frames."""
    if cutoff_frame is not None and cutoff_frame < 1:
        raise ValueError(f"cutoff_frame must be >= 1; got {cutoff_frame}")
    visible = (
        list(case.input_frames[:cutoff_frame])
        if cutoff_frame is not None
        else list(case.input_frames)
    )
    if not visible:
        raise ValueError("ObservationScope requires at least one visible frame")
    return ObservationScope(
        case_token=anonymize_case_token(case.case_id),
        visible_frame_paths=visible,
        visible_frame_count=len(visible),
        fps=case.fps,
        prefix_sha256=compute_prefix_content_sha256(visible),
        width=case.width,
        height=case.height,
    )


def build_evaluation_bundle(case: MvoikCase) -> EvaluationBundle:
    """Build a post-inference ground-truth bundle strictly separated from ObservationScope."""
    return EvaluationBundle(
        case_id=case.case_id,
        regime=case.regime,
        eval_views={name: list(paths) for name, paths in case.eval_views.items()},
        gt_ply_frames=list(case.gt_ply_frames),
    )


def truncate_case_prefix(
    case: MvoikCase,
    prefix_ratio: float = 0.8,
) -> tuple[MvoikCase, int]:
    """Slice an MvoikCase strictly to its visible prefix and drop tail frames and eval/PLY GT."""
    if not (0.0 < prefix_ratio < 1.0):
        raise ValueError(f"prefix_ratio must lie strictly in (0, 1); got {prefix_ratio}")
    total_frames = len(case.input_frames)
    if total_frames <= 0:
        raise ValueError("case.input_frames must be non-empty")
    raw_cutoff = math.floor(total_frames * prefix_ratio + 1e-9)
    cutoff = max(1, min(total_frames - 1, raw_cutoff)) if total_frames > 1 else 1
    truncated = case.model_copy(
        update={
            "input_frames": list(case.input_frames[:cutoff]),
            "eval_views": {},
            "gt_ply_frames": [],
            "num_frames": cutoff,
        }
    )
    return truncated, cutoff


def list_cases(dataset_root: Path, split: str = "with_gt") -> list[str]:
    """Return sorted case IDs present in `<dataset_root>/<split>/input`."""
    input_root = dataset_root / split / "input"
    if not input_root.is_dir():
        raise FileNotFoundError(f"MVOIK-4D split input directory not found: {input_root}")
    return sorted(p.name for p in input_root.iterdir() if p.is_dir())


def load_case(dataset_root: Path, case_id: str, split: str = "with_gt") -> MvoikCase:
    """Load frame paths, resolution, and regime metadata for one MVOIK-4D case."""
    input_dir = dataset_root / split / "input" / case_id
    eval_gt_dir = dataset_root / split / "eval_gt" / case_id
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Case input directory not found: {input_dir}")

    input_frames = sorted(input_dir.glob("*.png"))
    if not input_frames:
        raise ValueError(f"No PNG frames found in {input_dir}")

    with Image.open(input_frames[0]) as first_img:
        width, height = first_img.size

    eval_views: dict[str, list[Path]] = {}
    if eval_gt_dir.is_dir():
        for view_dir in sorted(p for p in eval_gt_dir.iterdir() if p.is_dir()):
            view_frames = sorted(view_dir.glob("*.png"))
            if view_frames:
                eval_views[view_dir.name] = view_frames

    gt_ply_frames: list[Path] = []
    ply_dir = dataset_root / "with_gt_gaussian_ls" / case_id
    if ply_dir.is_dir():
        gt_ply_frames = sorted(ply_dir.glob("*.ply"))

    return MvoikCase(
        case_id=case_id,
        split=split,
        regime=infer_regime_from_case_id(case_id),
        input_dir=input_dir,
        eval_gt_dir=eval_gt_dir,
        input_frames=input_frames,
        eval_views=eval_views,
        gt_ply_frames=gt_ply_frames,
        num_frames=len(input_frames),
        width=width,
        height=height,
    )


def load_probe_cases(
    dataset_root: Path,
    manifest: ProbeManifest = DEFAULT_PROBE_MANIFEST,
) -> list[MvoikCase]:
    """Load all cases defined in a probe manifest."""
    cases: list[MvoikCase] = []
    for spec in manifest.cases:
        loaded = load_case(dataset_root, spec.case_id, split=manifest.split)
        if loaded.regime != spec.regime:
            loaded = loaded.model_copy(update={"regime": spec.regime})
        cases.append(loaded)
    return cases


def sample_frame_indices(num_frames: int, max_frames: int = 8) -> list[int]:
    """Deterministically sample evenly spaced frame indices covering [0, num_frames - 1]."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if num_frames <= max_frames:
        return list(range(num_frames))
    raw = np.linspace(0, num_frames - 1, num=max_frames)
    return sorted({round(float(idx)) for idx in raw})


def load_rgba_frame(
    path: Path,
    target_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Load a PNG frame as float32 RGBA in [0, 1] with shape (H, W, 4)."""
    with Image.open(path) as img:
        rgba = img.convert("RGBA")
        if target_size is not None and rgba.size != target_size:
            rgba = rgba.resize(target_size, Image.Resampling.BILINEAR)
        arr = np.asarray(rgba, dtype=np.float32) / 255.0
    return arr
