"""Semantic multi-instance discovery and SAM 2.1 temporal mask tracking."""

from __future__ import annotations

import base64
import io
import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from openai import OpenAI
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment

from real2sim_layered.schemas import (
    CandidateTrackEvidence,
    InstanceProvenance,
    InstanceTrackBundle,
    MvoikCase,
    SlotCapabilitySpec,
    TrackRelationKind,
    TrackRelationSpec,
    VlmConfig,
)
from real2sim_layered.tools.mvoik4d import load_rgba_frame, sample_frame_indices

_THINK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_MIN_VISIBLE_AREA_PX = 16
_GENERIC_LABELS = frozenset({"", "object", "unknown", "item", "thing", "discovered_object"})
_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)

_DISCOVERY_PROMPT = """\
You are a precise object detector for 4D physical interaction scenes.
Inspect the provided ordered video frames. Bright pixels inside the cyan outline are the
segmented target foreground; dimmed pixels outside the outline show contextual background
(tabletop, room, and human hands/arms).
List EVERY distinct physical target object INSIDE the bright foreground mask that moves,
interacts, contacts, covers, cuts, presses, or appears in the scene.
IMPORTANT:
- DO NOT label human hands, fingers, wrists, arms, tables, or room background—ONLY list
  bright foreground objects inside the cyan mask!
- Separate touching objects, EVEN IF they share the same color! E.g.:
  * a knife touching an apple -> TWO objects: "knife", "apple"
  * a green pressing pen/stick touching a green wire spring ball -> TWO objects: "green stick", "green wire ball"
  * two stacked/colliding green blocks -> TWO objects: "top green block", "bottom green block"
  * two cups plus a clip plus a hidden ball -> "black clip", "white cup", "orange cup", "green ball"
  * a transparent syringe drawing/ejecting brown liquid -> "plastic syringe", "brown liquid puddle"
Return ONLY a JSON object with this exact schema (no markdown, no explanation):
{
  "objects": [
    {
      "label": "<2-4 word noun phrase>",
      "best_frame_pos": 0,
      "bbox_norm": [x0, y0, x1, y1]
    }
  ]
}
Where `best_frame_pos` is the 0-based index among the shown images where the object is most clearly
visible and separated, and `bbox_norm` is [x0, y0, x1, y1] normalized in [0.0, 1.0].
Emit every distinct physical object clearly visible inside the bright foreground mask (do not drop real objects due to an arbitrary count cap).
"""

_SOM_ADJUDICATION_PROMPT = """\
You are verifying candidate foreground regions in a 4D physical interaction video.
Existing tracked objects are drawn with labeled outlines (entity_0, entity_1, ...).
Each highlighted magenta region labeled C0, C1, ... is a newly detected foreground candidate.
For EACH candidate id (C0, C1, ...), classify its physical relationship to the scene:
- "independent_entity": a distinct, separate physical object not yet tracked (e.g., a second white cup or uncovered ball).
- "attached_part": a movable or structurally attached sub-part belonging to an existing entity (e.g., a hinged flip-top lid of a wipes package, or a handle/strap). Provide `parent_entity_id` and `link_kind` ("revolute_joint" or "boundary_attachment").
- "derived_event_object": a new physical object born by detaching/peeling/splitting from an existing entity (e.g., a peeled fruit skin). Provide `parent_entity_id` and `link_kind` ("fission_split").
- "noise": segmentation border sliver, shadow, background bleed, hand edge, or duplicate fragment of an already tracked object.
Return ONLY a JSON object:
{
  "decisions": [
    {
      "candidate_id": "C0",
      "verdict": "independent_entity",
      "label": "<2-4 word noun phrase>",
      "parent_entity_id": null,
      "link_kind": null
    }
  ]
}
"""


def _has_real_background(rgba: np.ndarray) -> bool:
    bg = rgba[rgba[..., 3] < 16, :3]
    return bg.size >= 64 and float(bg.std()) > 5.0


def _encode_rgb_on_white(rgba_path: Path, max_side: int = 512) -> str:
    with Image.open(rgba_path) as img:
        rgba = np.asarray(img.convert("RGBA"))
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32)
    if _has_real_background(rgba):
        comp = rgb * alpha + (rgb * 0.42 + 18.0) * (1.0 - alpha)
        fg_u8 = (rgba[..., 3] >= 128).astype(np.uint8) * 255
        contours, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        comp_u8 = np.clip(comp, 0, 255).astype(np.uint8)
        cv2.drawContours(comp_u8, contours, -1, (0, 230, 230), thickness=2)
        pil_img = Image.fromarray(comp_u8, mode="RGB")
    else:
        comp_u8 = np.clip(rgb * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(comp_u8, mode="RGB")
    pil_img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = _THINK_RE.sub("", raw_text)
    cleaned = re.split(r"</think\s*>", cleaned, flags=re.IGNORECASE)[-1]
    match = _JSON_FENCE_RE.search(cleaned)
    if match is not None:
        cleaned = match.group(1)
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No JSON object found in VLM discovery output")
    payload, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(payload, dict):
        raise ValueError("VLM discovery payload must be a JSON object")
    return cast(dict[str, Any], payload)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def _box_containment(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = min(area_a, area_b)
    return inter / denom if denom > 1e-6 else 0.0


def _mask_to_box(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def _clamp_box(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    x0 = max(0.0, min(float(width - 2), box[0]))
    y0 = max(0.0, min(float(height - 2), box[1]))
    x1 = max(x0 + 2.0, min(float(width), box[2]))
    y1 = max(y0 + 2.0, min(float(height), box[3]))
    return (x0, y0, x1, y1)


def _expand_box(
    box: tuple[float, float, float, float], width: int, height: int, ratio: float = 0.08
) -> tuple[float, float, float, float]:
    bw = box[2] - box[0]
    bh = box[3] - box[1]
    pad_x = max(4.0, bw * ratio)
    pad_y = max(4.0, bh * ratio)
    return _clamp_box(
        (box[0] - pad_x, box[1] - pad_y, box[2] + pad_x, box[3] + pad_y), width, height
    )


def raw_prob_iou(score_a: np.ndarray, score_b: np.ndarray) -> tuple[float, float]:
    """Compute (raw_prob_iou, containment) for two per-frame probability or binary masks."""
    sa = np.asarray(score_a, dtype=np.float32)
    sb = np.asarray(score_b, dtype=np.float32)
    ma = sa > 0.0
    mb = sb > 0.0
    area_a = int(ma.sum())
    area_b = int(mb.sum())
    if area_a == 0 or area_b == 0:
        return 0.0, 0.0
    inter = int((ma & mb).sum())
    union = int((ma | mb).sum())
    bin_iou = inter / union if union > 0 else 0.0
    soft_union = float(np.maximum(sa, sb).sum())
    soft_iou = float(np.minimum(sa, sb).sum()) / soft_union if soft_union > 1e-6 else 0.0
    containment = inter / min(area_a, area_b)
    return max(bin_iou, soft_iou), containment


def _track_rank_key(
    seed: dict[str, Any], scores: list[np.ndarray]
) -> tuple[float, int, float, int]:
    conf = float(seed.get("confidence", 0.5))
    label = str(seed.get("label", "")).strip().lower()
    specific = int(label not in _GENERIC_LABELS)
    active = sum(1 for s in scores if bool((s > 0.0).any()))
    prob_mass = float(sum(float(s.sum()) for s in scores))
    return (conf, specific, prob_mass, active)


def _pairwise_track_overlap(
    scores_a: list[np.ndarray], scores_b: list[np.ndarray]
) -> tuple[float, float, int]:
    ious: list[float] = []
    containments: list[float] = []
    for sa, sb in zip(scores_a, scores_b, strict=True):
        if bool((sa > 0.0).any()) and bool((sb > 0.0).any()):
            iou, cont = raw_prob_iou(sa, sb)
            ious.append(iou)
            containments.append(cont)
    if not ious:
        return 0.0, 0.0, 0
    return float(np.mean(ious)), float(np.mean(containments)), len(ious)


def _normalize_seed_label(label: Any) -> str:
    return " ".join(str(label or "").strip().lower().split())


def _is_distinct_seeded_pair(
    seed_a: dict[str, Any],
    seed_b: dict[str, Any],
    *,
    max_box_iou: float = 0.35,
) -> bool:
    """Return True when two seeds have distinct specific labels and separated prompt boxes."""
    label_a = _normalize_seed_label(seed_a.get("label", ""))
    label_b = _normalize_seed_label(seed_b.get("label", ""))
    if label_a in _GENERIC_LABELS or label_b in _GENERIC_LABELS or label_a == label_b:
        return False
    box_a = seed_a.get("box_px")
    box_b = seed_b.get("box_px")
    if box_a is None or box_b is None:
        return False
    return _box_iou(box_a, box_b) < max_box_iou


def deduplicate_ghost_tracks(
    seeds: list[dict[str, Any]],
    raw_scores_per_frame: list[list[np.ndarray]],
    *,
    iou_threshold: float = 0.55,
    containment_threshold: float = 0.80,
    distinct_iou_threshold: float = 0.65,
    distinct_box_iou_threshold: float = 0.35,
) -> tuple[list[dict[str, Any]], list[list[np.ndarray]]]:
    """Suppress duplicate overlapping ghost tracks before exclusive argmax assignment."""
    n_inst = len(seeds)
    n_frames = len(raw_scores_per_frame)
    if n_inst <= 1 or n_frames == 0:
        return list(seeds), [list(frame_scores) for frame_scores in raw_scores_per_frame]

    per_inst = [[raw_scores_per_frame[t][i] for t in range(n_frames)] for i in range(n_inst)]
    ranked = sorted(
        range(n_inst), key=lambda i: _track_rank_key(seeds[i], per_inst[i]), reverse=True
    )

    kept_indices: list[int] = []
    merged_per_inst: list[list[np.ndarray]] = []
    for idx in ranked:
        cand_scores = per_inst[idx]
        merged_into: int | None = None
        for kept_pos, existing_scores in enumerate(merged_per_inst):
            mean_iou, mean_cont, co_active = _pairwise_track_overlap(existing_scores, cand_scores)
            if co_active <= 0:
                continue
            distinct_pair = _is_distinct_seeded_pair(
                seeds[kept_indices[kept_pos]],
                seeds[idx],
                max_box_iou=distinct_box_iou_threshold,
            )
            should_merge = (
                mean_iou >= distinct_iou_threshold
                if distinct_pair
                else (mean_iou >= iou_threshold or mean_cont >= containment_threshold)
            )
            if should_merge:
                merged_into = kept_pos
                break
        if merged_into is not None:
            for t in range(n_frames):
                merged_per_inst[merged_into][t] = np.maximum(
                    merged_per_inst[merged_into][t], cand_scores[t]
                )
        else:
            kept_indices.append(idx)
            merged_per_inst.append([s.copy() for s in cand_scores])

    order = sorted(range(len(kept_indices)), key=lambda pos: kept_indices[pos])
    kept_seeds = [seeds[kept_indices[pos]] for pos in order]
    dedup_per_frame = [[merged_per_inst[pos][t] for pos in order] for t in range(n_frames)]
    return kept_seeds, dedup_per_frame


def compute_crop_occlusion_ratio(mask: np.ndarray, other_mask: np.ndarray) -> float:
    """Fraction of mask's 1px boundary pixels touching any other instance's mask."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return 0.0
    other = np.asarray(other_mask, dtype=bool)
    eroded = cv2.erode(m.astype(np.uint8), _KERNEL_3X3, iterations=1) > 0
    boundary = m & ~eroded
    boundary_px = int(boundary.sum())
    if boundary_px == 0 or not other.any():
        return 0.0
    dilated_other = cv2.dilate(other.astype(np.uint8), _KERNEL_3X3, iterations=1) > 0
    return float(int((boundary & dilated_other).sum()) / boundary_px)


def trim_shared_border(mask: np.ndarray, other_mask: np.ndarray, *, trim_px: int = 2) -> np.ndarray:
    """Trim 1-2 px strictly along pixels adjacent to other instances (never outer free edges)."""
    m = np.asarray(mask, dtype=bool)
    other = np.asarray(other_mask, dtype=bool)
    if not m.any() or not other.any() or trim_px <= 0:
        return m.copy()
    orig_area = int(m.sum())
    min_keep = max(_MIN_VISIBLE_AREA_PX, int(0.25 * orig_area))
    for radius in range(trim_px, 0, -1):
        near_other = cv2.dilate(other.astype(np.uint8), _KERNEL_3X3, iterations=radius) > 0
        trimmed = m & ~near_other
        if int(trimmed.sum()) >= min_keep:
            return trimmed
    return m.copy()


def select_best_crop_frame(
    instance_masks: list[np.ndarray],
    other_masks_per_frame: list[np.ndarray],
    *,
    top_k: int = 3,
    min_area_px: int = _MIN_VISIBLE_AREA_PX,
) -> tuple[int, float, list[int]]:
    """Score frames by area, minimal shared-border occlusion, and image-border margin."""
    areas = [int(np.asarray(m, dtype=bool).sum()) for m in instance_masks]
    max_area = max(areas, default=0)
    if max_area < min_area_px:
        return 0, 0.0, []

    scored: list[tuple[float, float, float, int, int, float]] = []
    for t, (mask, other) in enumerate(zip(instance_masks, other_masks_per_frame, strict=True)):
        area = areas[t]
        if area < min_area_px:
            continue
        m_bool = np.asarray(mask, dtype=bool)
        area_rel = area / max_area
        occ_ratio = compute_crop_occlusion_ratio(m_bool, other)
        box = _mask_to_box(m_bool)
        height, width = m_bool.shape[:2]
        if box is None:
            border_score = 0.0
        else:
            margin = min(box[0], box[1], float(width) - box[2], float(height) - box[3])
            border_ref = max(4.0, 0.05 * float(min(width, height)))
            border_score = min(1.0, max(0.0, margin / border_ref))
        clean_score = 0.45 * area_rel + 0.45 * (1.0 - occ_ratio) + 0.10 * border_score
        scored.append((clean_score, -occ_ratio, area_rel, -t, t, occ_ratio))

    if not scored:
        return 0, 0.0, []
    scored.sort(reverse=True)
    best_t = scored[0][4]
    best_occ = scored[0][5]
    top_positions = [entry[4] for entry in scored[: max(1, top_k)]]
    return best_t, best_occ, top_positions


def _save_isolated_crop(rgba_u8: np.ndarray, mask: np.ndarray, out_path: Path) -> Path:
    m_bool = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(m_bool)
    if ys.size == 0:
        # Never leak union foreground when an instance mask is empty.
        crop = np.zeros((8, 8, 4), dtype=np.uint8)
    else:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = rgba_u8[y0:y1, x0:x1].copy()
        local_mask = m_bool[y0:y1, x0:x1]
        crop[~local_mask] = 0
        pad = max(4, round(max(x1 - x0, y1 - y0) * 0.1))
        crop = np.pad(crop, ((pad, pad), (pad, pad), (0, 0)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop, mode="RGBA").save(out_path)
    return out_path


def _resolve_exclusive_masks(
    score_maps: list[np.ndarray], fg_alpha: np.ndarray
) -> list[np.ndarray]:
    """Enforce mutually exclusive instance masks strictly inside foreground alpha."""
    n_inst = len(score_maps)
    if n_inst == 0:
        return []
    stacked = np.stack(score_maps, axis=0)
    best_idx = np.argmax(stacked, axis=0)
    best_val = np.max(stacked, axis=0)
    valid = fg_alpha & (best_val > 0.0)
    masks: list[np.ndarray] = []
    for idx in range(n_inst):
        mask = (best_idx == idx) & valid
        if int(mask.sum()) < _MIN_VISIBLE_AREA_PX:
            mask = np.zeros_like(fg_alpha, dtype=bool)
        masks.append(mask)
    return masks


def _mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


def _extract_residual_components(
    fg: np.ndarray,
    tracked_masks: list[np.ndarray],
    min_area_px: int | None,
    min_fg_fraction: float,
) -> list[tuple[np.ndarray, int, tuple[float, float], bool]]:
    fg_bool = np.asarray(fg, dtype=bool)
    height, width = fg_bool.shape[:2]
    frame_area = max(1, height * width)
    fg_total = max(1, int(fg_bool.sum()))
    eff_min_area = min_area_px if min_area_px is not None else max(36, round(0.0004 * frame_area))
    eff_min_eroded = max(16, round(0.00005 * frame_area))
    tracked_union = (
        np.logical_or.reduce(tracked_masks) if tracked_masks else np.zeros_like(fg_bool, dtype=bool)
    )
    residual = fg_bool & ~tracked_union
    if int(residual.sum()) < _MIN_VISIBLE_AREA_PX:
        return []
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        residual.astype(np.uint8), connectivity=8
    )
    out: list[tuple[np.ndarray, int, tuple[float, float], bool]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < _MIN_VISIBLE_AREA_PX:
            continue
        comp_mask = labels == lbl
        eroded_px = int(cv2.erode(comp_mask.astype(np.uint8), _KERNEL_3X3, iterations=1).sum())
        # Filter 1-2 px border slivers around already-tracked objects.
        if eroded_px < 4:
            continue
        is_large = area >= eff_min_area or (area >= 36 and area >= min_fg_fraction * fg_total)
        meets_size = is_large and eroded_px >= eff_min_eroded
        out.append(
            (comp_mask, area, (float(centroids[lbl][0]), float(centroids[lbl][1])), meets_size)
        )
    out.sort(key=lambda item: item[1], reverse=True)
    return out[:16]


def _residual_pair_compatible(
    trk: dict[str, Any],
    comp_mask: np.ndarray,
    area: int,
    center: tuple[float, float],
    diag_px: float,
) -> tuple[bool, float]:
    """Require local spatial and area continuity so distant unrelated speckles cannot chain."""
    prev_mask: np.ndarray = trk["last_mask"]
    prev_area = max(1, int(trk["last_area"]))
    area_ratio = area / prev_area
    if area_ratio < 0.20 or area_ratio > 5.0:
        return False, float("inf")
    dist = float(np.hypot(trk["center"][0] - center[0], trk["center"][1] - center[1]))
    if bool((prev_mask & comp_mask).any()):
        return True, dist * 0.5
    equiv_d = 2.0 * float(np.sqrt(max(area, prev_area) / np.pi))
    max_step = max(0.08 * diag_px, 2.5 * equiv_d)
    if dist > max_step:
        return False, float("inf")
    return True, dist


def _link_residual_tracks(
    fg_alphas: list[np.ndarray],
    masks_per_frame: list[list[np.ndarray]],
    min_area_px: int | None,
    min_fg_fraction: float,
) -> list[dict[str, Any]]:
    height, width = fg_alphas[0].shape[:2]
    diag_px = float(np.hypot(width, height))
    tracks: list[dict[str, Any]] = []

    for t in range(len(fg_alphas)):
        comps = _extract_residual_components(
            fg_alphas[t], masks_per_frame[t], min_area_px, min_fg_fraction
        )
        if not comps:
            continue
        assigned: set[int] = set()
        if tracks:
            large_cost = diag_px * 10.0 + 1.0
            cost = np.full((len(tracks), len(comps)), large_cost, dtype=float)
            compat = np.zeros((len(tracks), len(comps)), dtype=bool)
            for ti, trk in enumerate(tracks):
                for ci, (comp_mask, area, center, _) in enumerate(comps):
                    ok, dist = _residual_pair_compatible(trk, comp_mask, area, center, diag_px)
                    if ok:
                        compat[ti, ci] = True
                        cost[ti, ci] = dist
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols, strict=True):
                if compat[r, c]:
                    comp_mask, area, center, meets_size = comps[c]
                    tracks[r]["frames"][t] = comp_mask
                    tracks[r]["area_sum"] += area
                    tracks[r]["max_area"] = max(tracks[r]["max_area"], area)
                    tracks[r]["center"] = center
                    tracks[r]["last_mask"] = comp_mask
                    tracks[r]["last_area"] = area
                    tracks[r]["meets_size"] = tracks[r]["meets_size"] or meets_size
                    assigned.add(c)
        for ci, (comp_mask, area, center, meets_size) in enumerate(comps):
            if ci not in assigned:
                tracks.append(
                    {
                        "frames": {t: comp_mask},
                        "area_sum": area,
                        "max_area": area,
                        "center": center,
                        "last_mask": comp_mask,
                        "last_area": area,
                        "meets_size": meets_size,
                    }
                )
    return tracks


def _compute_contact_and_parent(
    trk_frames: dict[int, np.ndarray],
    masks_per_frame: list[list[np.ndarray]],
) -> tuple[float, int | None, float]:
    vis_ts = sorted(trk_frames)
    n_existing = len(masks_per_frame[vis_ts[0]]) if vis_ts else 0
    if n_existing == 0:
        return 0.0, None, 1.0

    union_contacts: list[float] = []
    per_parent_contacts: list[list[float]] = [[] for _ in range(n_existing)]
    for t in vis_ts:
        cand_mask = trk_frames[t]
        existing = masks_per_frame[t]
        union_mask = np.logical_or.reduce(existing)
        union_contacts.append(compute_crop_occlusion_ratio(cand_mask, union_mask))
        for j, parent_mask in enumerate(existing):
            per_parent_contacts[j].append(compute_crop_occlusion_ratio(cand_mask, parent_mask))

    mean_contact = float(np.mean(union_contacts))
    parent_means = [float(np.mean(vals)) for vals in per_parent_contacts]
    best_parent = int(np.argmax(parent_means))
    if parent_means[best_parent] <= 0.0:
        return mean_contact, None, 1.0

    parent_areas = [
        int(masks_per_frame[t][best_parent].sum())
        for t in vis_ts
        if int(masks_per_frame[t][best_parent].sum()) >= _MIN_VISIBLE_AREA_PX
    ]
    if not parent_areas:
        return mean_contact, best_parent, 1.0
    cand_mean_area = float(np.mean([int(trk_frames[t].sum()) for t in vis_ts]))
    area_ratio = cand_mean_area / float(np.mean(parent_areas))
    return mean_contact, best_parent, area_ratio


def _check_co_moving_with_parent(
    trk_frames: dict[int, np.ndarray],
    masks_per_frame: list[list[np.ndarray]],
    parent_idx: int | None,
) -> tuple[bool, bool, bool]:
    """Return (co_moving_with_parent, parent_moved_during_visibility, candidate_moved)."""
    vis_ts = sorted(trk_frames)
    if parent_idx is None or len(vis_ts) < 2:
        return False, False, False

    valid_pairs = 0
    aligned_pairs = 0
    parent_moved = False
    cand_moved = False
    for t_a, t_b in itertools.pairwise(vis_ts):
        par_a = masks_per_frame[t_a][parent_idx]
        par_b = masks_per_frame[t_b][parent_idx]
        if int(par_a.sum()) < _MIN_VISIBLE_AREA_PX or int(par_b.sum()) < _MIN_VISIBLE_AREA_PX:
            continue
        c_a = _mask_centroid(trk_frames[t_a])
        c_b = _mask_centroid(trk_frames[t_b])
        p_a = _mask_centroid(par_a)
        p_b = _mask_centroid(par_b)
        if c_a is None or c_b is None or p_a is None or p_b is None:
            continue
        valid_pairs += 1
        dcx, dcy = c_b[0] - c_a[0], c_b[1] - c_a[1]
        dpx, dpy = p_b[0] - p_a[0], p_b[1] - p_a[1]
        dc_norm = float(np.hypot(dcx, dcy))
        dp_norm = float(np.hypot(dpx, dpy))
        if dp_norm >= 1.5:
            parent_moved = True
        if dc_norm >= 1.5:
            cand_moved = True
        rel_err = float(np.hypot(dcx - dpx, dcy - dpy))
        if dp_norm >= 1.5:
            # A stationary candidate cannot be co-moving with a moving parent.
            if dc_norm < max(1.0, 0.35 * dp_norm):
                continue
            step_tol = max(3.0, 0.35 * max(dp_norm, dc_norm))
            dir_ok = ((dcx * dpx + dcy * dpy) / (dc_norm * dp_norm)) >= 0.70
            if rel_err <= step_tol and dir_ok:
                aligned_pairs += 1
        elif dc_norm < 2.0 and rel_err <= 2.5:
            aligned_pairs += 1

    co_moving = valid_pairs > 0 and (aligned_pairs / valid_pairs) >= 0.75
    if parent_moved and not cand_moved:
        co_moving = False
    return co_moving, parent_moved, cand_moved


def _parent_vacated_region(
    first_mask: np.ndarray,
    prev_parent: np.ndarray,
    curr_parent: np.ndarray,
) -> bool:
    if int(curr_parent.sum()) < _MIN_VISIBLE_AREA_PX:
        return True
    if compute_crop_occlusion_ratio(first_mask, curr_parent) < 0.45:
        return True
    c_prev = _mask_centroid(prev_parent)
    c_curr = _mask_centroid(curr_parent)
    if (
        c_prev is not None
        and c_curr is not None
        and float(np.hypot(c_curr[0] - c_prev[0], c_curr[1] - c_prev[1])) >= 1.5
    ):
        return True
    union = int((prev_parent | curr_parent).sum())
    return bool(union > 0 and (int((prev_parent & curr_parent).sum()) / union) < 0.85)


def _detect_revealed_interior(
    trk_frames: dict[int, np.ndarray],
    masks_per_frame: list[list[np.ndarray]],
) -> int | None:
    """Return occluder index if candidate first appeared where a moved instance previously sat."""
    first_t = min(trk_frames)
    if first_t <= 0 or not masks_per_frame[first_t]:
        return None
    first_mask = trk_frames[first_t]
    first_area = int(first_mask.sum())
    if first_area < _MIN_VISIBLE_AREA_PX:
        return None

    best_overlap = 0.0
    best_parent: int | None = None
    for j in range(len(masks_per_frame[first_t])):
        parent_best_overlap = 0.0
        parent_best_t = -1
        for prev_t in range(first_t):
            overlap = int((first_mask & masks_per_frame[prev_t][j]).sum()) / first_area
            if overlap > parent_best_overlap:
                parent_best_overlap = overlap
                parent_best_t = prev_t
        if parent_best_overlap < 0.40 or parent_best_t < 0:
            continue
        if not _parent_vacated_region(
            first_mask, masks_per_frame[parent_best_t][j], masks_per_frame[first_t][j]
        ):
            continue
        if parent_best_overlap > best_overlap:
            best_overlap = parent_best_overlap
            best_parent = j
    return best_parent


def _evaluate_residual_candidate(
    candidate_id: str,
    trk: dict[str, Any],
    masks_per_frame: list[list[np.ndarray]],
    frame_indices: list[int],
    existing_ids: list[str],
) -> CandidateTrackEvidence | None:
    trk_frames: dict[int, np.ndarray] = trk["frames"]
    vis_ts = sorted(trk_frames)
    contact_ratio, adj_parent_idx, area_ratio = _compute_contact_and_parent(
        trk_frames, masks_per_frame
    )
    co_moving, parent_moved, cand_moved = _check_co_moving_with_parent(
        trk_frames, masks_per_frame, adj_parent_idx
    )
    reveal_parent_idx = _detect_revealed_interior(trk_frames, masks_per_frame)
    # Trailing-edge SAM2 lag behind a moving parent is a co-moving sliver, not a revealed object.
    if (
        reveal_parent_idx is not None
        and reveal_parent_idx == adj_parent_idx
        and parent_moved
        and cand_moved
        and co_moving
        and contact_ratio >= 0.45
        and area_ratio < 0.12
    ):
        reveal_parent_idx = None

    if not trk["meets_size"] and reveal_parent_idx is None:
        return None

    is_revealed = reveal_parent_idx is not None
    parent_idx = reveal_parent_idx if is_revealed else adj_parent_idx
    parent_entity_id = (
        existing_ids[parent_idx]
        if parent_idx is not None and 0 <= parent_idx < len(existing_ids)
        else None
    )
    vis_count = len(vis_ts)
    if vis_count < 2:
        confirmed = False
        provenance = (
            InstanceProvenance.REVEALED if is_revealed else InstanceProvenance.RESIDUAL_CANDIDATE
        )
        reason = "single_frame_unconfirmed"
    elif is_revealed:
        confirmed = True
        provenance = InstanceProvenance.REVEALED
        reason = "revealed_from_occluder"
    elif contact_ratio >= 0.45 and co_moving and area_ratio < 0.12:
        confirmed = False
        provenance = InstanceProvenance.RESIDUAL_CANDIDATE
        reason = "co_moving_border_sliver"
    else:
        confirmed = True
        provenance = InstanceProvenance.RESIDUAL_CANDIDATE
        reason = "persistent_residual_foreground"

    return CandidateTrackEvidence(
        candidate_id=candidate_id,
        provenance=provenance,
        first_frame=frame_indices[vis_ts[0]],
        last_frame=frame_indices[vis_ts[-1]],
        visible_frame_count=vis_count,
        max_area_px=int(trk["max_area"]),
        boundary_contact_ratio=min(1.0, max(0.0, contact_ratio)),
        parent_entity_id=parent_entity_id,
        confirmed=confirmed,
        reason=reason,
    )


def admit_residual_candidates(
    fg_alphas: list[np.ndarray],
    masks_per_frame: list[list[np.ndarray]],
    *,
    frame_indices: list[int] | None = None,
    existing_instance_ids: list[str] | None = None,
    min_area_px: int | None = None,
    min_fg_fraction: float = 0.015,
    max_new_instances: int | None = None,
) -> tuple[list[list[np.ndarray]], list[InstanceProvenance], list[CandidateTrackEvidence]]:
    """Evaluate residual foreground candidates and admit confirmed new instances without silent cap bias."""
    n_frames = len(fg_alphas)
    if n_frames == 0 or (max_new_instances is not None and max_new_instances <= 0):
        return [], [], []
    height, width = fg_alphas[0].shape[:2]
    resolved_indices = frame_indices if frame_indices is not None else list(range(n_frames))
    n_existing = len(masks_per_frame[0]) if masks_per_frame else 0
    resolved_ids = (
        existing_instance_ids
        if existing_instance_ids is not None
        else [f"entity_{i}" for i in range(n_existing)]
    )

    tracks = _link_residual_tracks(fg_alphas, masks_per_frame, min_area_px, min_fg_fraction)
    admitted: list[tuple[dict[str, Any], CandidateTrackEvidence]] = []
    unconfirmed: list[CandidateTrackEvidence] = []
    cand_seq = 0
    for trk in tracks:
        evidence = _evaluate_residual_candidate(
            f"cand_{cand_seq}", trk, masks_per_frame, resolved_indices, resolved_ids
        )
        if evidence is None:
            continue
        cand_seq += 1
        if evidence.confirmed:
            admitted.append((trk, evidence))
        else:
            unconfirmed.append(evidence)

    # Order primarily by cumulative area and temporal persistence (never let tiny slivers jump ahead of large objects).
    admitted.sort(
        key=lambda item: (
            int(item[0]["area_sum"]),
            item[1].visible_frame_count,
            int(item[1].provenance == InstanceProvenance.REVEALED),
        ),
        reverse=True,
    )

    confirmed_tracks: list[list[np.ndarray]] = []
    confirmed_provenances: list[InstanceProvenance] = []
    for idx, (trk, evidence) in enumerate(admitted):
        if max_new_instances is None or idx < max_new_instances:
            per_frame = [
                trk["frames"].get(t, np.zeros((height, width), dtype=bool)) for t in range(n_frames)
            ]
            confirmed_tracks.append(per_frame)
            confirmed_provenances.append(evidence.provenance)
        else:
            unconfirmed.append(
                evidence.model_copy(update={"confirmed": False, "reason": "max_instances_cap"})
            )
    return confirmed_tracks, confirmed_provenances, unconfirmed


def discover_residual_foreground(
    fg_alphas: list[np.ndarray],
    masks_per_frame: list[list[np.ndarray]],
    *,
    min_area_px: int | None = None,
    min_fg_fraction: float = 0.015,
    max_new_instances: int | None = None,
) -> list[list[np.ndarray]]:
    """Promote confirmed persistent or revealed residual foreground into new instance tracks."""
    confirmed_tracks, _, _ = admit_residual_candidates(
        fg_alphas,
        masks_per_frame,
        min_area_px=min_area_px,
        min_fg_fraction=min_fg_fraction,
        max_new_instances=max_new_instances,
    )
    return confirmed_tracks


def _mask_components(
    mask: np.ndarray, min_px: int = _MIN_VISIBLE_AREA_PX
) -> list[tuple[np.ndarray, int, tuple[float, float]]]:
    m_bool = np.asarray(mask, dtype=bool)
    if int(m_bool.sum()) < min_px:
        return []
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        m_bool.astype(np.uint8), connectivity=8
    )
    comps: list[tuple[np.ndarray, int, tuple[float, float]]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_px:
            comps.append(
                (labels == lbl, area, (float(centroids[lbl][0]), float(centroids[lbl][1])))
            )
    comps.sort(key=lambda item: item[1], reverse=True)
    return comps


def _component_boundary_gap(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Minimum Euclidean pixel distance between two disjoint binary masks."""
    if not mask_a.any() or not mask_b.any():
        return 0.0
    dist_map = np.asarray(distance_transform_edt(~mask_a), dtype=np.float64)
    return float(dist_map[mask_b].min())


def _is_well_separated_two_cc(
    comps: list[tuple[np.ndarray, int, tuple[float, float]]],
    ref_area: float,
    equiv_d: float,
    min_area_ratio: float,
    min_gap_ratio: float,
) -> bool:
    if len(comps) < 2:
        return False
    a0, a1 = comps[0][1], comps[1][1]
    if a0 < min_area_ratio * ref_area or a1 < min_area_ratio * ref_area:
        return False
    (x0, y0), (x1, y1) = comps[0][2], comps[1][2]
    centroid_gap = float(np.hypot(x0 - x1, y0 - y1))
    if centroid_gap < min_gap_ratio * equiv_d:
        return False
    boundary_gap = _component_boundary_gap(comps[0][0], comps[1][0])
    return boundary_gap >= max(4.0, 0.12 * equiv_d)


def _assign_split_children(
    instance_masks: list[np.ndarray],
    comps_by_t: list[list[tuple[np.ndarray, int, tuple[float, float]]]],
    split_pos: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    height, width = instance_masks[0].shape[:2]
    primary: list[np.ndarray] = [
        instance_masks[t].copy() if t < split_pos else np.zeros((height, width), dtype=bool)
        for t in range(len(instance_masks))
    ]
    child: list[np.ndarray] = [
        np.zeros((height, width), dtype=bool) for _ in range(len(instance_masks))
    ]
    prev_centers = [comps_by_t[split_pos][0][2], comps_by_t[split_pos][1][2]]
    primary[split_pos] = comps_by_t[split_pos][0][0]
    child[split_pos] = comps_by_t[split_pos][1][0]

    for t in range(split_pos + 1, len(instance_masks)):
        cands = comps_by_t[t][:2]
        if not cands:
            continue
        cost = np.zeros((2, len(cands)), dtype=float)
        for ri, (px, py) in enumerate(prev_centers):
            for ci, (_, _, (cx, cy)) in enumerate(cands):
                cost[ri, ci] = float(np.hypot(px - cx, py - cy))
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols, strict=True):
            if r == 0:
                primary[t] = cands[c][0]
            else:
                child[t] = cands[c][0]
            prev_centers[r] = cands[c][2]
    return primary, child


def detect_topological_split_for_instance(
    instance_masks: list[np.ndarray],
    frame_indices: list[int],
    *,
    min_area_ratio: float = 0.18,
    min_gap_ratio: float = 0.35,
    min_sustained_frames: int = 2,
) -> tuple[int, list[np.ndarray], list[np.ndarray]] | None:
    """Detect a sustained 1-CC -> 2-CC split without re-merging and split into parent/child."""
    n_frames = len(instance_masks)
    if n_frames < min_sustained_frames + 1:
        return None
    comps_by_t = [_mask_components(m) for m in instance_masks]
    single_areas: list[int] = []
    saw_prior_multi = False

    for t in range(n_frames):
        comps = comps_by_t[t]
        if len(comps) == 1 or (len(comps) >= 2 and comps[1][1] < 0.10 * comps[0][1]):
            single_areas.append(comps[0][1])
            continue
        if len(comps) < 2:
            continue
        if not single_areas or saw_prior_multi:
            saw_prior_multi = True
            continue
        ref_area = float(np.median(single_areas))
        equiv_d = 2.0 * float(np.sqrt(ref_area / np.pi))
        if not _is_well_separated_two_cc(comps, ref_area, equiv_d, min_area_ratio, min_gap_ratio):
            continue
        sustained = 0
        for k in range(t, n_frames):
            if _is_well_separated_two_cc(
                comps_by_t[k], ref_area, equiv_d, min_area_ratio, min_gap_ratio
            ):
                sustained += 1
            else:
                break
        remerged = any(
            len(comps_by_t[k]) == 1 and comps_by_t[k][0][1] >= 0.70 * ref_area
            for k in range(t + 1, n_frames)
        )
        if sustained >= min_sustained_frames and not remerged:
            primary, child = _assign_split_children(instance_masks, comps_by_t, t)
            return frame_indices[t], primary, child
    return None


def _is_occlusion_cut_bridge(
    comp_a: np.ndarray,
    comp_b: np.ndarray,
    other_union: np.ndarray,
) -> bool:
    """Return True if another tracked object covers the gap separating comp_a and comp_b."""
    if not other_union.any() or not comp_a.any() or not comp_b.any():
        return False
    ys_b, xs_b = np.nonzero(comp_b)
    # Find closest pair of pixels between comp_a and comp_b via distance transform.
    dist_map, nearest_idx = cast(
        tuple[np.ndarray, np.ndarray],
        distance_transform_edt(~comp_a, return_distances=True, return_indices=True),
    )
    b_dists = dist_map[ys_b, xs_b]
    best_b = int(np.argmin(b_dists))
    yb, xb = int(ys_b[best_b]), int(xs_b[best_b])
    ya = int(nearest_idx[0, yb, xb])
    xa = int(nearest_idx[1, yb, xb])
    n_samples = max(4, round(float(np.hypot(xb - xa, yb - ya))) + 1)
    xs = np.round(np.linspace(xa, xb, n_samples)).astype(int)
    ys = np.round(np.linspace(ya, yb, n_samples)).astype(int)
    gap_mask = (~comp_a[ys, xs]) & (~comp_b[ys, xs])
    if not bool(gap_mask.any()):
        return False
    # Check 1-px dilated occluder coverage along the interior gap bridge.
    dilated_other = cv2.dilate(other_union.astype(np.uint8), _KERNEL_3X3, iterations=1) > 0
    covered = float(dilated_other[ys[gap_mask], xs[gap_mask]].mean())
    return covered >= 0.40


def _child_overlaps_existing_instance(
    child_masks: list[np.ndarray],
    other_seqs: list[list[np.ndarray]],
) -> bool:
    """Return True if a candidate split child duplicates an already-tracked sibling instance."""
    active_ts = [t for t, m in enumerate(child_masks) if int(m.sum()) >= _MIN_VISIBLE_AREA_PX]
    if not active_ts:
        return True
    for sibling in other_seqs:
        ious: list[float] = []
        conts: list[float] = []
        for t in active_ts:
            cm = child_masks[t]
            sm = sibling[t]
            s_area = int(sm.sum())
            if s_area < _MIN_VISIBLE_AREA_PX:
                continue
            inter = int((cm & sm).sum())
            c_area = int(cm.sum())
            union = int((cm | sm).sum())
            ious.append(inter / union if union > 0 else 0.0)
            conts.append(inter / min(c_area, s_area))
        if ious and (float(np.mean(ious)) >= 0.40 or float(np.mean(conts)) >= 0.50):
            return True
    return False


def detect_topological_splits(
    instance_ids: list[str],
    labels_by_instance: dict[str, str],
    masks_per_frame: list[list[np.ndarray]],
    frame_indices: list[int],
) -> tuple[list[str], dict[str, str], list[list[np.ndarray]], dict[str, str], int | None]:
    """Run occlusion-aware, cross-instance-deduplicated 2-CC split detection across instances."""
    n_frames = len(masks_per_frame)
    out_ids = list(instance_ids)
    out_labels = dict(labels_by_instance)
    out_masks = [list(frame_masks) for frame_masks in masks_per_frame]
    split_parent: dict[str, str] = {}
    earliest_split: int | None = None

    for idx, parent_id in enumerate(list(instance_ids)):
        inst_seq = [out_masks[t][idx] for t in range(n_frames)]
        res = detect_topological_split_for_instance(inst_seq, frame_indices)
        if res is None:
            continue
        split_frame, primary_masks, child_masks = res
        split_pos = frame_indices.index(split_frame)
        sibling_indices = [j for j in range(len(out_ids)) if j != idx]
        if sibling_indices:
            other_at_split = np.logical_or.reduce(
                [out_masks[split_pos][j] for j in sibling_indices]
            )
            if _is_occlusion_cut_bridge(
                primary_masks[split_pos], child_masks[split_pos], other_at_split
            ):
                continue
            other_seqs = [[out_masks[t][j] for t in range(n_frames)] for j in sibling_indices]
            if _child_overlaps_existing_instance(child_masks, other_seqs):
                continue
        for t in range(n_frames):
            out_masks[t][idx] = primary_masks[t]
            out_masks[t].append(child_masks[t])
        child_id = f"{parent_id}_split_1"
        out_ids.append(child_id)
        out_labels[child_id] = f"{out_labels.get(parent_id, 'object')} part"
        split_parent[child_id] = parent_id
        earliest_split = split_frame if earliest_split is None else min(earliest_split, split_frame)

    return out_ids, out_labels, out_masks, split_parent, earliest_split


def _build_prompt_points(
    idx: int,
    boxes_px: list[tuple[float, float, float, float]],
    fg_alpha: np.ndarray,
) -> tuple[list[list[float]], list[int]]:
    box = boxes_px[idx]
    centers = [((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5) for b in boxes_px]
    pos_pt = [centers[idx][0], centers[idx][1]]
    xi0, yi0, xi1, yi1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    sub_fg = fg_alpha[yi0:yi1, xi0:xi1]
    if sub_fg.any():
        ys, xs = np.nonzero(sub_fg)
        pos_pt = [float(xi0 + np.median(xs)), float(yi0 + np.median(ys))]
    pts = [pos_pt]
    pt_labels = [1]
    for j, other_box in enumerate(boxes_px):
        if j == idx:
            continue
        # Do not place negative repulsion points on heavily overlapping candidate boxes
        # so ghost duplicates are preserved for pre-exclusive deduplication instead of split.
        if _box_iou(box, other_box) >= 0.35 or _box_containment(box, other_box) >= 0.60:
            continue
        ox, oy = centers[j]
        if not (box[0] <= ox <= box[2] and box[1] <= oy <= box[3]):
            pts.append([ox, oy])
            pt_labels.append(0)
        else:
            oxi0, oyi0, oxi1, oyi1 = (
                int(other_box[0]),
                int(other_box[1]),
                int(other_box[2]),
                int(other_box[3]),
            )
            osub = fg_alpha[oyi0:oyi1, oxi0:oxi1]
            if osub.any():
                oys, oxs = np.nonzero(osub)
                pts.append([float(oxi0 + np.median(oxs)), float(oyi0 + np.median(oys))])
                pt_labels.append(0)
    return pts, pt_labels


def _flow_magnitude(prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> float:
    prev_gray = cv2.cvtColor((prev_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    curr_gray = cv2.cvtColor((curr_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        np.zeros((*prev_gray.shape, 2), dtype=np.float32),
        0.5,
        2,
        11,
        2,
        5,
        1.1,
        0,
    )
    return float(np.mean(np.linalg.norm(flow, axis=-1)))


@dataclass
class GroundedSam2Tracker:
    """VLM + GroundingDINO + SAM 2.1 Large multi-instance mask tracker."""

    device: str = "cuda:0"
    sam2_model_id: str = "facebook/sam2.1-hiera-large"
    gdino_model_id: str = "IDEA-Research/grounding-dino-base"
    vlm_config: VlmConfig | None = None
    crop_out_dir: Path | None = None
    mask_out_dir: Path | None = None
    max_instances: int | None = None
    use_video_model: bool = True
    _sam2_model: Any = field(default=None, init=False, repr=False)
    _sam2_proc: Any = field(default=None, init=False, repr=False)
    _sam2_video_model: Any = field(default=None, init=False, repr=False)
    _sam2_video_proc: Any = field(default=None, init=False, repr=False)
    _sam2_video_unavailable: bool = field(default=False, init=False, repr=False)
    _gdino_model: Any = field(default=None, init=False, repr=False)
    _gdino_proc: Any = field(default=None, init=False, repr=False)

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="grounded_sam2",
            slot="mask_tracker",
            provides_instance_id=True,
            handles_occlusion=True,
        )

    def _load_sam2(self) -> tuple[Any, Any]:
        if self._sam2_model is None:
            import torch
            from transformers import Sam2Model, Sam2Processor

            dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
            proc_cls = cast(Any, Sam2Processor)
            model_cls = cast(Any, Sam2Model)
            self._sam2_proc = proc_cls.from_pretrained(self.sam2_model_id)
            self._sam2_model = model_cls.from_pretrained(self.sam2_model_id, torch_dtype=dtype).to(
                self.device
            )
            self._sam2_model.eval()
        return self._sam2_model, self._sam2_proc

    def _load_sam2_video(self) -> tuple[Any, Any] | None:
        if not self.use_video_model or self._sam2_video_unavailable:
            return None
        if self._sam2_video_model is None:
            try:
                import torch
                from transformers import Sam2VideoModel, Sam2VideoProcessor

                dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
                proc_cls = cast(Any, Sam2VideoProcessor)
                model_cls = cast(Any, Sam2VideoModel)
                self._sam2_video_proc = proc_cls.from_pretrained(self.sam2_model_id)
                self._sam2_video_model = model_cls.from_pretrained(
                    self.sam2_model_id, torch_dtype=dtype
                ).to(self.device)
                self._sam2_video_model.eval()
            except (ImportError, AttributeError, OSError, RuntimeError, ValueError):
                self._sam2_video_unavailable = True
                return None
        return self._sam2_video_model, self._sam2_video_proc

    def _load_gdino(self) -> tuple[Any, Any]:
        if self._gdino_model is None:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            self._gdino_proc = AutoProcessor.from_pretrained(self.gdino_model_id)
            self._gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.gdino_model_id
            ).to(self.device)
            self._gdino_model.eval()
        return self._gdino_model, self._gdino_proc

    def _discover_objects_vlm(
        self, sampled_paths: list[Path], width: int, height: int
    ) -> list[dict[str, Any]]:
        """Query VLM on 3 evenly spaced visible prefix frames to discover separable objects."""
        if self.vlm_config is None:
            return []
        pick = sorted({0, len(sampled_paths) // 2, len(sampled_paths) - 1})
        shown = [sampled_paths[idx] for idx in pick]
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"There are {len(shown)} ordered frames (positions 0..{len(shown) - 1}).\n"
                    f"{_DISCOVERY_PROMPT}"
                ),
            }
        ]
        content.extend(
            {"type": "image_url", "image_url": {"url": _encode_rgb_on_white(path)}}
            for path in shown
        )
        client = OpenAI(
            base_url=self.vlm_config.base_url,
            api_key=self.vlm_config.api_key,
            timeout=self.vlm_config.timeout_s,
        )
        resp = cast(Any, client).chat.completions.create(
            model=self.vlm_config.model,
            messages=[{"role": "user", "content": content}],
            temperature=0.0,
            max_tokens=1024,
        )
        payload = _parse_json_object(str(resp.choices[0].message.content or ""))
        discovered: list[dict[str, Any]] = []
        raw_objects = payload.get("objects", [])
        if self.max_instances is not None:
            raw_objects = raw_objects[: self.max_instances]
        for item in raw_objects:
            label = str(item.get("label", "")).strip()
            bbox = item.get("bbox_norm")
            if not label or not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = (float(v) for v in bbox)
            px_box = _clamp_box((x0 * width, y0 * height, x1 * width, y1 * height), width, height)
            pos = int(item.get("best_frame_pos", 0))
            pos = max(0, min(len(pick) - 1, pos))
            discovered.append(
                {
                    "label": label,
                    "sampled_pos": pick[pos],
                    "box_px": px_box,
                    "confidence": float(item.get("confidence", 0.5)),
                }
            )
        return discovered

    def _detect_gdino(
        self,
        rgb_pil: Image.Image,
        labels: list[str],
        fg_alpha: np.ndarray,
        threshold: float = 0.22,
    ) -> list[tuple[str, tuple[float, float, float, float], float]]:
        if not labels:
            return []
        import torch

        model, proc = self._load_gdino()
        text_prompt = ". ".join(lbl.strip().lower() for lbl in labels) + "."
        inputs = proc(images=rgb_pil, text=text_prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = model(**inputs)
        results = proc.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=threshold,
            text_threshold=threshold,
            target_sizes=[rgb_pil.size[::-1]],
        )[0]
        height, width = fg_alpha.shape
        detections: list[tuple[str, tuple[float, float, float, float], float]] = []
        boxes = results["boxes"].detach().cpu().tolist()
        scores = results["scores"].detach().cpu().tolist()
        text_labels = results.get("text_labels", results.get("labels", []))
        fg_total = max(1, int(fg_alpha.sum()))
        for raw_box, score, text_lbl in zip(boxes, scores, text_labels, strict=False):
            rx0, ry0, rx1, ry1 = raw_box
            box = _clamp_box((float(rx0), float(ry0), float(rx1), float(ry1)), width, height)
            xi0, yi0, xi1, yi1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            box_fg = fg_alpha[yi0:yi1, xi0:xi1]
            if box_fg.size == 0 or float(box_fg.mean()) < 0.05:
                continue
            if len(labels) >= 2 and float(box_fg.sum()) / fg_total > 0.92:
                continue
            detections.append((str(text_lbl).strip() or labels[0], box, float(score)))
        detections.sort(key=lambda item: item[2], reverse=True)
        return detections

    def _segment_scores_with_sam2(
        self,
        rgb_pil: Image.Image,
        boxes_px: list[tuple[float, float, float, float]],
        fg_alpha: np.ndarray,
    ) -> list[np.ndarray]:
        """Segment each instance box with framewise SAM 2.1 Large, returning raw score maps."""
        import torch

        if not boxes_px:
            return []
        model, proc = self._load_sam2()
        height, width = fg_alpha.shape
        score_maps: list[np.ndarray] = []

        for idx, box in enumerate(boxes_px):
            pts, pt_labels = _build_prompt_points(idx, boxes_px, fg_alpha)
            inputs = proc(
                images=rgb_pil,
                input_boxes=[[[box[0], box[1], box[2], box[3]]]],
                input_points=[[pts]],
                input_labels=[[pt_labels]],
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                outputs = model(**inputs, multimask_output=True)
            masks = proc.post_process_masks(
                outputs.pred_masks.detach().float().cpu(),
                inputs["original_sizes"].detach().cpu(),
                binarize=False,
            )[0]
            iou_scores = outputs.iou_scores.detach().float().cpu().numpy().reshape(-1)
            best_k = int(np.argmax(iou_scores))
            logits = masks[0, best_k].float().numpy()
            if logits.shape != (height, width):
                logits = cv2.resize(logits, (width, height), interpolation=cv2.INTER_LINEAR)
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            score_maps.append(np.where((prob >= 0.45) & fg_alpha, prob, 0.0).astype(np.float32))
        return score_maps

    @staticmethod
    def _video_output_to_score_map(
        out: Any, proc: Any, fg_alpha: np.ndarray, width: int, height: int
    ) -> np.ndarray:
        obj_logits = getattr(out, "object_score_logits", None)
        if (
            obj_logits is not None
            and float(obj_logits.detach().float().cpu().reshape(-1)[0]) < -2.0
        ):
            return np.zeros((height, width), dtype=np.float32)
        pred_masks = getattr(out, "pred_masks", None)
        if pred_masks is None:
            return np.zeros((height, width), dtype=np.float32)
        pm = pred_masks.detach().float().cpu()
        if pm.ndim == 3:
            pm = pm.unsqueeze(1)
        up = proc.post_process_masks([pm], [(height, width)], binarize=False)[0]
        logits = up[0, 0].float().numpy()
        if logits.shape != (height, width):
            logits = cv2.resize(logits, (width, height), interpolation=cv2.INTER_LINEAR)
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        return np.where((prob >= 0.45) & fg_alpha, prob, 0.0).astype(np.float32)

    def _propagate_scores_video(
        self,
        seeds: list[dict[str, Any]],
        rgb_pils: list[Image.Image],
        fg_alphas: list[np.ndarray],
        width: int,
        height: int,
    ) -> list[list[np.ndarray]] | None:
        """Bidirectional dense video propagation via native Sam2VideoModel."""
        loaded = self._load_sam2_video()
        if loaded is None:
            return None
        import torch

        model, proc = loaded
        n_frames = len(rgb_pils)
        n_inst = len(seeds)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        try:
            session = proc.init_video_session(
                video=rgb_pils,
                inference_device=self.device,
                max_vision_features_cache_size=n_frames,
                dtype=dtype,
            )
            scores: list[list[np.ndarray]] = [
                [np.zeros((height, width), dtype=np.float32) for _ in range(n_inst)]
                for _ in range(n_frames)
            ]
            for i, seed in enumerate(seeds):
                cond_t = max(0, min(n_frames - 1, int(seed["sampled_pos"])))
                session.reset_tracking_data()
                sibling_boxes = [
                    s["box_px"]
                    for k, s in enumerate(seeds)
                    if k == i or int(s["sampled_pos"]) == cond_t
                ]
                self_pos = next(
                    pos
                    for pos, k in enumerate(
                        [
                            k
                            for k, s in enumerate(seeds)
                            if k == i or int(s["sampled_pos"]) == cond_t
                        ]
                    )
                    if k == i
                )
                pts, pt_labels = _build_prompt_points(self_pos, sibling_boxes, fg_alphas[cond_t])
                box = seed["box_px"]
                proc.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=cond_t,
                    obj_ids=i + 1,
                    input_boxes=[[[box[0], box[1], box[2], box[3]]]],
                    input_points=[[pts]],
                    input_labels=[[pt_labels]],
                )
                with torch.no_grad():
                    cond_out = model(inference_session=session, frame_idx=cond_t)
                    scores[cond_t][i] = self._video_output_to_score_map(
                        cond_out, proc, fg_alphas[cond_t], width, height
                    )
                    if cond_t < n_frames - 1:
                        for out in model.propagate_in_video_iterator(
                            session, start_frame_idx=cond_t, reverse=False
                        ):
                            f_idx = int(out.frame_idx)
                            if f_idx != cond_t:
                                scores[f_idx][i] = self._video_output_to_score_map(
                                    out, proc, fg_alphas[f_idx], width, height
                                )
                    if cond_t > 0:
                        for out in model.propagate_in_video_iterator(
                            session, start_frame_idx=cond_t, reverse=True
                        ):
                            f_idx = int(out.frame_idx)
                            if f_idx != cond_t:
                                scores[f_idx][i] = self._video_output_to_score_map(
                                    out, proc, fg_alphas[f_idx], width, height
                                )
            return scores
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None

    def _refine_seeds(
        self,
        seeds: list[dict[str, Any]],
        rgb_pils: list[Image.Image],
        fg_alphas: list[np.ndarray],
    ) -> list[dict[str, Any]]:
        refined: list[dict[str, Any]] = []
        for seed in seeds:
            pos = int(seed["sampled_pos"])
            gdino_dets = self._detect_gdino(rgb_pils[pos], [seed["label"]], fg_alphas[pos])
            best_box = seed["box_px"]
            conf = float(seed.get("confidence", 0.5))
            if gdino_dets:
                scored = sorted(
                    gdino_dets,
                    key=lambda d: _box_iou(d[1], seed["box_px"]) * 0.6 + d[2] * 0.4,
                    reverse=True,
                )
                if _box_iou(scored[0][1], seed["box_px"]) > 0.15 or scored[0][2] > 0.35:
                    best_box = scored[0][1]
                    conf = max(conf, scored[0][2])
            if any(
                _box_iou(best_box, prev["box_px"]) > 0.72 and pos == prev["sampled_pos"]
                for prev in refined
            ):
                continue
            refined.append(
                {"label": seed["label"], "sampled_pos": pos, "box_px": best_box, "confidence": conf}
            )
        return refined[: self.max_instances]

    @staticmethod
    def _box_has_foreground(
        box: tuple[float, float, float, float], fg: np.ndarray, min_pixels: int = 25
    ) -> bool:
        xi0, yi0, xi1, yi1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        sub = fg[yi0:yi1, xi0:xi1]
        return sub.size > 0 and int(sub.sum()) >= min_pixels

    @staticmethod
    def _match_dets_to_boxes(
        seeds: list[dict[str, Any]],
        prev_boxes: list[tuple[float, float, float, float]],
        frame_dets: list[tuple[str, tuple[float, float, float, float], float]],
        width: int,
        height: int,
    ) -> list[tuple[float, float, float, float]]:
        out = list(prev_boxes)
        if not frame_dets:
            return out
        cost = np.zeros((len(seeds), len(frame_dets)), dtype=float)
        for i, seed in enumerate(seeds):
            for j, (det_lbl, det_box, det_score) in enumerate(frame_dets):
                iou = _box_iou(prev_boxes[i], det_box)
                lbl_match = (
                    seed["label"].lower() in det_lbl.lower()
                    or det_lbl.lower() in seed["label"].lower()
                )
                cost[i, j] = -(iou + (0.25 if lbl_match else 0.0) + 0.15 * det_score)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols, strict=True):
            if -cost[r, c] > 0.22:
                out[r] = _expand_box(frame_dets[c][1], width, height, ratio=0.04)
        return out

    def _build_bidirectional_boxes(
        self,
        seeds: list[dict[str, Any]],
        dets_by_frame: list[list[tuple[str, tuple[float, float, float, float], float]]],
        width: int,
        height: int,
    ) -> list[list[tuple[float, float, float, float]]]:
        n_inst = len(seeds)
        n_frames = len(dets_by_frame)
        prompt_boxes: list[list[tuple[float, float, float, float]]] = [
            [s["box_px"] for s in seeds] for _ in range(n_frames)
        ]
        for i, seed in enumerate(seeds):
            s_pos = max(0, min(n_frames - 1, int(seed["sampled_pos"])))
            prompt_boxes[s_pos][i] = seed["box_px"]
            for direction in (range(s_pos + 1, n_frames), range(s_pos - 1, -1, -1)):
                cur = seed["box_px"]
                for t in direction:
                    cand = [cur if k == i else prompt_boxes[t][k] for k in range(n_inst)]
                    cur = self._match_dets_to_boxes(seeds, cand, dets_by_frame[t], width, height)[i]
                    prompt_boxes[t][i] = cur
        return prompt_boxes

    def _propagate_scores_framewise(
        self,
        seeds: list[dict[str, Any]],
        rgb_pils: list[Image.Image],
        fg_alphas: list[np.ndarray],
        width: int,
        height: int,
    ) -> list[list[np.ndarray]]:
        """Fallback frame-by-frame SAM 2.1 propagation returning raw per-instance score maps."""
        n_inst = len(seeds)
        n_frames = len(rgb_pils)
        seed_labels = [s["label"] for s in seeds]
        dets_by_frame = [
            self._detect_gdino(rgb_pil, seed_labels, fg, threshold=0.20)
            for rgb_pil, fg in zip(rgb_pils, fg_alphas, strict=True)
        ]
        prompt_boxes = self._build_bidirectional_boxes(seeds, dets_by_frame, width, height)
        anchor_t = int(np.median([int(s["sampled_pos"]) for s in seeds])) if seeds else 0
        order = list(range(anchor_t, n_frames)) + list(range(anchor_t - 1, -1, -1))
        scores_per_frame: list[list[np.ndarray]] = [
            [np.zeros((height, width), dtype=np.float32) for _ in range(n_inst)]
            for _ in range(n_frames)
        ]
        prev_masks_boxes = {i: seeds[i]["box_px"] for i in range(n_inst)}
        for t in order:
            fg = fg_alphas[t]
            frame_boxes = list(prompt_boxes[t])
            for i, seed in enumerate(seeds):
                if t == seed["sampled_pos"]:
                    frame_boxes[i] = seed["box_px"]
                elif (
                    t != anchor_t
                    and _box_iou(frame_boxes[i], prev_masks_boxes[i]) < 0.12
                    and self._box_has_foreground(prev_masks_boxes[i], fg)
                ):
                    frame_boxes[i] = prev_masks_boxes[i]
            active_ids = [
                i
                for i in range(n_inst)
                if t == seeds[i]["sampled_pos"] or self._box_has_foreground(frame_boxes[i], fg)
            ]
            if not active_ids:
                continue
            seg_scores = self._segment_scores_with_sam2(
                rgb_pils[t], [frame_boxes[i] for i in active_ids], fg
            )
            for idx_pos, i in enumerate(active_ids):
                score_map = seg_scores[idx_pos]
                scores_per_frame[t][i] = score_map
                mbox = _mask_to_box(score_map > 0.0)
                if mbox is not None:
                    prev_masks_boxes[i] = _expand_box(mbox, width, height, ratio=0.06)
        return scores_per_frame

    def _propagate_masks(
        self,
        seeds: list[dict[str, Any]],
        rgb_pils: list[Image.Image],
        fg_alphas: list[np.ndarray],
        width: int,
        height: int,
    ) -> tuple[list[dict[str, Any]], list[list[np.ndarray]]]:
        """Propagate raw scores (video preferred, framewise fallback), deduplicate, then assign."""
        raw_scores = self._propagate_scores_video(seeds, rgb_pils, fg_alphas, width, height)
        if raw_scores is None:
            raw_scores = self._propagate_scores_framewise(seeds, rgb_pils, fg_alphas, width, height)
        dedup_seeds, dedup_scores = deduplicate_ghost_tracks(seeds, raw_scores)
        masks_per_frame = [
            _resolve_exclusive_masks(dedup_scores[t], fg_alphas[t]) for t in range(len(rgb_pils))
        ]
        return dedup_seeds, masks_per_frame

    def _compute_motion_stats(
        self,
        visible: list[Path],
        indices: list[int],
        instance_ids: list[str],
        centroids_by_inst: dict[str, list[tuple[float, float]]],
        areas_by_inst: dict[str, list[float]],
        diag_px: float,
    ) -> tuple[list[float], list[float], int | None, list[tuple[str, str]]]:
        mean_flow: list[float] = []
        proximities: list[float] = []
        total_areas: list[float] = []
        prev_rgb: np.ndarray | None = None
        for t, frame_idx in enumerate(indices):
            rgb = load_rgba_frame(visible[frame_idx], target_size=(160, 120))[..., :3]
            mean_flow.append(0.0 if prev_rgb is None else _flow_magnitude(prev_rgb, rgb))
            prev_rgb = rgb
            vis_centers = [
                centroids_by_inst[eid][t]
                for eid in instance_ids
                if areas_by_inst[eid][t] >= _MIN_VISIBLE_AREA_PX
            ]
            total_areas.append(sum(areas_by_inst[eid][t] for eid in instance_ids))
            if len(vis_centers) >= 2:
                proximities.append(
                    min(
                        float(
                            np.hypot(
                                vis_centers[a][0] - vis_centers[b][0],
                                vis_centers[a][1] - vis_centers[b][1],
                            )
                        )
                        for a in range(len(vis_centers))
                        for b in range(a + 1, len(vis_centers))
                    )
                )
            else:
                proximities.append(diag_px)

        comp_peak: int | None = None
        if total_areas and max(total_areas) > 0:
            min_idx = int(np.argmin(total_areas))
            if (max(total_areas) - total_areas[min_idx]) / max(1.0, max(total_areas)) >= 0.08:
                comp_peak = indices[min_idx]
        occ_pairs: list[tuple[str, str]] = []
        for eid in instance_ids:
            vals = areas_by_inst[eid]
            max_a = max(vals) if vals else 0.0
            if max_a > 0 and min(vals) / max_a < 0.15 and len(instance_ids) >= 2:
                other = next((oid for oid in instance_ids if oid != eid), None)
                if other is not None:
                    occ_pairs.append((other, eid))
        return mean_flow, proximities, comp_peak, occ_pairs

    @staticmethod
    def _load_sampled_frames(
        sampled_paths: list[Path],
    ) -> tuple[list[np.ndarray], list[Image.Image], list[np.ndarray]]:
        rgba_frames: list[np.ndarray] = []
        rgb_pils: list[Image.Image] = []
        fg_alphas: list[np.ndarray] = []
        for path in sampled_paths:
            with Image.open(path) as img:
                rgba = np.asarray(img.convert("RGBA"))
            rgba_frames.append(rgba)
            fg_alphas.append(rgba[..., 3] >= 100)
            bg = Image.new("RGB", (rgba.shape[1], rgba.shape[0]), (255, 255, 255))
            bg.paste(Image.fromarray(rgba, mode="RGBA"), mask=Image.fromarray(rgba[..., 3]))
            rgb_pils.append(bg)
        return rgba_frames, rgb_pils, fg_alphas

    def _export_masks_and_stats(
        self,
        instance_ids: list[str],
        indices: list[int],
        masks_per_frame: list[list[np.ndarray]],
        width: int,
        height: int,
    ) -> tuple[
        dict[str, list[tuple[float, float]]],
        dict[str, list[float]],
        dict[str, dict[int, Path]],
        dict[str, int],
    ]:
        centroids: dict[str, list[tuple[float, float]]] = {eid: [] for eid in instance_ids}
        areas: dict[str, list[float]] = {eid: [] for eid in instance_ids}
        mask_paths: dict[str, dict[int, Path]] = {eid: {} for eid in instance_ids}
        first_visible: dict[str, int] = {}

        for t, frame_idx in enumerate(indices):
            for i, eid in enumerate(instance_ids):
                m = np.asarray(masks_per_frame[t][i], dtype=bool)
                area = float(m.sum())
                if area < _MIN_VISIBLE_AREA_PX:
                    m = np.zeros((height, width), dtype=bool)
                    masks_per_frame[t][i] = m
                    area = 0.0
                areas[eid].append(area)
                if area >= _MIN_VISIBLE_AREA_PX:
                    if eid not in first_visible:
                        first_visible[eid] = frame_idx
                    ys, xs = np.nonzero(m)
                    centroids[eid].append((float(xs.mean()), float(ys.mean())))
                else:
                    prev = centroids[eid][-1] if centroids[eid] else (width * 0.5, height * 0.5)
                    centroids[eid].append(prev)
                if self.mask_out_dir is not None:
                    self.mask_out_dir.mkdir(parents=True, exist_ok=True)
                    mpath = self.mask_out_dir / f"{eid}_{frame_idx:05d}.png"
                    Image.fromarray((m.astype(np.uint8) * 255), mode="L").save(mpath)
                    mask_paths[eid][frame_idx] = mpath
        return centroids, areas, mask_paths, first_visible

    def _export_clean_crops(
        self,
        instance_ids: list[str],
        indices: list[int],
        rgba_frames: list[np.ndarray],
        masks_per_frame: list[list[np.ndarray]],
    ) -> tuple[dict[str, int], dict[str, float], dict[str, Path], dict[str, list[Path]]]:
        n_frames = len(indices)
        height, width = rgba_frames[0].shape[:2]
        best_frame_by_inst: dict[str, int] = {}
        occ_ratio_by_inst: dict[str, float] = {}
        cropped_rgba_paths: dict[str, Path] = {}
        multi_crop_paths: dict[str, list[Path]] = {}

        for i, eid in enumerate(instance_ids):
            inst_masks = [masks_per_frame[t][i] for t in range(n_frames)]
            other_masks: list[np.ndarray] = []
            for t in range(n_frames):
                others = [masks_per_frame[t][j] for j in range(len(instance_ids)) if j != i]
                other_masks.append(
                    np.logical_or.reduce(others)
                    if others
                    else np.zeros((height, width), dtype=bool)
                )
            best_t, best_occ, top_positions = select_best_crop_frame(
                inst_masks, other_masks, top_k=3
            )
            best_frame_by_inst[eid] = indices[best_t]
            occ_ratio_by_inst[eid] = best_occ
            if self.crop_out_dir is not None and top_positions:
                saved_paths: list[Path] = []
                for rank, pos in enumerate(top_positions):
                    crop_mask = trim_shared_border(inst_masks[pos], other_masks[pos], trim_px=2)
                    cpath = (
                        self.crop_out_dir / f"{eid}_crop.png"
                        if rank == 0
                        else self.crop_out_dir / f"{eid}_crop_f{indices[pos]:05d}.png"
                    )
                    saved = _save_isolated_crop(rgba_frames[pos], crop_mask, cpath)
                    if rank == 0:
                        cropped_rgba_paths[eid] = saved
                    saved_paths.append(saved)
                multi_crop_paths[eid] = saved_paths
        return best_frame_by_inst, occ_ratio_by_inst, cropped_rgba_paths, multi_crop_paths

    @staticmethod
    def _encode_som_candidate_frame(
        rgba: np.ndarray,
        existing_masks: list[np.ndarray],
        existing_ids: list[str],
        cand_mask: np.ndarray,
        cand_tag: str,
        max_side: int = 512,
    ) -> str:
        """Render a Set-of-Mark overlay highlighting existing entities and one numbered candidate."""
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        rgb = rgba[..., :3].astype(np.float32)
        if _has_real_background(rgba):
            comp = np.clip(rgb * alpha + (rgb * 0.42 + 18.0) * (1.0 - alpha), 0, 255).astype(
                np.uint8
            )
        else:
            comp = np.clip(rgb * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
        for idx, (emask, eid) in enumerate(zip(existing_masks, existing_ids, strict=True)):
            if not emask.any():
                continue
            color = (
                int((60 + 73 * idx) % 230),
                int((180 + 47 * idx) % 230),
                int((220 - 53 * idx) % 230),
            )
            contours, _ = cv2.findContours(
                emask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(comp, contours, -1, color, thickness=2)
            center = _mask_centroid(emask)
            if center is not None:
                cv2.putText(
                    comp,
                    eid,
                    (int(center[0]), int(center[1])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        if cand_mask.any():
            tint = comp.copy()
            tint[cand_mask] = (230, 40, 220)
            cv2.addWeighted(tint, 0.35, comp, 0.65, 0.0, comp)
            contours, _ = cv2.findContours(
                cand_mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(comp, contours, -1, (255, 0, 255), thickness=2)
            center = _mask_centroid(cand_mask)
            if center is not None:
                cv2.putText(
                    comp,
                    cand_tag,
                    (int(center[0]), int(center[1])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
        pil_img = Image.fromarray(comp, mode="RGB")
        pil_img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _adjudicate_candidates_som(
        self,
        rgba_frames: list[np.ndarray],
        masks_per_frame: list[list[np.ndarray]],
        existing_ids: list[str],
        existing_labels: dict[str, str],
        cand_tracks: list[list[np.ndarray]],
        indices: list[int],
    ) -> dict[str, dict[str, Any]]:
        """Batch-adjudicate residual candidates via Set-of-Mark VLM logical-ownership prompting."""
        if self.vlm_config is None or not cand_tracks:
            return {}
        existing_desc = ", ".join(
            f"{eid} ({existing_labels.get(eid, 'object')})" for eid in existing_ids
        )
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Existing tracked entities: {existing_desc}.\n"
                    f"Candidates shown in order: C0..C{len(cand_tracks) - 1}.\n"
                    f"{_SOM_ADJUDICATION_PROMPT}"
                ),
            }
        ]
        for ci, seq in enumerate(cand_tracks):
            best_t = max(range(len(seq)), key=lambda t: int(seq[t].sum()))
            tag = f"C{ci}"
            content.append(
                {
                    "type": "text",
                    "text": f"Candidate {tag} at frame {indices[best_t]}:",
                }
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": self._encode_som_candidate_frame(
                            rgba_frames[best_t],
                            masks_per_frame[best_t],
                            existing_ids,
                            seq[best_t],
                            tag,
                        )
                    },
                }
            )
        client = OpenAI(
            base_url=self.vlm_config.base_url,
            api_key=self.vlm_config.api_key,
            timeout=self.vlm_config.timeout_s,
        )
        try:
            resp = cast(Any, client).chat.completions.create(
                model=self.vlm_config.model,
                messages=[{"role": "user", "content": content}],
                temperature=0.0,
                max_tokens=1024,
            )
            payload = _parse_json_object(str(resp.choices[0].message.content or ""))
        except (ValueError, RuntimeError, OSError):
            return {}
        decisions: dict[str, dict[str, Any]] = {}
        for item in payload.get("decisions", []):
            if not isinstance(item, dict):
                continue
            cid = str(item.get("candidate_id", "")).strip()
            if cid:
                decisions[cid] = item
        return decisions

    def _resolve_residual_admissions(
        self,
        *,
        rgba_frames: list[np.ndarray],
        fg_alphas: list[np.ndarray],
        masks_per_frame: list[list[np.ndarray]],
        seeds: list[dict[str, Any]],
        indices: list[int],
        seeded_ids: list[str],
        provenance_by_instance: dict[str, InstanceProvenance],
        relations_by_instance: dict[str, TrackRelationSpec],
    ) -> list[CandidateTrackEvidence]:
        max_new = (
            max(0, self.max_instances - len(seeds)) if self.max_instances is not None else None
        )
        residual_tracks, residual_provenances, unconfirmed = admit_residual_candidates(
            fg_alphas,
            masks_per_frame,
            frame_indices=indices,
            existing_instance_ids=seeded_ids,
            max_new_instances=max_new,
        )
        seeded_labels = {seeded_ids[i]: seeds[i]["label"] for i in range(len(seeded_ids))}
        som_decisions = self._adjudicate_candidates_som(
            rgba_frames,
            masks_per_frame,
            seeded_ids,
            seeded_labels,
            residual_tracks,
            indices,
        )
        for ci, (res_seq, res_prov) in enumerate(
            zip(residual_tracks, residual_provenances, strict=True)
        ):
            decision = som_decisions.get(f"C{ci}", {})
            verdict = str(decision.get("verdict", "")).strip().lower()
            vis_ts = [t for t, m in enumerate(res_seq) if int(m.sum()) >= _MIN_VISIBLE_AREA_PX]
            first_f = indices[vis_ts[0]] if vis_ts else indices[0]
            last_f = indices[vis_ts[-1]] if vis_ts else indices[-1]
            max_area = max((int(m.sum()) for m in res_seq), default=0)
            if verdict == "noise":
                unconfirmed.append(
                    CandidateTrackEvidence(
                        candidate_id=f"som_C{ci}",
                        provenance=res_prov,
                        first_frame=first_f,
                        last_frame=last_f,
                        visible_frame_count=len(vis_ts),
                        max_area_px=max_area,
                        boundary_contact_ratio=0.0,
                        parent_entity_id=None,
                        confirmed=False,
                        reason="som_rejected_noise",
                    )
                )
                continue
            new_id = f"entity_{len(seeds)}"
            lbl = str(decision.get("label", "")).strip() or "discovered_object"
            parent_raw = decision.get("parent_entity_id")
            parent_id = (
                str(parent_raw).strip()
                if isinstance(parent_raw, str) and str(parent_raw).strip() in seeded_ids
                else None
            )
            link_raw = decision.get("link_kind")
            link_kind = (
                str(link_raw).strip() if isinstance(link_raw, str) and link_raw.strip() else None
            )
            if verdict == "attached_part" and parent_id is not None:
                rel = TrackRelationSpec(
                    relation_kind=TrackRelationKind.ATTACHED_PART,
                    parent_entity_id=parent_id,
                    link_kind=link_kind or "boundary_attachment",
                    notes="som_attached_part",
                )
            elif verdict == "derived_event_object" and parent_id is not None:
                rel = TrackRelationSpec(
                    relation_kind=TrackRelationKind.DERIVED_EVENT_OBJECT,
                    parent_entity_id=parent_id,
                    link_kind=link_kind or "fission_split",
                    event_frame=first_f,
                    notes="som_derived_event_object",
                )
            else:
                rel = TrackRelationSpec(
                    relation_kind=TrackRelationKind.INDEPENDENT_ENTITY,
                    notes="som_independent"
                    if verdict == "independent_entity"
                    else "geometric_admitted",
                )
            seeds.append({"label": lbl, "sampled_pos": 0, "confidence": 0.5})
            provenance_by_instance[new_id] = res_prov
            relations_by_instance[new_id] = rel
            for t in range(len(indices)):
                masks_per_frame[t].append(res_seq[t])
        return unconfirmed

    def track(
        self, case: MvoikCase, *, cutoff_frame: int | None = None, max_frames: int = 12
    ) -> InstanceTrackBundle:
        if max_frames < 1 or (self.max_instances is not None and self.max_instances < 1):
            raise ValueError("max_frames and max_instances must be positive")
        if cutoff_frame is not None and cutoff_frame < 1:
            raise ValueError("cutoff_frame must be positive")
        visible = (
            case.input_frames[:cutoff_frame] if cutoff_frame is not None else case.input_frames
        )
        if not visible:
            raise ValueError("MvoikCase has no visible input frames within cutoff_frame.")
        indices = sample_frame_indices(len(visible), max_frames=max_frames)
        sampled_paths = [visible[idx] for idx in indices]
        rgba_frames, rgb_pils, fg_alphas = self._load_sampled_frames(sampled_paths)
        height, width = rgba_frames[0].shape[:2]
        seeds = self._discover_objects_vlm(sampled_paths, width, height)
        if not seeds:
            fg_box = _mask_to_box(fg_alphas[0]) or (0.0, 0.0, float(width), float(height))
            seeds = [{"label": "object", "sampled_pos": 0, "box_px": fg_box, "confidence": 0.5}]
        seeds = self._refine_seeds(seeds, rgb_pils, fg_alphas)

        seeds, masks_per_frame = self._propagate_masks(seeds, rgb_pils, fg_alphas, width, height)
        seeded_ids = [f"entity_{i}" for i in range(len(seeds))]
        provenance_by_instance: dict[str, InstanceProvenance] = dict.fromkeys(
            seeded_ids, InstanceProvenance.SEEDED
        )
        relations_by_instance: dict[str, TrackRelationSpec] = {
            eid: TrackRelationSpec(relation_kind=TrackRelationKind.INDEPENDENT_ENTITY)
            for eid in seeded_ids
        }
        unconfirmed_candidates = self._resolve_residual_admissions(
            rgba_frames=rgba_frames,
            fg_alphas=fg_alphas,
            masks_per_frame=masks_per_frame,
            seeds=seeds,
            indices=indices,
            seeded_ids=seeded_ids,
            provenance_by_instance=provenance_by_instance,
            relations_by_instance=relations_by_instance,
        )

        instance_ids = [f"entity_{i}" for i in range(len(seeds))]
        labels_by_instance = {instance_ids[i]: seeds[i]["label"] for i in range(len(seeds))}
        (
            instance_ids,
            labels_by_instance,
            masks_per_frame,
            split_parent_by_inst,
            split_frame,
        ) = detect_topological_splits(instance_ids, labels_by_instance, masks_per_frame, indices)
        for child_id, parent_id in split_parent_by_inst.items():
            provenance_by_instance[child_id] = InstanceProvenance.SPLIT_CHILD
            relations_by_instance[child_id] = TrackRelationSpec(
                relation_kind=TrackRelationKind.DERIVED_EVENT_OBJECT,
                parent_entity_id=parent_id,
                link_kind="fission_split",
                event_frame=split_frame,
                notes="topological_split",
            )

        centroids_by_inst, areas_by_inst, mask_paths_by_inst, first_vis_by_inst = (
            self._export_masks_and_stats(instance_ids, indices, masks_per_frame, width, height)
        )
        best_frame_by_inst, occ_ratio_by_inst, cropped_rgba_paths, multi_crop_paths = (
            self._export_clean_crops(instance_ids, indices, rgba_frames, masks_per_frame)
        )
        for eid in instance_ids:
            if eid not in first_vis_by_inst:
                first_vis_by_inst[eid] = best_frame_by_inst[eid]

        mean_flow, proximities, comp_peak, occ_pairs = self._compute_motion_stats(
            visible,
            indices,
            instance_ids,
            centroids_by_inst,
            areas_by_inst,
            float(np.hypot(width, height)),
        )
        return InstanceTrackBundle(
            cutoff_frame=len(visible),
            frame_indices=indices,
            instance_ids=instance_ids,
            visibility_by_instance={
                eid: [float(a >= _MIN_VISIBLE_AREA_PX) for a in areas_by_inst[eid]]
                for eid in instance_ids
            },
            area_ratio_by_instance={
                eid: [a / max(1.0, max(areas_by_inst[eid])) for a in areas_by_inst[eid]]
                for eid in instance_ids
            },
            mean_flow_mag=mean_flow,
            contact_proximity_px=proximities,
            detected_split_frame=split_frame,
            detected_compression_peak=comp_peak,
            anomalous_occlusion_pairs=occ_pairs,
            centroids_px_by_instance=centroids_by_inst,
            cropped_rgba_paths=cropped_rgba_paths,
            labels_by_instance=labels_by_instance,
            mask_paths_by_instance=mask_paths_by_inst,
            best_frame_by_instance=best_frame_by_inst,
            first_visible_frame_by_instance=first_vis_by_inst,
            split_parent_by_instance=split_parent_by_inst,
            crop_occlusion_ratio_by_instance=occ_ratio_by_inst,
            multi_crop_paths_by_instance=multi_crop_paths,
            provenance_by_instance=provenance_by_instance,
            relations_by_instance=relations_by_instance,
            unconfirmed_candidates=unconfirmed_candidates,
            tracker_id=self.capability.plugin_id,
        )
