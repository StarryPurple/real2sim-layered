"""Semantic multi-instance discovery and SAM 2.1 temporal mask tracking."""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from openai import OpenAI
from PIL import Image
from scipy.optimize import linear_sum_assignment

from real2sim_layered.schemas import InstanceTrackBundle, MvoikCase, SlotCapabilitySpec, VlmConfig
from real2sim_layered.tools.mvoik4d import load_rgba_frame, sample_frame_indices

_THINK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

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
Emit at most 6 distinct objects.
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
        # Keep real tabletop/hand context dimmed at 42% and outline the bright target foreground.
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


def _save_isolated_crop(rgba_u8: np.ndarray, mask: np.ndarray, out_path: Path) -> Path:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        ys, xs = np.nonzero(rgba_u8[..., 3] >= 128)
    if ys.size == 0:
        crop = rgba_u8.copy()
    else:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = rgba_u8[y0:y1, x0:x1].copy()
        local_mask = mask[y0:y1, x0:x1]
        if local_mask.any():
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
    return [(best_idx == idx) & valid for idx in range(n_inst)]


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
    max_instances: int = 6
    _sam2_model: Any = field(default=None, init=False, repr=False)
    _sam2_proc: Any = field(default=None, init=False, repr=False)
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
        for item in payload.get("objects", [])[: self.max_instances]:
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
        for raw_box, score, text_lbl in zip(boxes, scores, text_labels, strict=False):
            rx0, ry0, rx1, ry1 = raw_box
            box = _clamp_box((float(rx0), float(ry0), float(rx1), float(ry1)), width, height)
            xi0, yi0, xi1, yi1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            box_fg = fg_alpha[yi0:yi1, xi0:xi1]
            if box_fg.size == 0 or float(box_fg.mean()) < 0.05:
                continue
            # Reject full-foreground union boxes that swallow multiple objects when we have >1 label.
            fg_total = max(1, int(fg_alpha.sum()))
            if len(labels) >= 2 and float(box_fg.sum()) / fg_total > 0.92:
                continue
            detections.append((str(text_lbl).strip() or labels[0], box, float(score)))
        detections.sort(key=lambda item: item[2], reverse=True)
        return detections

    def _segment_with_sam2(
        self,
        rgb_pil: Image.Image,
        boxes_px: list[tuple[float, float, float, float]],
        fg_alpha: np.ndarray,
    ) -> list[np.ndarray]:
        """Segment each instance box with SAM 2.1 Large using sibling-negative point repulsion."""
        import torch

        if not boxes_px:
            return []
        model, proc = self._load_sam2()
        height, width = fg_alpha.shape
        centers = [((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5) for b in boxes_px]
        score_maps: list[np.ndarray] = []

        for idx, box in enumerate(boxes_px):
            pos_pt = [centers[idx][0], centers[idx][1]]
            # Pull positive point inside foreground alpha within box if center is empty.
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
                ox, oy = centers[j]
                if not (box[0] <= ox <= box[2] and box[1] <= oy <= box[3]):
                    pts.append([ox, oy])
                    pt_labels.append(0)
                else:
                    # Sibling center is inside our box; put negative point at sibling's farthest corner inside fg.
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
            score_maps.append(np.where(prob >= 0.45, prob, 0.0).astype(np.float32))

        return _resolve_exclusive_masks(score_maps, fg_alpha)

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
            if gdino_dets:
                scored = sorted(
                    gdino_dets,
                    key=lambda d: _box_iou(d[1], seed["box_px"]) * 0.6 + d[2] * 0.4,
                    reverse=True,
                )
                if _box_iou(scored[0][1], seed["box_px"]) > 0.15 or scored[0][2] > 0.35:
                    best_box = scored[0][1]
            if any(
                _box_iou(best_box, prev["box_px"]) > 0.72 and pos == prev["sampled_pos"]
                for prev in refined
            ):
                continue
            refined.append({"label": seed["label"], "sampled_pos": pos, "box_px": best_box})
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

    def _propagate_masks(
        self,
        seeds: list[dict[str, Any]],
        rgb_pils: list[Image.Image],
        fg_alphas: list[np.ndarray],
        width: int,
        height: int,
    ) -> list[list[np.ndarray]]:
        """Propagate boxes bidirectionally from each seed's best frame, then segment with SAM 2.1."""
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
        masks_per_frame: list[list[np.ndarray]] = [
            [np.zeros((height, width), dtype=bool) for _ in range(n_inst)] for _ in range(n_frames)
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
            seg_active = self._segment_with_sam2(
                rgb_pils[t], [frame_boxes[i] for i in active_ids], fg
            )
            for idx_pos, i in enumerate(active_ids):
                m = seg_active[idx_pos]
                masks_per_frame[t][i] = m
                mbox = _mask_to_box(m)
                if mbox is not None:
                    prev_masks_boxes[i] = _expand_box(mbox, width, height, ratio=0.06)
        return masks_per_frame

    def _compute_motion_stats(
        self,
        visible: list[Path],
        indices: list[int],
        instance_ids: list[str],
        centroids_by_inst: dict[str, list[tuple[float, float]]],
        areas_by_inst: dict[str, list[float]],
        diag_px: float,
    ) -> tuple[list[float], list[float], int | None, int | None, list[tuple[str, str]]]:
        mean_flow: list[float] = []
        proximities: list[float] = []
        active_counts: list[int] = []
        total_areas: list[float] = []
        prev_rgb: np.ndarray | None = None
        for t, frame_idx in enumerate(indices):
            rgb = load_rgba_frame(visible[frame_idx], target_size=(160, 120))[..., :3]
            mean_flow.append(0.0 if prev_rgb is None else _flow_magnitude(prev_rgb, rgb))
            prev_rgb = rgb
            vis_centers = [
                centroids_by_inst[eid][t] for eid in instance_ids if areas_by_inst[eid][t] > 25.0
            ]
            active_counts.append(len(vis_centers))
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

        split_frame = next(
            (
                indices[k]
                for k in range(1, len(active_counts))
                if active_counts[k] > max(active_counts[:k]) and active_counts[k] >= 2
            ),
            None,
        )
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
        return mean_flow, proximities, split_frame, comp_peak, occ_pairs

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

    def track(
        self, case: MvoikCase, *, cutoff_frame: int | None = None, max_frames: int = 12
    ) -> InstanceTrackBundle:
        if max_frames < 1 or self.max_instances < 1:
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
            seeds = [{"label": "object", "sampled_pos": 0, "box_px": fg_box}]
        seeds = self._refine_seeds(seeds, rgb_pils, fg_alphas)

        instance_ids = [f"entity_{i}" for i in range(len(seeds))]
        labels_by_instance = {instance_ids[i]: seeds[i]["label"] for i in range(len(seeds))}
        masks_per_frame = self._propagate_masks(seeds, rgb_pils, fg_alphas, width, height)

        centroids_by_inst: dict[str, list[tuple[float, float]]] = {eid: [] for eid in instance_ids}
        areas_by_inst: dict[str, list[float]] = {eid: [] for eid in instance_ids}
        mask_paths_by_inst: dict[str, dict[int, Path]] = {eid: {} for eid in instance_ids}
        for t, frame_idx in enumerate(indices):
            for i, eid in enumerate(instance_ids):
                m = masks_per_frame[t][i]
                area = float(m.sum())
                areas_by_inst[eid].append(area)
                if area > 0:
                    ys, xs = np.nonzero(m)
                    centroids_by_inst[eid].append((float(xs.mean()), float(ys.mean())))
                else:
                    prev = (
                        centroids_by_inst[eid][-1]
                        if centroids_by_inst[eid]
                        else (width * 0.5, height * 0.5)
                    )
                    centroids_by_inst[eid].append(prev)
                if self.mask_out_dir is not None:
                    self.mask_out_dir.mkdir(parents=True, exist_ok=True)
                    mpath = self.mask_out_dir / f"{eid}_{frame_idx:05d}.png"
                    Image.fromarray((m.astype(np.uint8) * 255), mode="L").save(mpath)
                    mask_paths_by_inst[eid][frame_idx] = mpath

        best_frame_by_inst: dict[str, int] = {}
        cropped_rgba_paths: dict[str, Path] = {}
        for i, eid in enumerate(instance_ids):
            best_t = int(np.argmax(areas_by_inst[eid]))
            best_frame_by_inst[eid] = indices[best_t]
            if self.crop_out_dir is not None:
                cpath = self.crop_out_dir / f"{eid}_crop.png"
                cropped_rgba_paths[eid] = _save_isolated_crop(
                    rgba_frames[best_t], masks_per_frame[best_t][i], cpath
                )

        mean_flow, proximities, split_frame, comp_peak, occ_pairs = self._compute_motion_stats(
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
                eid: [float(a > 25.0) for a in areas_by_inst[eid]] for eid in instance_ids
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
            tracker_id=self.capability.plugin_id,
        )
