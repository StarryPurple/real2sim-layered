"""OpenAI-compatible Vision-Language client for factorized scene reasoning."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from openai import OpenAI
from PIL import Image
from pydantic import ValidationError

from real2sim_layered.schemas import FactorizedSceneIR, MvoikCase, PhysicsDiagnostics, VlmConfig
from real2sim_layered.tools.mvoik4d import anonymize_case_token, sample_frame_indices

FACTORIZED_SYSTEM_PROMPT = """\
You are a physical 4D scene reasoning agent for Real2Sim reconstruction.
Given ordered RGBA key frames from a monocular video of multi-object interactions,
output ONLY a single valid JSON object conforming strictly to FactorizedSceneIR.
Never output prose outside the JSON object.

Orthogonal physical rules:
- Decompose each physical object into Entity (separable unit: topology, forcing, observability)
  and one or more Parts (constitutive mechanics, contact interface, internal boundary_attachment).
- Never force separability and deformability into mutually exclusive labels: e.g., a detached
  backpack is ONE detachable entity with stiff shell part + flexible_1d_2d strap parts joined
  by persistent boundary_attachment constraints.
- Use engine-agnostic mechanics constraints only: bilateral_coupling, cohesive_interface,
  boundary_attachment, revolute_joint, prismatic_joint, pairwise_contact_exclusion,
  hollow_shell_collider.
"""

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def factorized_prompt_digest() -> str:
    """Return deterministic SHA-256 fingerprint of the active system prompt template."""
    return hashlib.sha256(FACTORIZED_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


class _CompletionsEndpoint(Protocol):
    def create(self, **_: Any) -> Any: ...


class _ChatNamespace(Protocol):
    @property
    def completions(self) -> _CompletionsEndpoint: ...


class ChatCompletionsClient(Protocol):
    """Minimal structural interface satisfied by `openai.OpenAI` and unit-test doubles."""

    @property
    def chat(self) -> _ChatNamespace: ...


def compute_union_alpha_bbox(
    paths: list[Path],
    alpha_threshold: int = 16,
    pad_ratio: float = 0.15,
) -> tuple[int, int, int, int] | None:
    """Compute a shared (x0, y0, x1, y1) foreground bounding box across sampled RGBA frames."""
    x0: int | None = None
    y0: int | None = None
    x1 = 0
    y1 = 0
    img_w = 0
    img_h = 0

    lut = [255 if val >= alpha_threshold else 0 for val in range(256)]
    for path in paths:
        with Image.open(path) as img:
            rgba = img.convert("RGBA")
            img_w, img_h = rgba.size
            bbox = rgba.getchannel("A").point(lut).getbbox()
            if bbox is None:
                continue
            bx0, by0, bx1, by1 = bbox
            x0 = bx0 if x0 is None else min(x0, bx0)
            y0 = by0 if y0 is None else min(y0, by0)
            x1 = max(x1, bx1)
            y1 = max(y1, by1)

    if x0 is None or y0 is None or img_w <= 0 or img_h <= 0:
        return None

    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    pad_x = round(bw * pad_ratio)
    pad_y = round(bh * pad_ratio)
    return (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(img_w, x1 + pad_x),
        min(img_h, y1 + pad_y),
    )


def _encode_image_data_url(
    path: Path,
    *,
    max_side: int = 512,
    crop_box: tuple[int, int, int, int] | None = None,
) -> str:
    with Image.open(path) as img:
        rgba = img.convert("RGBA")
        if crop_box is not None:
            rgba = rgba.crop(crop_box)
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        bg.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        bg.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_json_text(raw_text: str) -> str:
    match = _JSON_BLOCK_RE.search(raw_text)
    if match is not None:
        return match.group(1).strip()
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end > start:
        return raw_text[start : end + 1].strip()
    return raw_text.strip()


@dataclass
class OpenAICompatVlmClient:
    """OpenAI-compatible Vision-Language client emitting validated FactorizedSceneIR."""

    config: VlmConfig
    client: ChatCompletionsClient | None = None

    def _get_client(self) -> ChatCompletionsClient:
        if self.client is None:
            self.client = cast(
                ChatCompletionsClient,
                OpenAI(
                    base_url=self.config.base_url,
                    api_key=self.config.api_key,
                    timeout=self.config.timeout_s,
                ),
            )
        return self.client

    def propose_ir(
        self,
        case: MvoikCase,
        *,
        max_frames: int = 6,
        cutoff_frame: int | None = None,
    ) -> FactorizedSceneIR:
        """Propose an initial FactorizedSceneIR strictly from anonymized prefix frames."""
        visible_frames = (
            case.input_frames[:cutoff_frame] if cutoff_frame is not None else case.input_frames
        )
        indices = sample_frame_indices(len(visible_frames), max_frames=max_frames)
        sampled_paths = [visible_frames[idx] for idx in indices]
        crop_box = compute_union_alpha_bbox(sampled_paths)
        case_token = anonymize_case_token(case.case_id)
        schema_json = json.dumps(FactorizedSceneIR.model_json_schema(), indent=2)

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Analyze clip '{case_token}' ({len(visible_frames)} visible frames; "
                    f"sampled indices {indices}) and output valid JSON matching:\n{schema_json}"
                ),
            }
        ]
        content.extend(
            {
                "type": "image_url",
                "image_url": {"url": _encode_image_data_url(path, crop_box=crop_box)},
            }
            for path in sampled_paths
        )
        return self._call_and_parse(content, case_token=case_token)

    def refine_ir(
        self,
        ir: FactorizedSceneIR,
        diagnostics: PhysicsDiagnostics,
        *,
        round_idx: int,
    ) -> FactorizedSceneIR:
        """Revise a FactorizedSceneIR given structured PhysicsDiagnostics from the simulator."""
        prompt = (
            f"Diagnostic revision round {round_idx}. Fix physical anomalies while preserving "
            "valid orthogonal axes and Entity/Part granularity. Return updated FactorizedSceneIR JSON.\n"
            f"Current IR:\n{ir.model_dump_json(indent=2)}\n"
            f"Simulator Diagnostics:\n{diagnostics.model_dump_json(indent=2)}"
        )
        return self._call_and_parse([{"type": "text", "text": prompt}], case_token=ir.case_token)

    def _call_and_parse(
        self, user_content: list[dict[str, Any]], *, case_token: str
    ) -> FactorizedSceneIR:
        resp = self._get_client().chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": FACTORIZED_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        raw_text = str(resp.choices[0].message.content or "")
        tokens_used = int(getattr(getattr(resp, "usage", None), "total_tokens", 0) or 0)
        try:
            payload = json.loads(_extract_json_text(raw_text))
            ir = FactorizedSceneIR.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"VLM output failed FactorizedSceneIR validation: {exc}") from exc
        return ir.model_copy(
            update={
                "case_token": case_token,
                "reasoner_tag": f"vlm:{self.config.model}",
                "reasoner_tokens_used": tokens_used,
            }
        )
