"""Discrete VLM SFT formatting, validity-gated RFT reward, and GRPO normalization."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from real2sim_layered.schemas import (
    LayeredMode,
    LineageKind,
    PhysicalRegime,
    PhysicsRouterOutput,
    StiffnessTier,
)
from real2sim_layered.train.simtrans import EventTemplate, SimTransSample

_TEMPLATE_TO_REGIME: dict[EventTemplate, PhysicalRegime] = {
    "brick_fall": PhysicalRegime.RIGID,
    "cup_containment": PhysicalRegime.OCCLUDED_KINEMATIC,
    "cut_apple": PhysicalRegime.TOPOLOGICAL_SPLIT,
    "bag_detach": PhysicalRegime.RIGID,
    "press_ball": PhysicalRegime.DEFORMABLE,
    "ood_negative": PhysicalRegime.MULTIPHYSICS_OOD,
}

_SYSTEM_PROMPT = (
    "You are a discrete Real2Sim physics router (Pi_vlm). "
    "Given anonymized monocular dynamic cues, emit strictly discrete routing JSON "
    "(dominant_regime, object_decisions with lineage/mode/stiffness_tier, and discrete "
    "handover_windows). Never output raw 6D coordinates or continuous material floats."
)


def stiffness_tier_from_modulus(young_modulus: float) -> StiffnessTier:
    """Map continuous Young's modulus (Pa) to coarse discrete stiffness tier."""
    if young_modulus < 1.5e4:
        return StiffnessTier.SOFT
    if young_modulus < 1.0e5:
        return StiffnessTier.MEDIUM
    return StiffnessTier.STIFF


def _infer_lineage(template: EventTemplate, obj_id: str, mode: LayeredMode) -> LineageKind:
    """Map template and object mode to discrete LineageKind."""
    if mode == LayeredMode.L0_OOD:
        return LineageKind.OOD_ABSTAIN
    if mode == LayeredMode.L3_FLEX:
        return LineageKind.FLEX_CAGE
    if template == "cut_apple" and obj_id != "knife":
        return LineageKind.PRE_BISECTED
    if template == "cup_containment":
        return LineageKind.CONTAINMENT
    if mode == LayeredMode.L3_RIGID:
        return LineageKind.RIGID_FREE
    return LineageKind.COEXISTING


def _build_discrete_target(sample: SimTransSample) -> dict[str, Any]:
    """Construct strictly discrete target JSON (zero raw 6D poses or continuous floats)."""
    case_token = f"clip_{sample.controller_seed:06d}"
    dominant_regime = _TEMPLATE_TO_REGIME[sample.event_template]
    tier = stiffness_tier_from_modulus(sample.target_young_modulus)
    carrier_id = next(
        (oid for oid, m in sample.target_modes.items() if m == LayeredMode.L1_CARRY),
        None,
    )

    decisions: list[dict[str, Any]] = []
    handover_objects: list[str] = []
    for obj_id, mode in sample.target_modes.items():
        lineage = _infer_lineage(sample.event_template, obj_id, mode)
        obj_tier = StiffnessTier.STIFF if mode == LayeredMode.L1_CARRY else tier
        is_split_child = sample.event_template == "cut_apple" and obj_id != "knife"
        is_contained = sample.event_template == "cup_containment" and obj_id != "cup"
        decisions.append(
            {
                "object_id": obj_id,
                "lineage": lineage.value,
                "mode": mode.value,
                "stiffness_tier": obj_tier.value,
                "carrier_id": carrier_id
                if mode in (LayeredMode.L2_BRIDGE, LayeredMode.L3_RIGID)
                else None,
                "split_parent_id": "apple_whole" if is_split_child else None,
                "container_id": "cup" if is_contained else None,
            }
        )
        if mode in (LayeredMode.L2_BRIDGE, LayeredMode.L3_RIGID):
            handover_objects.append(obj_id)

    handover_windows: list[dict[str, Any]] = []
    if sample.target_release_frame is not None and handover_objects:
        start_f = max(0, sample.target_release_frame - 1)
        end_f = min(sample.num_frames - 1, sample.target_release_frame + 2)
        target_mode = sample.target_modes[handover_objects[0]]
        handover_windows.append(
            {
                "window_id": "w_release_0",
                "object_ids": handover_objects,
                "carrier_id": carrier_id,
                "start_frame": start_f,
                "end_frame": end_f,
                "source_mode": LayeredMode.L1_CARRY.value,
                "target_mode": target_mode.value,
            }
        )

    return {
        "case_token": case_token,
        "dominant_regime": dominant_regime.value,
        "is_ood_negative": sample.is_ood_negative,
        "object_decisions": decisions,
        "handover_windows": handover_windows,
    }


def _summarize_cues_for_prompt(sample: SimTransSample) -> dict[str, Any]:
    """Summarize noisy inference-quality dynamic cues without leaking privileged labels."""
    cues = sample.cues
    flow = np.asarray(cues.mean_flow_mag, dtype=np.float64)
    area = np.asarray(cues.mask_area_delta, dtype=np.float64)
    prox = np.asarray(cues.contact_proximity_px, dtype=np.float64)
    return {
        "case_token": f"clip_{sample.controller_seed:06d}",
        "num_frames": sample.num_frames,
        "cutoff_frame": cues.cutoff_frame,
        "object_ids": sorted(sample.target_modes.keys()),
        "flow_mean": round(float(np.mean(flow)) if flow.size else 0.0, 4),
        "flow_max": round(float(np.max(flow)) if flow.size else 0.0, 4),
        "area_delta_min": round(float(np.min(area)) if area.size else 0.0, 4),
        "area_delta_max": round(float(np.max(area)) if area.size else 0.0, 4),
        "proximity_min_px": round(float(np.min(prox)) if prox.size else 0.0, 2),
        "proximity_max_px": round(float(np.max(prox)) if prox.size else 0.0, 2),
        "detected_split_frame": cues.detected_split_frame,
        "detected_compression_peak": cues.detected_compression_peak,
    }


def build_vlm_sft_record(sample: SimTransSample) -> dict[str, Any]:
    """Format one SimTransSample into an OpenAI/Qwen-VL-compatible discrete SFT record."""
    cue_payload = _summarize_cues_for_prompt(sample)
    target_discrete = _build_discrete_target(sample)
    user_text = (
        "Route the physical interaction using only the observed dynamic cues below. "
        "Respond with valid JSON only.\n"
        f"DYNAMIC_CUES: {json.dumps(cue_payload, sort_keys=True)}"
    )
    assistant_text = json.dumps(target_discrete, sort_keys=True)
    return {
        "sample_id": sample.sample_id,
        "split": sample.split,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
        "target_discrete": target_discrete,
    }


class RftValidityResult(BaseModel):
    """Structured outcome of the hard pre-reward RFT validity gate."""

    valid: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    reward: float
    components: dict[str, float] = Field(default_factory=dict)


def _collect_validity_violations(
    predicted: PhysicsRouterOutput,
    *,
    ground_truth_child_ids: list[str],
    predicted_child_ids: list[str],
    solver_warnings: int,
    forced_carry_through_release: bool,
    forbidden_contact_mute: bool,
    is_ood_truth: bool,
) -> list[str]:
    """Check hard structural and anti-reward-hacking validity constraints."""
    reasons: list[str] = []
    missing_children = sorted(set(ground_truth_child_ids) - set(predicted_child_ids))
    if missing_children:
        reasons.append(f"missing_split_children:{','.join(missing_children)}")

    structural_carry_lock = any(
        w.constraint_to_release is not None and w.target_mode == LayeredMode.L1_CARRY
        for w in predicted.handover_windows
    )
    if forced_carry_through_release or structural_carry_lock:
        reasons.append("forced_carry_through_release")

    if forbidden_contact_mute:
        reasons.append("forbidden_contact_mute")

    if solver_warnings > 0:
        reasons.append(f"solver_warnings:{solver_warnings}")

    predicted_ood = any(d.mode == LayeredMode.L0_OOD for d in predicted.object_decisions)
    if not is_ood_truth and predicted_ood:
        reasons.append("false_ood_abstention")

    return reasons


def compute_validity_gated_rft_reward(  # noqa: PLR0913 -- explicit reward gate signature
    predicted: PhysicsRouterOutput,
    *,
    ground_truth_child_ids: list[str],
    predicted_child_ids: list[str],
    recon_iou: float,
    max_pen_norm: float,
    vel_jump_mps: float,
    solver_warnings: int,
    forced_carry_through_release: bool = False,
    forbidden_contact_mute: bool = False,
    is_ood_truth: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Compute validity-gated RFT reward, hard-rejecting invalid or reward-hacking routes."""
    reasons = _collect_validity_violations(
        predicted,
        ground_truth_child_ids=ground_truth_child_ids,
        predicted_child_ids=predicted_child_ids,
        solver_warnings=solver_warnings,
        forced_carry_through_release=forced_carry_through_release,
        forbidden_contact_mute=forbidden_contact_mute,
        is_ood_truth=is_ood_truth,
    )
    if reasons:
        result = RftValidityResult(
            valid=False,
            rejection_reasons=reasons,
            reward=-1.0,
            components={},
        )
        return -1.0, {
            "valid": False,
            "rejection_reasons": reasons,
            "primary_reason": reasons[0],
            "result": result.model_dump(),
        }

    iou_term = float(np.clip(recon_iou, 0.0, 1.0))
    pen_penalty = min(0.5, 0.5 * max(0.0, float(max_pen_norm)))
    vel_penalty = min(0.3, 0.05 * max(0.0, float(vel_jump_mps)))
    predicted_ood = any(d.mode == LayeredMode.L0_OOD for d in predicted.object_decisions)

    if is_ood_truth:
        ood_bonus = 0.35 if predicted_ood else -0.25
        base_score = 0.65 if predicted_ood else iou_term
        raw_reward = base_score + ood_bonus - pen_penalty - vel_penalty
    else:
        ood_bonus = 0.0
        raw_reward = iou_term - pen_penalty - vel_penalty

    reward = float(np.clip(raw_reward, -0.95, 1.0))
    components = {
        "recon_iou": round(iou_term, 6),
        "pen_penalty": round(-pen_penalty, 6),
        "vel_penalty": round(-vel_penalty, 6),
        "ood_bonus": round(ood_bonus, 6),
    }
    result = RftValidityResult(
        valid=True,
        rejection_reasons=[],
        reward=reward,
        components=components,
    )
    return reward, {
        "valid": True,
        "rejection_reasons": [],
        "primary_reason": None,
        "components": components,
        "result": result.model_dump(),
    }


class GrpoAdvantages(list[float]):
    """Zero-mean unit-std GRPO advantages (`list[float]` with group diagnostics)."""

    tied_group: bool
    reward_mean: float
    reward_std: float

    def __init__(
        self,
        values: list[float],
        *,
        tied_group: bool,
        reward_mean: float,
        reward_std: float,
    ) -> None:
        super().__init__(values)
        self.tied_group = tied_group
        self.reward_mean = reward_mean
        self.reward_std = reward_std


def compute_grpo_advantages(group_rewards: list[float]) -> GrpoAdvantages:
    """Normalize GRPO group rewards to zero mean and unit std, handling tied groups safely."""
    if not group_rewards:
        return GrpoAdvantages([], tied_group=True, reward_mean=0.0, reward_std=0.0)

    arr = np.asarray(group_rewards, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if len(group_rewards) == 1 or std < 1e-8:
        return GrpoAdvantages(
            [0.0] * len(group_rewards),
            tied_group=True,
            reward_mean=mean,
            reward_std=std,
        )

    normalized = ((arr - mean) / std).tolist()
    return GrpoAdvantages(
        [float(v) for v in normalized],
        tied_group=False,
        reward_mean=mean,
        reward_std=std,
    )
