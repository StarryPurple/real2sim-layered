"""SimTrans synthetic generator, VLM SFT/RFT rewards, and Flow-Matching Physics Expert."""

from __future__ import annotations

from real2sim_layered.train.flow_expert import (
    FlowCondition,
    FlowDecodedState,
    FlowExpertConfig,
    FlowHandoverPredictor,
    FlowMatchingPhysicsExpert,
    build_flow_condition,
    encode_cue_vector,
    load_flow_checkpoint,
    save_flow_checkpoint,
    train_flow_expert_steps,
)
from real2sim_layered.train.simtrans import (
    EVENT_TEMPLATES,
    EventTemplate,
    SimTransSample,
    generate_simtrans_dataset,
    load_simtrans_manifest,
)
from real2sim_layered.train.vlm_rft import (
    GrpoAdvantages,
    RftValidityResult,
    build_vlm_sft_record,
    compute_grpo_advantages,
    compute_validity_gated_rft_reward,
    stiffness_tier_from_modulus,
)

__all__ = [
    "EVENT_TEMPLATES",
    "EventTemplate",
    "FlowCondition",
    "FlowDecodedState",
    "FlowExpertConfig",
    "FlowHandoverPredictor",
    "FlowMatchingPhysicsExpert",
    "GrpoAdvantages",
    "RftValidityResult",
    "SimTransSample",
    "build_flow_condition",
    "build_vlm_sft_record",
    "compute_grpo_advantages",
    "compute_validity_gated_rft_reward",
    "encode_cue_vector",
    "generate_simtrans_dataset",
    "load_flow_checkpoint",
    "load_simtrans_manifest",
    "save_flow_checkpoint",
    "stiffness_tier_from_modulus",
    "train_flow_expert_steps",
]
