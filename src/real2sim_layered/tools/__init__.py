"""Dataset loading, VLM reasoning, and capability-declared perception/geometry plugins."""

from __future__ import annotations

from real2sim_layered.tools.geometry import (
    CanonicalFloorDepthEstimator,
    Hunyuan3DLifter,
    MoGeMetricDepthEstimator,
    PartFieldDecomposer,
    PassthroughPartDecomposer,
    ProceduralProxyLifter,
    Sam3DObjectsLifter,
)
from real2sim_layered.tools.mvoik4d import (
    DEFAULT_PROBE_MANIFEST,
    anonymize_case_token,
    infer_regime_from_case_id,
    list_cases,
    load_case,
    load_probe_cases,
    load_rgba_frame,
    sample_frame_indices,
    truncate_case_prefix,
)
from real2sim_layered.tools.reasoners import (
    HeuristicFactorizedReasoner,
    VlmFactorizedReasoner,
    build_slot_capabilities,
)
from real2sim_layered.tools.trackers import (
    AlphaConnectedComponentTracker,
    Sam2BidirectionalTracker,
)
from real2sim_layered.tools.vlm import (
    FACTORIZED_SYSTEM_PROMPT,
    ChatCompletionsClient,
    OpenAICompatVlmClient,
    compute_union_alpha_bbox,
    factorized_prompt_digest,
)

__all__ = [
    "DEFAULT_PROBE_MANIFEST",
    "FACTORIZED_SYSTEM_PROMPT",
    "AlphaConnectedComponentTracker",
    "CanonicalFloorDepthEstimator",
    "ChatCompletionsClient",
    "HeuristicFactorizedReasoner",
    "Hunyuan3DLifter",
    "MoGeMetricDepthEstimator",
    "OpenAICompatVlmClient",
    "PartFieldDecomposer",
    "PassthroughPartDecomposer",
    "ProceduralProxyLifter",
    "Sam2BidirectionalTracker",
    "Sam3DObjectsLifter",
    "VlmFactorizedReasoner",
    "anonymize_case_token",
    "build_slot_capabilities",
    "compute_union_alpha_bbox",
    "factorized_prompt_digest",
    "infer_regime_from_case_id",
    "list_cases",
    "load_case",
    "load_probe_cases",
    "load_rgba_frame",
    "sample_frame_indices",
    "truncate_case_prefix",
]
