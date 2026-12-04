"""Dataset loaders, dynamic perception cues, and pluggable VLM/router adapters."""

from __future__ import annotations

from real2sim_layered.tools.image_to_3d import (
    Hunyuan3DMeshLifter,
    ImageTo3DAsset,
    decompose_and_export_mesh,
    get_default_mesh_lifter,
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
from real2sim_layered.tools.perception import extract_case_dynamic_cues, extract_dynamic_cues
from real2sim_layered.tools.router import (
    HeuristicColdStartRouter,
    ZeroShotVlmRouter,
    compile_ikg_to_router_output,
)
from real2sim_layered.tools.vlm import OpenAICompatVlmClient, VlmExtractionResult

__all__ = [
    "DEFAULT_PROBE_MANIFEST",
    "HeuristicColdStartRouter",
    "Hunyuan3DMeshLifter",
    "ImageTo3DAsset",
    "OpenAICompatVlmClient",
    "VlmExtractionResult",
    "ZeroShotVlmRouter",
    "anonymize_case_token",
    "compile_ikg_to_router_output",
    "decompose_and_export_mesh",
    "extract_case_dynamic_cues",
    "extract_dynamic_cues",
    "get_default_mesh_lifter",
    "infer_regime_from_case_id",
    "list_cases",
    "load_case",
    "load_probe_cases",
    "load_rgba_frame",
    "sample_frame_indices",
    "truncate_case_prefix",
]
