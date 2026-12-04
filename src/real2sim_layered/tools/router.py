"""Pluggable PhysicsRouter implementations (zero-shot VLM, heuristic, and trained Pi_vlm)."""

from __future__ import annotations

from dataclasses import dataclass

from real2sim_layered.schemas import (
    AssetBackend,
    CavitySpec,
    ConstraintKind,
    ConstraintSpec,
    DynamicCueSummary,
    FlexCageSpec,
    HandoverWindow,
    InteractionGraph,
    InteractionInterval,
    LayeredMode,
    LineageKind,
    MvoikCase,
    ObjectEntity,
    ObjectRoutingDecision,
    PhysicalRegime,
    PhysicsRouterOutput,
    StiffnessTier,
)
from real2sim_layered.tools.mvoik4d import anonymize_case_token
from real2sim_layered.tools.vlm import OpenAICompatVlmClient


def _infer_lineage_and_mode(
    entity: ObjectEntity,
    dominant_regime: PhysicalRegime,
) -> tuple[LineageKind, LayeredMode, StiffnessTier]:
    hint = entity.material_hint.lower()
    label = entity.label.lower()
    if dominant_regime == PhysicalRegime.MULTIPHYSICS_OOD or "fluid" in hint or "flame" in label:
        return LineageKind.OOD_ABSTAIN, LayeredMode.L0_OOD, StiffnessTier.SOFT
    if dominant_regime == PhysicalRegime.DEFORMABLE or "soft" in hint or "elastic" in hint:
        return LineageKind.FLEX_CAGE, LayeredMode.L3_FLEX, StiffnessTier.SOFT
    if "lid" in label or "box" in label or "folder" in label or "hinge" in label:
        return LineageKind.ARTICULATED, LayeredMode.L1_ARTICULATED, StiffnessTier.STIFF
    if dominant_regime == PhysicalRegime.TOPOLOGICAL_SPLIT or "cuttable" in hint:
        return LineageKind.PRE_BISECTED, LayeredMode.L3_RIGID, StiffnessTier.MEDIUM
    if dominant_regime == PhysicalRegime.OCCLUDED_KINEMATIC and ("cup" in label or "bowl" in label):
        return LineageKind.CONTAINMENT, LayeredMode.L1_CARRY, StiffnessTier.STIFF
    return LineageKind.RIGID_FREE, LayeredMode.L3_RIGID, StiffnessTier.STIFF


def _allocate_child_id(preferred: str, used_ids: set[str]) -> str:
    child_id = preferred
    suffix = 2
    while child_id in used_ids:
        child_id = f"{preferred}_{suffix}"
        suffix += 1
    used_ids.add(child_id)
    return child_id


def compile_ikg_to_router_output(
    ikg: InteractionGraph,
    cues: DynamicCueSummary,
    *,
    case_token: str,
    router_tag: str,
    tokens_used: int = 0,
) -> PhysicsRouterOutput:
    """Compile a structured Executable IKG into discrete PhysicsRouterOutput (zero 6D floats)."""
    decisions: list[ObjectRoutingDecision] = []
    constraints: list[ConstraintSpec] = []
    windows: list[HandoverWindow] = []
    cavities: list[CavitySpec] = []
    flex_cages: list[FlexCageSpec] = []
    used_ids = {entity.object_id for entity in ikg.objects}

    mid_frame = max(0, cues.cutoff_frame // 2)
    split_frame = cues.detected_split_frame if cues.detected_split_frame is not None else mid_frame

    for entity in ikg.objects:
        lineage, mode, stiffness = _infer_lineage_and_mode(entity, ikg.dominant_regime)
        decision = ObjectRoutingDecision(
            object_id=entity.object_id,
            lineage=lineage,
            mode=mode,
            stiffness_tier=stiffness,
        )
        if lineage != LineageKind.PRE_BISECTED:
            decisions.append(decision)
        if lineage == LineageKind.FLEX_CAGE:
            flex_cages.append(
                FlexCageSpec(
                    object_id=entity.object_id,
                    dim=3,
                    stiffness_tier=stiffness,
                )
            )
        elif lineage == LineageKind.PRE_BISECTED:
            parent_id = entity.object_id
            left_id = _allocate_child_id(f"{parent_id}_left", used_ids)
            right_id = _allocate_child_id(f"{parent_id}_right", used_ids)
            decisions.extend(
                decision.model_copy(update={"object_id": child_id, "split_parent_id": parent_id})
                for child_id in (left_id, right_id)
            )
            cid = f"weld_split_{parent_id}"
            constraints.append(
                ConstraintSpec(
                    constraint_id=cid,
                    kind=ConstraintKind.WELD,
                    body_a=left_id,
                    body_b=right_id,
                    active_from_frame=0,
                    release_frame=split_frame,
                )
            )
            windows.append(
                HandoverWindow(
                    window_id=f"win_split_{parent_id}",
                    object_ids=[left_id, right_id],
                    start_frame=max(0, split_frame - 1),
                    end_frame=min(max(0, cues.cutoff_frame - 1), split_frame + 2),
                    source_mode=LayeredMode.L1_CARRY,
                    target_mode=LayeredMode.L3_RIGID,
                    constraint_to_release=cid,
                )
            )

    container_ids = [d.object_id for d in decisions if d.lineage == LineageKind.CONTAINMENT]
    occupant_ids = [d.object_id for d in decisions if d.lineage != LineageKind.CONTAINMENT]
    if container_ids and occupant_ids:
        cavities.append(
            CavitySpec(
                container_id=container_ids[0],
                occupant_id=occupant_ids[0],
            )
        )

    return PhysicsRouterOutput(
        case_token=case_token,
        dominant_regime=ikg.dominant_regime,
        ikg=ikg,
        object_decisions=decisions,
        constraints=constraints,
        handover_windows=windows,
        cavities=cavities,
        flex_cages=flex_cages,
        router_tag=router_tag,
        tokens_used=tokens_used,
    )


@dataclass
class ZeroShotVlmRouter:
    """Zero-shot OpenAI-compatible VLM router (cold-start and 72B comparison baseline)."""

    client: OpenAICompatVlmClient
    router_tag: str = "zero_shot_vlm"

    def route(
        self,
        case: MvoikCase,
        cues: DynamicCueSummary,
        *,
        max_frames: int = 8,
    ) -> PhysicsRouterOutput:
        blind_token = anonymize_case_token(case.case_id)
        blind_case = case.model_copy(update={"case_id": blind_token})
        extracted = self.client.extract_ikg(
            blind_case,
            max_frames=max_frames,
            blind_case_id=True,
        )
        return compile_ikg_to_router_output(
            extracted.graph,
            cues,
            case_token=blind_token,
            router_tag=self.router_tag,
            tokens_used=extracted.total_tokens,
        )


@dataclass
class HeuristicColdStartRouter:
    """Deterministic cue-driven router for offline CI tests without live VLM endpoints."""

    router_tag: str = "heuristic_cue_router"

    def route(
        self,
        case: MvoikCase,
        cues: DynamicCueSummary,
        *,
        max_frames: int = 8,
    ) -> PhysicsRouterOutput:
        _ = max_frames
        blind_token = anonymize_case_token(case.case_id)
        if cues.detected_split_frame is not None:
            regime = PhysicalRegime.TOPOLOGICAL_SPLIT
            hint = "fruit_cuttable"
        elif cues.detected_compression_peak is not None:
            regime = PhysicalRegime.DEFORMABLE
            hint = "soft_elastic"
        else:
            regime = PhysicalRegime.RIGID
            hint = "rigid_solid"

        end_idx = max(0, cues.cutoff_frame - 1)
        ikg = InteractionGraph(
            case_id=blind_token,
            summary=f"Cue-inferred {regime.value} interaction over {cues.cutoff_frame} frames.",
            dominant_regime=regime,
            recommended_backend=AssetBackend.SIM_PROXY,
            objects=[
                ObjectEntity(
                    object_id="obj_primary",
                    label="primary_object",
                    primitive_proxy="box",
                    is_dynamic=True,
                    material_hint=hint,
                )
            ],
            intervals=[
                InteractionInterval(
                    start_frame=0,
                    end_frame=end_idx,
                    subject_id="tool_or_hand",
                    object_id="obj_primary",
                    action="interacts",
                    contact_expected=True,
                    requires_physics_escalation=True,
                    regime=regime,
                )
            ],
            confidence=0.6,
        )
        return compile_ikg_to_router_output(
            ikg,
            cues,
            case_token=blind_token,
            router_tag=self.router_tag,
            tokens_used=0,
        )
