"""Factorized scene reasoners (offline deterministic baseline and VLM refiner)."""

from __future__ import annotations

from dataclasses import dataclass

from real2sim_layered.schemas import (
    CameraDepthBundle,
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    ForcingKind,
    HandoverWindow,
    HollowShellSpec,
    InstanceTrackBundle,
    InterfaceKind,
    KeyframePose,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    MultiGranularityPartGraph,
    MvoikCase,
    ObservabilityKind,
    PartSpec,
    PhysicsDiagnostics,
    SlotCapabilitySpec,
    StiffnessTier,
    TopologyKind,
)
from real2sim_layered.tools.geometry import (
    CanonicalFloorDepthEstimator,
    Hunyuan3DLifter,
    MoGeMetricDepthEstimator,
    PartFieldDecomposer,
    PassthroughPartDecomposer,
    ProceduralProxyLifter,
    Sam3DObjectsLifter,
)
from real2sim_layered.tools.mvoik4d import anonymize_case_token
from real2sim_layered.tools.trackers import (
    AlphaConnectedComponentTracker,
    Sam2BidirectionalTracker,
)
from real2sim_layered.tools.vlm import OpenAICompatVlmClient


@dataclass
class HeuristicFactorizedReasoner:
    """Deterministic cue-driven factorized reasoner for offline CPU tests and ablations."""

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="heuristic_factorized",
            slot="reasoner",
            supports_iterative_refine=True,
        )

    def propose(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        parts: MultiGranularityPartGraph,
        *,
        depth: CameraDepthBundle | None = None,
        cutoff_frame: int | None = None,
    ) -> FactorizedSceneIR:
        visible_frames = cutoff_frame if cutoff_frame is not None else tracks.cutoff_frame
        floor_z = depth.floor_z_m if depth is not None else 0.0
        token = anonymize_case_token(case.case_id)
        entities: list[EntitySpec] = []
        constraints: list[MechanicsConstraintSpec] = []
        windows: list[HandoverWindow] = []

        if tracks.detected_split_frame is not None:
            split_f = tracks.detected_split_frame
            left_part = PartSpec(
                part_id="obj_left",
                label="left_half",
                constitutive=ConstitutiveKind.RIGID,
                interface=InterfaceKind.CONVEX_HULL,
                size_m=(0.04, 0.04, 0.04),
            )
            right_part = PartSpec(
                part_id="obj_right",
                label="right_half",
                constitutive=ConstitutiveKind.RIGID,
                interface=InterfaceKind.CONVEX_HULL,
                size_m=(0.04, 0.04, 0.04),
            )
            entities.extend(
                [
                    EntitySpec(
                        entity_id="obj_left",
                        label="split_child_left",
                        topology=TopologyKind.FISSION_SPLIT,
                        forcing=ForcingKind.AUTONOMOUS,
                        split_parent_id="obj_parent",
                        parts=[left_part],
                        keyframes=[
                            KeyframePose(frame_idx=0, position=(-0.045, 0.0, floor_z + 0.08))
                        ],
                    ),
                    EntitySpec(
                        entity_id="obj_right",
                        label="split_child_right",
                        topology=TopologyKind.FISSION_SPLIT,
                        forcing=ForcingKind.AUTONOMOUS,
                        split_parent_id="obj_parent",
                        parts=[right_part],
                        keyframes=[
                            KeyframePose(frame_idx=0, position=(0.045, 0.0, floor_z + 0.08))
                        ],
                    ),
                ]
            )
            cid = "cohesive_obj_parent"
            constraints.append(
                MechanicsConstraintSpec(
                    constraint_id=cid,
                    kind=MechanicsConstraintKind.COHESIVE_INTERFACE,
                    part_a="obj_left",
                    part_b="obj_right",
                    persistent=False,
                    active_from_frame=0,
                    release_frame=split_f,
                )
            )
            windows.append(
                HandoverWindow(
                    window_id="win_fission",
                    entity_ids=["obj_left", "obj_right"],
                    start_frame=max(0, split_f - 1),
                    end_frame=min(max(0, visible_frames - 1), split_f + 2),
                    constraint_to_release=cid,
                )
            )
        else:
            is_elastic = tracks.detected_compression_peak is not None
            const_kind = ConstitutiveKind.ELASTIC_SOLID if is_elastic else ConstitutiveKind.RIGID
            stiffness = StiffnessTier.SOFT if is_elastic else StiffnessTier.STIFF
            for idx, (entity_id, nodes) in enumerate(sorted(parts.parts_by_entity.items())):
                entity_parts = [
                    PartSpec(
                        part_id=node.part_id,
                        label=node.label,
                        constitutive=const_kind,
                        interface=InterfaceKind.CONVEX_HULL,
                        stiffness_tier=stiffness,
                        primitive=node.primitive,
                        mesh_path=node.mesh_path,
                        size_m=node.size_m,
                        local_offset_m=node.local_offset_m,
                        continuum=ContinuumPartSpec(dim=3) if is_elastic else None,
                    )
                    for node in nodes
                ]
                entities.append(
                    EntitySpec(
                        entity_id=entity_id,
                        label=entity_id,
                        topology=TopologyKind.INTACT,
                        forcing=ForcingKind.AUTONOMOUS,
                        observability=ObservabilityKind.FULLY_VISIBLE,
                        parts=entity_parts,
                        keyframes=[
                            KeyframePose(
                                frame_idx=0,
                                position=(idx * 0.14, 0.0, floor_z + 0.08),
                            )
                        ],
                    )
                )

        if not entities:
            entities.append(
                EntitySpec(
                    entity_id="entity_0",
                    label="primary",
                    parts=[PartSpec(part_id="entity_0_body", label="body")],
                    keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, floor_z + 0.08))],
                )
            )

        return FactorizedSceneIR(
            case_token=token,
            num_frames=case.num_frames,
            floor_z_m=floor_z,
            entities=entities,
            constraints=constraints,
            handover_windows=windows,
            reasoner_tag=self.capability.plugin_id,
        )

    def refine(
        self,
        ir: FactorizedSceneIR,
        diagnostics: PhysicsDiagnostics,
        round_idx: int,
    ) -> tuple[FactorizedSceneIR, list[str]]:
        """Apply deterministic diagnostic revisions (e.g., toggle H_cav or soften stiffness)."""
        changes: list[str] = []
        updated_entities: list[EntitySpec] = []
        for entity in ir.entities:
            updated_parts: list[PartSpec] = []
            for part in entity.parts:
                next_part = part
                if diagnostics.cavity_conflict_detected and part.hollow_shell is None:
                    next_part = next_part.model_copy(
                        update={
                            "interface": InterfaceKind.HOLLOW_CAVITY,
                            "hollow_shell": HollowShellSpec(
                                container_part_id=part.part_id,
                                occupant_entity_id=ir.entities[-1].entity_id,
                            ),
                        }
                    )
                    changes.append(f"round {round_idx}: enabled hollow_shell on {part.part_id}")
                elif (
                    diagnostics.scale_normalized_max_pen > 0.08
                    and part.constitutive == ConstitutiveKind.ELASTIC_SOLID
                    and part.continuum is not None
                ):
                    next_part = next_part.model_copy(
                        update={
                            "continuum": part.continuum.model_copy(
                                update={"young_modulus_pa": part.continuum.young_modulus_pa * 1.5}
                            )
                        }
                    )
                    changes.append(f"round {round_idx}: stiffened continuum on {part.part_id}")
                updated_parts.append(next_part)
            updated_entities.append(entity.model_copy(update={"parts": updated_parts}))
        return ir.model_copy(update={"entities": updated_entities}), changes


@dataclass
class VlmFactorizedReasoner:
    """OpenAI-compatible VLM reasoner supporting closed-loop diagnostic revision."""

    client: OpenAICompatVlmClient

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="vlm_factorized",
            slot="reasoner",
            supports_iterative_refine=True,
        )

    def propose(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        parts: MultiGranularityPartGraph,
        *,
        depth: CameraDepthBundle | None = None,
        cutoff_frame: int | None = None,
    ) -> FactorizedSceneIR:
        _ = (tracks, parts, depth)
        return self.client.propose_ir(case, cutoff_frame=cutoff_frame)

    def refine(
        self,
        ir: FactorizedSceneIR,
        diagnostics: PhysicsDiagnostics,
        round_idx: int,
    ) -> tuple[FactorizedSceneIR, list[str]]:
        revised = self.client.refine_ir(ir, diagnostics, round_idx=round_idx)
        return revised, [f"round {round_idx}: vlm diagnostic revision"]


def build_slot_capabilities() -> dict[str, SlotCapabilitySpec]:
    """Return canonical capability declarations for all built-in tool plugin IDs."""
    specs = [
        AlphaConnectedComponentTracker().capability,
        Sam2BidirectionalTracker(plugin_name="sam2_bidir").capability,
        Sam2BidirectionalTracker(plugin_name="sam3").capability,
        CanonicalFloorDepthEstimator().capability,
        MoGeMetricDepthEstimator().capability,
        ProceduralProxyLifter().capability,
        Hunyuan3DLifter().capability,
        Sam3DObjectsLifter().capability,
        PassthroughPartDecomposer().capability,
        PartFieldDecomposer().capability,
        HeuristicFactorizedReasoner().capability,
        SlotCapabilitySpec(
            plugin_id="vlm_factorized",
            slot="reasoner",
            supports_iterative_refine=True,
        ),
        SlotCapabilitySpec(
            plugin_id="mujoco_egl",
            slot="visual_renderer",
            supports_offscreen_render=True,
        ),
        SlotCapabilitySpec(
            plugin_id="blender_4_2",
            slot="visual_renderer",
            supports_offscreen_render=True,
        ),
    ]
    return {spec.plugin_id: spec for spec in specs}
