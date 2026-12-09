"""Factorized scene reasoners (offline deterministic baseline and VLM refiner)."""

from __future__ import annotations

from dataclasses import dataclass

from real2sim_layered.schemas import (
    CameraDepthBundle,
    ConstitutiveKind,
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
    PartGeometryNode,
    PartSpec,
    PhysicsDiagnostics,
    SlotCapabilitySpec,
    StiffnessTier,
    TopologyKind,
)
from real2sim_layered.tools.depth_moge import MoGe2DepthEstimator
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
from real2sim_layered.tools.pose_6dof import IdentityPoseTracker, NativeSo3PoseTracker
from real2sim_layered.tools.sam2_tracker import GroundedSam2Tracker
from real2sim_layered.tools.trackers import (
    AlphaConnectedComponentTracker,
    Sam2BidirectionalTracker,
)
from real2sim_layered.tools.vlm import (
    OpenAICompatVlmClient,
    _ground_keyframes_from_depth,
    _normalize_ir_mechanics,
    annotate_ir_support_states,
)


def _mechanical_parts(nodes: list[PartGeometryNode], *, elastic: bool = False) -> list[PartSpec]:
    return [
        PartSpec(
            part_id=node.part_id,
            label=node.label,
            constitutive=ConstitutiveKind.ELASTIC_SOLID if elastic else ConstitutiveKind.RIGID,
            interface=InterfaceKind.CONVEX_HULL,
            stiffness_tier=StiffnessTier.SOFT if elastic else StiffnessTier.STIFF,
            primitive=node.primitive,
            mesh_path=node.mesh_path,
            texture_path=node.texture_path,
            collision_mesh_paths=node.collision_mesh_paths,
            rgba=node.mean_rgba,
            size_m=node.size_m,
            local_offset_m=node.local_offset_m,
        )
        for node in nodes
    ]


def _tracked_keyframes(
    entity: EntitySpec,
    case: MvoikCase,
    tracks: InstanceTrackBundle,
    visible_frames: int,
    floor_z: float,
) -> list[KeyframePose]:
    """Map normalized pixel centroids into canonical tabletop frustum above floor_z."""
    centroids = tracks.centroids_px_by_instance.get(entity.entity_id)
    if centroids is None:
        return entity.keyframes
    half_z = max((part.size_m[2] for part in entity.parts), default=0.06) * 0.5
    z_floor_clear = floor_z + half_z + 0.005
    return [
        KeyframePose(
            frame_idx=frame,
            position=(
                (center_x / case.width - 0.5) * 0.56,
                0.0,
                z_floor_clear + max(0.0, min(1.0, 1.0 - center_y / case.height)) * 0.34,
            ),
        )
        for frame, (center_x, center_y) in zip(tracks.frame_indices, centroids, strict=True)
        if 0 <= frame < visible_frames
    ]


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
        if cutoff_frame is not None and cutoff_frame < 1:
            raise ValueError("cutoff_frame must be positive")
        visible_frames = min(tracks.cutoff_frame, case.num_frames, len(case.input_frames))
        if cutoff_frame is not None:
            visible_frames = min(visible_frames, cutoff_frame)
        if visible_frames < 1:
            raise ValueError("MvoikCase has no visible input frames within cutoff_frame")
        floor_z = depth.floor_z_m if depth is not None else 0.0
        token = anonymize_case_token(case.case_id)
        entities: list[EntitySpec] = []
        constraints: list[MechanicsConstraintSpec] = []
        windows: list[HandoverWindow] = []

        if (
            tracks.detected_split_frame is not None
            and 0 <= tracks.detected_split_frame < visible_frames
        ):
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
            left_parts = _mechanical_parts(parts.parts_by_entity.get("obj_left", [])) or [left_part]
            right_parts = _mechanical_parts(parts.parts_by_entity.get("obj_right", [])) or [
                right_part
            ]
            entities.extend(
                [
                    EntitySpec(
                        entity_id="obj_left",
                        label="split_child_left",
                        topology=TopologyKind.FISSION_SPLIT,
                        forcing=ForcingKind.AUTONOMOUS,
                        split_parent_id="obj_parent",
                        parts=left_parts,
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
                        parts=right_parts,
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
                    part_a=left_parts[0].part_id,
                    part_b=right_parts[0].part_id,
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
            is_elastic = (
                tracks.detected_compression_peak is not None
                and 0 <= tracks.detected_compression_peak < visible_frames
            )
            for idx, (entity_id, nodes) in enumerate(sorted(parts.parts_by_entity.items())):
                entity_parts = _mechanical_parts(nodes, elastic=is_elastic)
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

        for entity in entities:
            entity.keyframes = _tracked_keyframes(entity, case, tracks, visible_frames, floor_z)

        ir = FactorizedSceneIR(
            case_token=token,
            num_frames=case.num_frames,
            fps=case.fps,
            floor_z_m=floor_z,
            entities=entities,
            constraints=constraints,
            handover_windows=windows,
            reasoner_tag=self.capability.plugin_id,
        )
        grounded = _ground_keyframes_from_depth(ir, depth)
        return annotate_ir_support_states(_normalize_ir_mechanics(grounded), depth)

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
                    diagnostics.flex_scale_normalized_max_pen > 0.2
                    and part.constitutive == ConstitutiveKind.ELASTIC_SOLID
                    and part.mechanical_domain is not None
                ):
                    next_part = next_part.model_copy(
                        update={
                            "mechanical_domain": part.mechanical_domain.model_copy(
                                update={
                                    "young_modulus_pa": part.mechanical_domain.young_modulus_pa
                                    * 1.5
                                }
                            )
                        }
                    )
                    changes.append(f"round {round_idx}: stiffened material on {part.part_id}")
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
        return self.client.propose_ir(
            case, tracks=tracks, parts=parts, depth=depth, cutoff_frame=cutoff_frame
        )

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
        GroundedSam2Tracker().capability,
        Sam2BidirectionalTracker(plugin_name="sam2_bidir").capability,
        Sam2BidirectionalTracker(plugin_name="sam3").capability,
        CanonicalFloorDepthEstimator().capability,
        MoGeMetricDepthEstimator().capability,
        MoGe2DepthEstimator().capability,
        ProceduralProxyLifter().capability,
        Hunyuan3DLifter().capability,
        Hunyuan3DLifter(model_variant="full", enable_paint=True).capability,
        Sam3DObjectsLifter().capability,
        PassthroughPartDecomposer().capability,
        PartFieldDecomposer().capability,
        IdentityPoseTracker().capability,
        NativeSo3PoseTracker().capability,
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
