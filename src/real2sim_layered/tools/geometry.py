"""Depth/camera estimators, 3D asset lifters, and multi-granularity part decomposers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from real2sim_layered.schemas import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    LiftedAssetBundle,
    LiftedAssetRecord,
    MultiGranularityPartGraph,
    MvoikCase,
    PartGeometryNode,
    SlotCapabilitySpec,
)

# ---------------------------------------------------------------------------
# Depth & Camera Estimators
# ---------------------------------------------------------------------------


@dataclass
class CanonicalFloorDepthEstimator:
    """Deterministic canonical floor/camera estimator for offline CPU smoke tests."""

    floor_z_m: float = 0.0

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="canonical_floor",
            slot="depth_camera",
            metric_scale=True,
        )

    def estimate(self, case: MvoikCase, *, cutoff_frame: int | None = None) -> CameraDepthBundle:
        _ = (case, cutoff_frame)
        return CameraDepthBundle(
            estimator_id=self.capability.plugin_id,
            metric_scale=True,
            floor_z_m=self.floor_z_m,
            camera=CameraSpec(name="input", position=(0.0, -1.2, 0.55)),
        )


@dataclass
class MoGeMetricDepthEstimator:
    """Capability-declared metric depth & intrinsics estimator (MoGe / Depth Anything)."""

    checkpoint_path: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="moge_metric",
            slot="depth_camera",
            metric_scale=True,
        )

    def estimate(self, case: MvoikCase, *, cutoff_frame: int | None = None) -> CameraDepthBundle:
        _ = (case, cutoff_frame)
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            raise RuntimeError("MoGe metric depth estimator requires a bound checkpoint path.")
        raise NotImplementedError("GPU MoGe inference executes on the cluster worker node.")


# ---------------------------------------------------------------------------
# 3D Asset Lifters (Generic Slot: Procedural / Hunyuan3D-2 / SAM 3D Objects)
# ---------------------------------------------------------------------------


@dataclass
class ProceduralProxyLifter:
    """Lightweight offline primitive proxy lifter with canonical placement."""

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="procedural_proxy",
            slot="asset_lifter",
            provides_scene_pose=False,
            provides_parts=False,
            handles_occlusion=False,
        )

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle:
        _ = case
        floor_z = depth.floor_z_m if depth is not None else 0.0
        ids = tracks.instance_ids or ["entity_0"]
        assets: dict[str, LiftedAssetRecord] = {}
        for idx, entity_id in enumerate(ids):
            x_off = (idx - 0.5 * (len(ids) - 1)) * 0.14
            assets[entity_id] = LiftedAssetRecord(
                entity_id=entity_id,
                primitive_fallback="box",
                size_m=(0.05, 0.05, 0.05),
                scene_position=(x_off, 0.0, floor_z + 0.06),
            )
        return LiftedAssetBundle(
            lifter_id=self.capability.plugin_id,
            provides_scene_pose=False,
            provides_parts=False,
            assets=assets,
        )


@dataclass
class Hunyuan3DLifter:
    """Isolated-crop 3D mesh lifter (provides_scene_pose=False; requires depth/pose aligner)."""

    repo_dir: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="hunyuan3d_2",
            slot="asset_lifter",
            provides_scene_pose=False,
            provides_parts=False,
            handles_occlusion=False,
        )

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle:
        _ = (case, tracks)
        if depth is None:
            raise ValueError(
                "hunyuan3d_2 requires a CameraDepthBundle for 3D pose/scale alignment."
            )
        if self.repo_dir is None or not self.repo_dir.exists():
            raise RuntimeError("hunyuan3d_2 requires a bound HUNYUAN3D_DIR checkout.")
        raise NotImplementedError("GPU Hunyuan3D-2 lifting executes on the cluster worker node.")


@dataclass
class Sam3DObjectsLifter:
    """Scene-contextual 3D lifter (provides_scene_pose=True; skips heuristic pose aligner)."""

    checkpoint_dir: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="sam3d_objects",
            slot="asset_lifter",
            provides_scene_pose=True,
            provides_parts=False,
            handles_occlusion=True,
        )

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle:
        _ = (case, tracks, depth)
        if self.checkpoint_dir is None or not self.checkpoint_dir.exists():
            raise RuntimeError(
                "sam3d_objects requires a bound SAM 3D Objects checkpoint directory."
            )
        raise NotImplementedError("GPU SAM 3D Objects lifting executes on the cluster worker node.")


# ---------------------------------------------------------------------------
# Multi-Granularity Part Decomposers (Passthrough / PartField)
# ---------------------------------------------------------------------------


@dataclass
class PassthroughPartDecomposer:
    """Maps each lifted entity (or pre-segmented parts) directly into a PartGraph."""

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="passthrough",
            slot="part_decomposer",
            provides_parts=True,
        )

    def decompose(self, assets: LiftedAssetBundle) -> MultiGranularityPartGraph:
        parts_by_entity: dict[str, list[PartGeometryNode]] = {}
        adjacency: list[tuple[str, str]] = []
        for entity_id, rec in assets.assets.items():
            if rec.pre_segmented_part_paths:
                nodes = [
                    PartGeometryNode(
                        part_id=f"{entity_id}_{name}",
                        entity_id=entity_id,
                        label=name,
                        mesh_path=mesh_path,
                        primitive=rec.primitive_fallback,
                        size_m=rec.size_m,
                    )
                    for name, mesh_path in sorted(rec.pre_segmented_part_paths.items())
                ]
                parts_by_entity[entity_id] = nodes
                adjacency.extend((nodes[0].part_id, node.part_id) for node in nodes[1:])
            else:
                parts_by_entity[entity_id] = [
                    PartGeometryNode(
                        part_id=f"{entity_id}_body",
                        entity_id=entity_id,
                        label=entity_id,
                        mesh_path=rec.mesh_path,
                        primitive=rec.primitive_fallback,
                        size_m=rec.size_m,
                    )
                ]
        return MultiGranularityPartGraph(
            decomposer_id=self.capability.plugin_id,
            parts_by_entity=parts_by_entity,
            internal_adjacency=adjacency,
        )


@dataclass
class PartFieldDecomposer:
    """Feedforward 3D feature-field multi-granularity decomposer (NVIDIA PartField)."""

    checkpoint_path: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="partfield",
            slot="part_decomposer",
            provides_parts=True,
        )

    def decompose(self, assets: LiftedAssetBundle) -> MultiGranularityPartGraph:
        _ = assets
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            raise RuntimeError("partfield requires a bound PartField checkpoint path.")
        raise NotImplementedError(
            "GPU PartField decomposition executes on the cluster worker node."
        )
