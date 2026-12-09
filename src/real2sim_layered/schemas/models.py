"""Pure domain base models: dataset metadata, cameras, visual metrics, and perception bundles."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Vec3 = tuple[float, float, float]
QuatWxyz = tuple[float, float, float, float]
RgbaColor = tuple[float, float, float, float]
PrimitiveKind = Literal["box", "sphere", "cylinder", "capsule"]


class PhysicalRegime(StrEnum):
    """External MVOIK-4D evaluation strata (never used as internal routing labels)."""

    RIGID = "rigid"
    OCCLUDED_KINEMATIC = "occluded_kinematic"
    DEFORMABLE = "deformable"
    TOPOLOGICAL_SPLIT = "topological_split"
    MULTIPHYSICS_OOD = "multiphysics_ood"


class MvoikCase(BaseModel):
    """Metadata and frame paths for one MVOIK-4D interaction clip."""

    case_id: str
    split: str = "with_gt"
    regime: PhysicalRegime
    input_dir: Path
    eval_gt_dir: Path
    input_frames: list[Path]
    eval_views: dict[str, list[Path]]
    gt_ply_frames: list[Path] = Field(default_factory=list)
    fps: float = Field(default=10.0, gt=0.0)
    num_frames: int = Field(ge=1)
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class ObservationScope(BaseModel):
    """Leak-free inference-only view exposing whitelisted visible frames without GT paths."""

    case_token: str
    visible_frame_paths: list[Path] = Field(min_length=1)
    visible_frame_count: int = Field(ge=1)
    fps: float = Field(default=10.0, gt=0.0)
    prefix_sha256: str = ""
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class EvaluationBundle(BaseModel):
    """Post-inference evaluation ground truth strictly separated from ObservationScope."""

    case_id: str
    regime: PhysicalRegime
    eval_views: dict[str, list[Path]] = Field(default_factory=dict)
    gt_ply_frames: list[Path] = Field(default_factory=list)


class Geometry3DMetrics(BaseModel):
    """Viewpoint-independent 3D geometry accuracy metrics against GT point clouds."""

    chamfer_l2_norm: float = Field(ge=0.0)
    fscore_5pct: float = Field(ge=0.0, le=1.0)
    fscore_10pct: float = Field(ge=0.0, le=1.0)
    dynamic_centroid_drift_norm: float = Field(default=0.0, ge=0.0)
    frame0_align_chamfer: float = Field(default=0.0, ge=0.0)
    num_frames: int = Field(ge=1)


class ProbeCaseSpec(BaseModel):
    """One case entry in the cross-regime probe manifest."""

    case_id: str
    regime: PhysicalRegime
    rationale: str


class ProbeManifest(BaseModel):
    """Canonical cross-regime probe split for rapid iteration."""

    name: str = "mvoik4d_with_gt_probe"
    split: str = "with_gt"
    cases: list[ProbeCaseSpec]


class CameraSpec(BaseModel):
    """Pinhole camera pose and intrinsics for rendering and projection."""

    name: str
    position: Vec3
    target: Vec3 = (0.0, 0.0, 0.08)
    up: Vec3 = (0.0, 0.0, 1.0)
    fov_deg: float = Field(default=45.0, gt=5.0, lt=160.0)
    width: int = Field(default=320, ge=32)
    height: int = Field(default=240, ge=32)


class KeyframePose(BaseModel):
    """One timed 3D pose keyframe for a scene entity or part."""

    frame_idx: int = Field(ge=0)
    position: Vec3
    quat_wxyz: QuatWxyz = (1.0, 0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)


class ViewVisualMetrics(BaseModel):
    """Aggregated visual metrics for one evaluation camera viewpoint."""

    view_name: str
    num_frames: int = Field(ge=1)
    silhouette_iou: float = Field(ge=0.0, le=1.0)
    masked_psnr_db: float
    masked_mae: float = Field(ge=0.0)
    patch_cosine_sim: float = Field(ge=-1.0, le=1.0)
    masked_ssim: float | None = Field(default=None, ge=-1.0, le=1.0)
    masked_lpips: float | None = Field(default=None, ge=0.0)


class VisualMetrics(BaseModel):
    """Multi-view aggregated visual fidelity metrics."""

    mean_silhouette_iou: float = Field(ge=0.0, le=1.0)
    mean_masked_psnr_db: float
    mean_masked_mae: float = Field(ge=0.0)
    mean_patch_cosine_sim: float = Field(ge=-1.0, le=1.0)
    mean_masked_ssim: float | None = Field(default=None, ge=-1.0, le=1.0)
    mean_masked_lpips: float | None = Field(default=None, ge=0.0)
    per_view: list[ViewVisualMetrics] = Field(default_factory=list)


class SupportState(StrEnum):
    """Tri-state physical support evidence (never conflates unknown with disproved)."""

    OBSERVED = "observed"
    DISPROVED = "disproved"
    UNKNOWN = "unknown"


class SupportEvidence(BaseModel):
    """Observation-backed support state for one tracked instance."""

    state: SupportState = SupportState.UNKNOWN
    source: str = "unspecified"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    supporting_entity_id: str | None = None
    surface_z_m: float | None = None
    notes: str = ""


class InstanceProvenance(StrEnum):
    """How a tracked instance entered the scene graph."""

    SEEDED = "seeded"
    REVEALED = "revealed"
    SPLIT_CHILD = "split_child"
    RESIDUAL_CANDIDATE = "residual_candidate"


class CandidateTrackEvidence(BaseModel):
    """Admission record for a residual foreground discovery candidate."""

    candidate_id: str
    provenance: InstanceProvenance = InstanceProvenance.RESIDUAL_CANDIDATE
    first_frame: int = Field(default=0, ge=0)
    last_frame: int = Field(default=0, ge=0)
    visible_frame_count: int = Field(default=0, ge=0)
    max_area_px: int = Field(default=0, ge=0)
    boundary_contact_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    parent_entity_id: str | None = None
    confirmed: bool = False
    reason: str = ""


class StageCacheManifest(BaseModel):
    """Runtime layered stage cache manifest (separate from trained ArtifactManifest)."""

    manifest_version: int = Field(default=1, ge=1)
    stage: Literal["tracks", "depth", "raw_generation", "canonical_assets", "pose", "collision"]
    input_digest: str
    algo_version: str
    upstream_digests: dict[str, str] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)


class InstanceTrackBundle(BaseModel):
    """Temporal instance mask tracking output from a MaskTracker plugin."""

    cutoff_frame: int = Field(ge=1)
    frame_indices: list[int] = Field(default_factory=list)
    instance_ids: list[str] = Field(default_factory=list)
    visibility_by_instance: dict[str, list[float]] = Field(default_factory=dict)
    area_ratio_by_instance: dict[str, list[float]] = Field(default_factory=dict)
    mean_flow_mag: list[float] = Field(default_factory=list)
    contact_proximity_px: list[float] = Field(default_factory=list)
    detected_split_frame: int | None = None
    detected_compression_peak: int | None = None
    anomalous_occlusion_pairs: list[tuple[str, str]] = Field(default_factory=list)
    centroids_px_by_instance: dict[str, list[tuple[float, float]]] = Field(default_factory=dict)
    cropped_rgba_paths: dict[str, Path] = Field(default_factory=dict)
    labels_by_instance: dict[str, str] = Field(default_factory=dict)
    mask_paths_by_instance: dict[str, dict[int, Path]] = Field(default_factory=dict)
    best_frame_by_instance: dict[str, int] = Field(default_factory=dict)
    first_visible_frame_by_instance: dict[str, int] = Field(default_factory=dict)
    split_parent_by_instance: dict[str, str] = Field(default_factory=dict)
    crop_occlusion_ratio_by_instance: dict[str, float] = Field(default_factory=dict)
    multi_crop_paths_by_instance: dict[str, list[Path]] = Field(default_factory=dict)
    provenance_by_instance: dict[str, InstanceProvenance] = Field(default_factory=dict)
    unconfirmed_candidates: list[CandidateTrackEvidence] = Field(default_factory=list)
    tracker_id: str = "unspecified"


class CameraDepthBundle(BaseModel):
    """Estimated camera parameters, metric scale, and floor plane from DepthCamera plugin."""

    estimator_id: str
    metric_scale: bool = True
    floor_z_m: float = 0.0
    floor_normal: Vec3 = (0.0, 0.0, 1.0)
    floor_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    camera: CameraSpec = Field(
        default_factory=lambda: CameraSpec(name="input", position=(0.0, -1.2, 0.55))
    )
    depth_stats_m: dict[str, tuple[float, float]] = Field(default_factory=dict)
    positions_3d_by_instance: dict[str, list[tuple[int, Vec3]]] = Field(default_factory=dict)
    orientations_3d_by_instance: dict[str, list[tuple[int, QuatWxyz]]] = Field(default_factory=dict)
    pose_confidence_by_instance: dict[str, list[tuple[int, float]]] = Field(default_factory=dict)
    sizes_3d_by_instance: dict[str, Vec3] = Field(default_factory=dict)
    pointcloud_paths_by_instance: dict[str, Path] = Field(default_factory=dict)
    depth_map_paths_by_frame: dict[int, Path] = Field(default_factory=dict)
    normal_map_paths_by_frame: dict[int, Path] = Field(default_factory=dict)
    support_evidence_by_instance: dict[str, SupportEvidence] = Field(default_factory=dict)


class LiftedAssetRecord(BaseModel):
    """One 3D asset lifted for an entity in canonical local coordinates."""

    entity_id: str
    mesh_path: Path | None = None
    texture_path: Path | None = None
    collision_mesh_paths: list[Path] = Field(default_factory=list)
    mean_rgba: RgbaColor = (0.45, 0.55, 0.65, 1.0)
    primitive_fallback: PrimitiveKind = "box"
    size_m: Vec3 = (0.08, 0.08, 0.08)
    front_surface_offset_m: float = 0.0
    mesh_is_watertight: bool = True
    canonical_axes_tag: str = "z_up_canonical"
    raw_mesh_path: Path | None = None
    raw_generation_sha256: str | None = None
    scene_position: Vec3 | None = None
    scene_quat_wxyz: QuatWxyz | None = None
    pre_segmented_part_paths: dict[str, Path] = Field(default_factory=dict)


class LiftedAssetBundle(BaseModel):
    """Collection of lifted 3D assets from an AssetLifter plugin."""

    lifter_id: str
    provides_scene_pose: bool = False
    provides_parts: bool = False
    assets: dict[str, LiftedAssetRecord] = Field(default_factory=dict)


class PartGeometryNode(BaseModel):
    """One mechanical part node in a multi-granularity decomposition."""

    part_id: str
    entity_id: str
    label: str
    mesh_path: Path | None = None
    texture_path: Path | None = None
    collision_mesh_paths: list[Path] = Field(default_factory=list)
    mean_rgba: RgbaColor = (0.45, 0.55, 0.65, 1.0)
    primitive: PrimitiveKind = "box"
    size_m: Vec3 = (0.06, 0.06, 0.06)
    local_offset_m: Vec3 = (0.0, 0.0, 0.0)


class MultiGranularityPartGraph(BaseModel):
    """Entity -> Part decomposition with contact adjacency across sibling parts."""

    decomposer_id: str
    parts_by_entity: dict[str, list[PartGeometryNode]] = Field(default_factory=dict)
    internal_adjacency: list[tuple[str, str]] = Field(default_factory=list)
