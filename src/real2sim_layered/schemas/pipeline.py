"""Capability-declared pipeline slots, checkpoint lock manifests, and backend protocols."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field

from real2sim_layered.schemas.ir import (
    IR_SCHEMA_VERSION,
    RUNTIME_CONTRACT_VERSION,
    ActivationMode,
    ConstitutiveKind,
    FactorizedSceneIR,
    HandoverState,
    MechanicsConstraintKind,
    PhysicsDiagnostics,
    SurgeryOutcome,
)
from real2sim_layered.schemas.models import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    LiftedAssetBundle,
    MultiGranularityPartGraph,
    MvoikCase,
    QuatWxyz,
    Vec3,
)


class SlotCapabilitySpec(BaseModel):
    """Explicit capability declaration for a non-physics pipeline plugin slot."""

    plugin_id: str
    slot: Literal[
        "mask_tracker",
        "depth_camera",
        "asset_lifter",
        "part_decomposer",
        "pose_tracker",
        "reasoner",
        "visual_renderer",
    ]
    provides_instance_id: bool = False
    provides_scene_pose: bool = False
    provides_6dof_pose: bool = False
    provides_parts: bool = False
    handles_occlusion: bool = False
    metric_scale: bool = False
    supports_iterative_refine: bool = False
    supports_offscreen_render: bool = False


class BackendCapabilitySpec(BaseModel):
    """Explicit capability matrix declared by each physics backend plugin."""

    backend_id: str
    supported_constitutive: frozenset[ConstitutiveKind]
    supported_constraints: frozenset[MechanicsConstraintKind]
    supports_snapshot_restore: bool = True
    supports_runtime_constraint_toggle: bool = True
    supports_contact_exclusion: bool = True
    supports_state_injection: bool = True
    supports_distance_query_rigid: bool = True
    supports_distance_query_continuum: bool = False
    supports_continuum_state_injection: bool = False
    supports_continuum_loaded_handover: bool = False
    supports_nonplanar_interface: bool = False
    supports_dynamic_events: bool = False
    supports_offscreen_render: bool = False
    supports_shadow_pass: bool = False
    supports_debug_passes: bool = False
    differentiable: bool = False

    def missing_for(
        self, ir: FactorizedSceneIR
    ) -> tuple[frozenset[ConstitutiveKind], frozenset[MechanicsConstraintKind]]:
        """Return (missing_constitutive, missing_constraints) required by `ir`."""
        req_const, req_cons = ir.required_capabilities()
        return (
            req_const - self.supported_constitutive,
            req_cons - self.supported_constraints,
        )


class ArtifactManifest(BaseModel):
    """Self-describing compatibility lock written alongside every trained checkpoint."""

    schema_version: int = Field(default=1, ge=1)
    slot: Literal["reasoner", "mask_tracker", "asset_lifter", "part_decomposer"]
    base_model_id: str
    ir_schema_version: int = Field(default=IR_SCHEMA_VERSION, ge=1)
    axes_taxonomy_sha256: str
    prompt_template_sha256: str | None = None
    input_feature_spec: str
    hard_requires: dict[str, bool | str] = Field(default_factory=dict)
    trained_with: dict[str, str] = Field(default_factory=dict)
    eval_benchmarks_excluded: list[str] = Field(default_factory=lambda: ["MVOIK-4D"])


class ReasonerProfile(BaseModel):
    """Explicit reasoner configuration with optional checkpoint binding."""

    plugin_id: str
    model_id: str | None = None
    max_refinement_rounds: int = Field(default=2, ge=0, le=5)
    checkpoint_dir: Path | None = None


class PipelineProfile(BaseModel):
    """Explicit, zero-default end-to-end pipeline configuration."""

    profile_name: str
    mask_tracker: str
    depth_camera: str | None = None
    asset_lifter: str
    part_decomposer: str
    pose_tracker: str = "identity"
    reasoner: ReasonerProfile
    physics_backend: str = Field(min_length=1)
    visual_renderer: str
    allow_plugin_shift: bool = False
    on_unsupported_capability: Literal["fail_closed", "abstain_ood"] = "abstain_ood"


class CavityApproxPolicy(BaseModel):
    """Bounded collision-proxy approximation budget for open hollow-shell containers."""

    policy_version: str = "radial_prism_v1"
    max_wall_primitives: int = Field(default=48, ge=4, le=128)
    radial_sectors: int = Field(default=16, ge=4, le=64)
    height_bands: int = Field(default=2, ge=1, le=8)
    max_cache_entries: int = Field(default=128, ge=1)


class CavityCarveResult(BaseModel):
    """Structured budget and fidelity summary for bounded hollow-container carving."""

    cache_key: str
    policy_version: str
    primitive_count: int = Field(ge=0)
    within_budget: bool
    opening_preserved: bool
    fallback_used: bool = False
    failure_reason: str = ""


class CommittedRecheckResult(BaseModel):
    """Verification result after re-simulating the final committed mixed-mode IR."""

    ir: FactorizedSceneIR
    committed_modes: dict[str, ActivationMode] = Field(default_factory=dict)
    diagnostics: PhysicsDiagnostics | None = None
    consistent: bool = True
    downgraded_entities: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class TimeInterval(BaseModel):
    """Closed physical time interval [start_s, end_s] for pure read-only diagnostics."""

    start_s: float = Field(default=0.0, ge=0.0)
    end_s: float = Field(default=0.0, ge=0.0)


class AdvanceResult(BaseModel):
    """Outcome of advancing a physics session to a target physical timestamp."""

    requested_time_s: float = Field(ge=0.0)
    reached_time_s: float = Field(ge=0.0)
    steps_taken: int = Field(default=0, ge=0)
    stable: bool = True


class DistanceStatus(StrEnum):
    """Explicit fidelity classification for backend signed-distance queries."""

    EXACT = "exact"
    BOUNDED = "bounded"
    UNSUPPORTED = "unsupported"


class DistanceQuery(BaseModel):
    """Engine-agnostic signed-distance probe between two mechanical parts."""

    part_a: str
    part_b: str
    time_s: float = Field(default=0.0, ge=0.0)
    candidate_pos_a: Vec3 | None = None
    candidate_quat_a: QuatWxyz | None = None


class DistanceResult(BaseModel):
    """Structured signed-distance result (never uses inf to masquerade missing geometry)."""

    status: DistanceStatus
    distance_m: float | None = None
    tolerance_m: float = Field(default=0.0, ge=0.0)
    note: str = ""


class BackendArtifact(BaseModel):
    """Engine-agnostic serialized backend artifact replacing hardcoded MJCF paths."""

    name: str
    media_type: str = "text/plain"
    content: str
    runtime_contract_version: int = Field(default=RUNTIME_CONTRACT_VERSION, ge=1)


@dataclass(frozen=True)
class RenderPassBundle:
    """Separated foreground RGBA and physical shadow transmittance passes per view."""

    foreground_rgba: dict[str, list[np.ndarray]] = field(default_factory=dict)
    shadow_transmittance: dict[str, list[np.ndarray]] = field(default_factory=dict)


class PreflightOutcome(StrEnum):
    """Three-state startup compatibility gate outcome."""

    PASS = "PASS"
    WARN_SHIFT = "WARN_SHIFT"
    BLOCK = "BLOCK"


class PreflightReport(BaseModel):
    """Structured result of startup wiring and checkpoint manifest verification."""

    outcome: PreflightOutcome
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    skip_pose_aligner: bool = False


# ---------------------------------------------------------------------------
# Uniform Plugin & Runtime Protocols
# ---------------------------------------------------------------------------


class MaskTrackerProtocol(Protocol):
    @property
    def capability(self) -> SlotCapabilitySpec: ...

    def track(
        self, case: MvoikCase, *, cutoff_frame: int | None = None, max_frames: int = 12
    ) -> InstanceTrackBundle: ...


class DepthCameraProtocol(Protocol):
    @property
    def capability(self) -> SlotCapabilitySpec: ...

    def estimate(
        self, case: MvoikCase, *, cutoff_frame: int | None = None
    ) -> CameraDepthBundle: ...


class AssetLifterProtocol(Protocol):
    @property
    def capability(self) -> SlotCapabilitySpec: ...

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle: ...


class PartDecomposerProtocol(Protocol):
    @property
    def capability(self) -> SlotCapabilitySpec: ...

    def decompose(self, assets: LiftedAssetBundle) -> MultiGranularityPartGraph: ...


class PoseTrackerProtocol(Protocol):
    """Engine-agnostic Stage 2.5 6-DoF pose estimation & tracking plugin."""

    @property
    def capability(self) -> SlotCapabilitySpec: ...

    def track_poses(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle,
        assets: LiftedAssetBundle,
        *,
        cutoff_frame: int | None = None,
    ) -> CameraDepthBundle: ...


class FactorizedReasonerProtocol(Protocol):
    @property
    def capability(self) -> SlotCapabilitySpec: ...

    def propose(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        parts: MultiGranularityPartGraph,
        *,
        depth: CameraDepthBundle | None = None,
        cutoff_frame: int | None = None,
    ) -> FactorizedSceneIR: ...

    def refine(
        self,
        ir: FactorizedSceneIR,
        diagnostics: PhysicsDiagnostics,
        round_idx: int,
    ) -> tuple[FactorizedSceneIR, list[str]]: ...


class PhysicsSessionProtocol(Protocol):
    """Runtime execution handle for a compiled FactorizedSceneIR inside a physics backend."""

    @property
    def backend_id(self) -> str: ...

    @property
    def time_s(self) -> float: ...

    def advance_to(self, time_s: float) -> AdvanceResult: ...

    def step(self, num_steps: int = 1) -> None: ...

    def snapshot(self) -> Any: ...

    def restore(self, snap: Any) -> None: ...

    def set_constraint_active(self, constraint_id: str, active: bool) -> None: ...

    def set_pair_collision(self, part_a: str, part_b: str, enabled: bool) -> None: ...

    def pair_signed_distance(self, part_a: str, part_b: str) -> float: ...

    def probe_distance(self, query: DistanceQuery) -> DistanceResult: ...

    def inject_state(self, state: HandoverState) -> None: ...

    def read_diagnostics(self, num_steps: int) -> PhysicsDiagnostics: ...

    def export_artifacts(self) -> tuple[BackendArtifact, ...]: ...

    def render_views(
        self, cameras: list[CameraSpec], frame_indices: list[int]
    ) -> dict[str, list[np.ndarray]]: ...


class PhysicsBackendProtocol(Protocol):
    """Pluggable physics backend contract (capability declaration + IR Lowering)."""

    @property
    def capability(self) -> BackendCapabilitySpec: ...

    def compile(self, ir: FactorizedSceneIR) -> PhysicsSessionProtocol: ...


class InterfaceSurgeryProtocol(Protocol):
    """First-class interface for topological fission/peeling surgery with conservation checks."""

    @property
    def supports_nonplanar(self) -> bool: ...

    def can_apply(self, ir: FactorizedSceneIR, parent_entity_id: str) -> bool: ...

    def apply_split(
        self,
        ir: FactorizedSceneIR,
        parent_entity_id: str,
        *,
        plane_point_m: Vec3,
        plane_normal: Vec3,
        split_frame: int,
    ) -> tuple[FactorizedSceneIR, SurgeryOutcome]: ...


class VisualRendererProtocol(Protocol):
    @property
    def capability(self) -> SlotCapabilitySpec: ...

    def render(
        self,
        ir: FactorizedSceneIR,
        session: PhysicsSessionProtocol,
        cameras: list[CameraSpec],
        frame_indices: list[int],
    ) -> dict[str, list[np.ndarray]]: ...
