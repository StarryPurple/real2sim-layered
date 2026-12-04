"""Layered topology, handover bridging, non-rigid, and dual-system routing contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from real2sim_layered.schemas.models import (
    InteractionGraph,
    MvoikCase,
    PhysicalRegime,
    SceneObjectSpec,
    Vec3,
)

QuatWxyz = tuple[float, float, float, float]


class LayeredMode(StrEnum):
    """Unified five-level execution ladder with explicit L0 abstention outcomes."""

    L0_OOD = "L0_OOD"
    L0_LOW_GAIN = "L0_LOW_GAIN"
    L0_INFEASIBLE = "L0_INFEASIBLE"
    L1_CARRY = "L1_CARRY"
    L1_ARTICULATED = "L1_ARTICULATED"
    L2_BRIDGE = "L2_BRIDGE"
    L3_RIGID = "L3_RIGID"
    L3_FLEX = "L3_FLEX"


class LineageKind(StrEnum):
    """Physical lineage compiled from Executable IKG entities and relations."""

    COEXISTING = "coexisting"
    PRE_BISECTED = "pre_bisected"
    CONTAINMENT = "containment"
    ARTICULATED = "articulated"
    FLEX_CAGE = "flex_cage"
    RIGID_FREE = "rigid_free"
    OOD_ABSTAIN = "ood_abstain"


class StiffnessTier(StrEnum):
    """Coarse discrete material stiffness tier emitted by VLM routing."""

    SOFT = "soft"
    MEDIUM = "medium"
    STIFF = "stiff"


class ConstraintKind(StrEnum):
    """Predeclared MuJoCo constraint primitives compiled into the unified model."""

    WELD = "weld"
    HINGE = "hinge"
    SLIDE = "slide"


class ConstraintSpec(BaseModel):
    """One predeclared mechanical, cohesive, or articulated constraint."""

    constraint_id: str
    kind: ConstraintKind
    body_a: str
    body_b: str
    active_from_frame: int = Field(default=0, ge=0)
    release_frame: int | None = Field(default=None, ge=0)
    axis: Vec3 = (0.0, 1.0, 0.0)
    anchor_local: Vec3 = (0.0, 0.0, 0.0)
    range_rad_or_m: tuple[float, float] = (-1.57, 1.57)
    max_force_n: float = Field(default=50.0, gt=0.0)
    is_carrier_weld: bool = False


class FlexCageSpec(BaseModel):
    """Element-validated coarse elastic cage compiled as MuJoCo flexcomp."""

    object_id: str
    dim: Literal[2, 3] = 3
    grid_counts: tuple[int, int, int] = (3, 3, 3)
    spacing_m: Vec3 = (0.03, 0.03, 0.03)
    young_modulus: float = Field(default=1.5e4, gt=0.0)
    poisson_ratio: float = Field(default=0.3, ge=0.0, lt=0.49)
    damping: float = Field(default=1.5, ge=0.0)
    mass_kg: float = Field(default=0.2, gt=0.0)
    radius_m: float = Field(default=0.008, gt=0.0)
    stiffness_tier: StiffnessTier = StiffnessTier.MEDIUM


class CavitySpec(BaseModel):
    """Envelope-bounded interior cavity hypothesis preserving outer pushing walls."""

    container_id: str
    occupant_id: str
    outer_half_extents_m: Vec3 = (0.055, 0.055, 0.065)
    wall_thickness_m: float = Field(default=0.008, gt=0.001)
    open_face: Literal["-z", "+z"] = "-z"
    verified_against_motion: bool = False


class HandoverWindow(BaseModel):
    """Bounded blank transition window W_k = [start_frame, end_frame]."""

    window_id: str
    object_ids: list[str] = Field(min_length=1)
    carrier_id: str | None = None
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    source_mode: LayeredMode = LayeredMode.L1_CARRY
    target_mode: LayeredMode = LayeredMode.L3_RIGID
    constraint_to_release: str | None = None
    max_clearance_steps: int = Field(default=40, ge=1)
    clearance_margin_m: float = Field(default=0.006, ge=0.0)

    @model_validator(mode="after")
    def _order_window(self) -> HandoverWindow:
        if self.end_frame < self.start_frame:
            self.start_frame, self.end_frame = self.end_frame, self.start_frame
        return self


class HandoverProposal(BaseModel):
    """Continuous handover state warm-start from Flow Expert or ray calibration."""

    object_id: str
    position_m: Vec3
    quat_wxyz: QuatWxyz = (1.0, 0.0, 0.0, 0.0)
    linear_vel_mps: Vec3 = (0.0, 0.0, 0.0)
    angular_vel_rps: Vec3 = (0.0, 0.0, 0.0)
    young_modulus: float | None = Field(default=None, gt=0.0)
    damping_ratio: float | None = Field(default=None, gt=0.0)
    ray_lambda: float = 1.0
    input_view_iou: float = Field(default=0.0, ge=0.0, le=1.0)
    contact_stability: float = Field(default=0.0, ge=0.0, le=1.0)
    feasible: bool = True
    source: Literal["ray_search", "flow_expert", "deterministic"] = "ray_search"


class PhysicsWorthinessVerdict(BaseModel):
    """Two-stage non-circular decision (N1-N3 eligibility + matched Delta_phys)."""

    object_id: str
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    n1_reachable: bool
    n2_active_dof: bool
    n3_physical_trigger: bool
    kinematic_loss: float = Field(default=0.0, ge=0.0)
    physics_loss: float = Field(default=0.0, ge=0.0)
    delta_phys: float = 0.0
    threshold_delta: float = 0.02
    committed_mode: LayeredMode
    reason: str = ""


class ObjectRoutingDecision(BaseModel):
    """Discrete routing output for one object from PhysicsRouter (no 6D floats)."""

    object_id: str
    lineage: LineageKind
    mode: LayeredMode
    stiffness_tier: StiffnessTier = StiffnessTier.STIFF
    carrier_id: str | None = None
    split_parent_id: str | None = None
    container_id: str | None = None


class PhysicsRouterOutput(BaseModel):
    """Unified Pydantic output shared by zero-shot VLMs and trained Pi_vlm routers."""

    case_token: str = Field(description="Anonymized clip identifier with case/regime stripped.")
    dominant_regime: PhysicalRegime
    ikg: InteractionGraph
    object_decisions: list[ObjectRoutingDecision] = Field(min_length=1)
    constraints: list[ConstraintSpec] = Field(default_factory=list)
    handover_windows: list[HandoverWindow] = Field(default_factory=list)
    cavities: list[CavitySpec] = Field(default_factory=list)
    flex_cages: list[FlexCageSpec] = Field(default_factory=list)
    router_tag: str = "heuristic"
    tokens_used: int = Field(default=0, ge=0)


class CompiledTopologyPlan(BaseModel):
    """Predeclared single-model topology plan compiled into MuJoCo."""

    case_token: str
    num_frames: int = Field(ge=1)
    fps: float = Field(default=24.0, gt=0.0)
    floor_z: float = 0.0
    objects: list[SceneObjectSpec] = Field(min_length=1)
    carriers: list[SceneObjectSpec] = Field(default_factory=list)
    constraints: list[ConstraintSpec] = Field(default_factory=list)
    handover_windows: list[HandoverWindow] = Field(default_factory=list)
    cavities: list[CavitySpec] = Field(default_factory=list)
    flex_cages: list[FlexCageSpec] = Field(default_factory=list)
    verdicts: list[PhysicsWorthinessVerdict] = Field(default_factory=list)
    abstained_ood: bool = False


class DynamicCueSummary(BaseModel):
    """Inference-quality dynamic cues extracted strictly on [0, cutoff_frame)."""

    cutoff_frame: int = Field(ge=1)
    frame_indices: list[int] = Field(default_factory=list)
    mean_flow_mag: list[float] = Field(default_factory=list)
    mask_area_delta: list[float] = Field(default_factory=list)
    contact_proximity_px: list[float] = Field(default_factory=list)
    detected_split_frame: int | None = None
    detected_compression_peak: int | None = None


class PerturbationMetrics(BaseModel):
    """Fixed-time external-impulse perturbation survival diagnostics."""

    eligible_bodies: int = Field(default=0, ge=0)
    survived_bodies: int = Field(default=0, ge=0)
    survival_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    abstained_count: int = Field(default=0, ge=0)
    solver_reset_count: int = Field(default=0, ge=0)
    warning_count: int = Field(default=0, ge=0)
    failed_bodies: list[str] = Field(default_factory=list)


class PrefixForecastMetrics(BaseModel):
    """Strict prefix-only (e.g. 80%) autonomous tail forecasting metrics."""

    prefix_ratio: float = Field(default=0.8, gt=0.0, lt=1.0)
    cutoff_frame: int = Field(ge=1)
    tail_frames_scored: int = Field(default=0, ge=0)
    tail_mean_iou: float = Field(default=0.0, ge=0.0, le=1.0)
    tail_masked_psnr_db: float = 0.0
    tail_patch_cosine_sim: float = Field(default=0.0, ge=-1.0, le=1.0)
    expected_child_count: int = Field(default=1, ge=0)
    matched_child_count: int = Field(default=0, ge=0)
    missing_child_penalty: float = Field(default=0.0, ge=0.0)
    penalized_tail_score: float = 0.0


class UnifiedPhysicsDiagnostics(BaseModel):
    """Non-circular physical diagnostics decoupled from candidate selection."""

    simulator: str = "mujoco"
    num_steps: int = Field(ge=1)
    stable: bool
    warning_flags: dict[str, int] = Field(default_factory=dict)
    scale_normalized_max_pen: float = Field(default=0.0, ge=0.0)
    raw_max_penetration_m: float = Field(default=0.0, ge=0.0)
    handover_max_vel_jump_mps: float = Field(default=0.0, ge=0.0)
    handover_impulse_ns: float = Field(default=0.0, ge=0.0)
    elastic_fallback_used: bool = False
    perturbation: PerturbationMetrics = Field(default_factory=PerturbationMetrics)
    notes: list[str] = Field(default_factory=list)


class DualTrackEvalReport(BaseModel):
    """Leak-free dual-track benchmark report (100% recon + 80% prefix forecast)."""

    case_id: str
    regime: PhysicalRegime
    method_tag: str
    committed_modes: dict[str, LayeredMode] = Field(default_factory=dict)
    recon_available: bool | None = None
    recon_mean_iou: float = Field(default=0.0, ge=0.0, le=1.0)
    recon_masked_psnr_db: float = 0.0
    recon_patch_cosine_sim: float = Field(default=0.0, ge=-1.0, le=1.0)
    physics: UnifiedPhysicsDiagnostics | None = None
    prefix_forecast: PrefixForecastMetrics | None = None
    wall_time_s: float = Field(default=0.0, ge=0.0)
    router_tokens_used: int = Field(default=0, ge=0)


class PhysicsRouter(Protocol):
    """Pluggable discrete routing contract (zero-shot VLM or trained Pi_vlm)."""

    def route(
        self,
        case: MvoikCase,
        cues: DynamicCueSummary,
        *,
        max_frames: int = 8,
    ) -> PhysicsRouterOutput: ...


class HandoverPredictor(Protocol):
    """Optional continuous handover predictor (Flow-Matching Expert F_flow)."""

    def predict(
        self,
        window: HandoverWindow,
        cues: DynamicCueSummary,
        prior_pos: Vec3,
        prior_vel: Vec3,
        stiffness_tier: StiffnessTier,
    ) -> list[HandoverProposal]: ...
