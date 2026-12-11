"""Canonical engine-agnostic FactorizedSceneIR and behavioral verification schemas."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from real2sim_layered.schemas.models import (
    Geometry3DMetrics,
    KeyframePose,
    PhysicalRegime,
    PrimitiveKind,
    QuatWxyz,
    RgbaColor,
    SupportState,
    Vec3,
)

IR_SCHEMA_VERSION = 1
RUNTIME_CONTRACT_VERSION = 2


# ---------------------------------------------------------------------------
# Plane I: Intrinsic Physical World Axes (Orthogonal Cross-Product)
# ---------------------------------------------------------------------------


class TopologyKind(StrEnum):
    """Entity-level connectivity and topological evolution axis."""

    INTACT = "intact"
    DETACHABLE_COUPLING = "detachable_coupling"
    FISSION_SPLIT = "fission_split"
    ARTICULATED_JOINT = "articulated_joint"
    MERGING_ADHESION = "merging_adhesion"


class ConstitutiveKind(StrEnum):
    """Part-level material constitutive mechanics axis."""

    RIGID = "rigid"
    ELASTIC_SOLID = "elastic_solid"
    FLEXIBLE_1D_2D = "flexible_1d_2d"
    PLASTIC_OR_FRACTURE = "plastic_or_fracture"
    FLUID_OR_MULTIPHYSICS = "fluid_or_multiphysics"


class InterfaceKind(StrEnum):
    """Part-level contact and collision interface geometry axis."""

    CONVEX_HULL = "convex_hull"
    HOLLOW_CAVITY = "hollow_cavity"
    BOUNDARY_ATTACHMENT = "boundary_attachment"
    FRICTION_SUPPORT = "friction_support"


class ForcingKind(StrEnum):
    """Entity-level external forcing and agency axis."""

    AUTONOMOUS = "autonomous"
    AGENT_GRASP = "agent_grasp"
    TOOL_MEDIATED = "tool_mediated"
    SELF_ACTUATED = "self_actuated"


# ---------------------------------------------------------------------------
# Plane II: Epistemic Observability & Derived Execution Activation
# ---------------------------------------------------------------------------


class ObservabilityKind(StrEnum):
    """Monocular observation quality axis over a temporal interval."""

    FULLY_VISIBLE = "fully_visible"
    CONTACT_OCCLUDED = "contact_occluded"
    ENCLOSED_UNOBSERVED = "enclosed_unobserved"


class ActivationMode(StrEnum):
    """Derived solver activation state (never an unconstrained raw input bucket)."""

    L0_OOD = "L0_OOD"
    L0_LOW_GAIN = "L0_LOW_GAIN"
    L0_INFEASIBLE = "L0_INFEASIBLE"
    L0_UNVERIFIABLE = "L0_UNVERIFIABLE"
    L0_INCONSISTENT = "L0_INCONSISTENT"
    L1_DRIVEN = "L1_DRIVEN"
    L2_BRIDGE = "L2_BRIDGE"
    L3_AUTONOMOUS = "L3_AUTONOMOUS"


class ModeDecision(BaseModel):
    """Typed selective-gating verdict separating activation tier from explicit reason code."""

    level: ActivationMode
    reason: str = ""


class OwnershipSpec(BaseModel):
    """Logical ownership binding separating sub-parts or derived children from parent bodies."""

    parent_entity_id: str | None = None
    relation: Literal["independent_entity", "attached_part", "derived_event_object"] = (
        "independent_entity"
    )
    birth_frame: int | None = Field(default=None, ge=0)


class PhaseSpec(BaseModel):
    """Piecewise-constant temporal phase tagging forcing and epistemic observability."""

    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    forcing: ForcingKind = ForcingKind.AUTONOMOUS
    observability: ObservabilityKind = ObservabilityKind.FULLY_VISIBLE


class ContinuumHandoverState(BaseModel):
    """First-class loaded continuum handover state (X, u, u_dot, Q) across L1->L2->L3."""

    entity_id: str
    rest_positions_m: list[Vec3] = Field(default_factory=list)
    displacement_m: list[Vec3] = Field(default_factory=list)
    velocity_mps: list[Vec3] = Field(default_factory=list)
    internal_state: dict[str, float] = Field(default_factory=dict)
    strain_energy_j: float = Field(default=0.0, ge=0.0)


class SurgeryOutcome(BaseModel):
    """Result of an InterfaceSurgeryProtocol split/peel step with conservation diagnostics."""

    parent_entity_id: str
    child_entity_ids: list[str] = Field(default_factory=list)
    mass_conservation_err: float = Field(default=0.0, ge=0.0)
    momentum_conservation_err: float = Field(default=0.0, ge=0.0)
    notes: list[str] = Field(default_factory=list)


class PsiDiagnostics(BaseModel):
    """Solver-independent geometric & dynamical verification vector Psi."""

    e_pen: float = Field(default=0.0, ge=0.0)
    e_jump: float = Field(default=0.0, ge=0.0)
    e_float: float | None = Field(default=None, ge=0.0, le=1.0)
    psi_total: float = Field(default=0.0, ge=0.0)
    per_entity_e_pen: dict[str, float] = Field(default_factory=dict)
    per_entity_e_jump: dict[str, float] = Field(default_factory=dict)


class StiffnessTier(StrEnum):
    """Discrete coarse material stiffness order emitted by symbolic reasoning."""

    SOFT = "soft"
    MEDIUM = "medium"
    STIFF = "stiff"


# ---------------------------------------------------------------------------
# Engine-Agnostic Mechanics Constraint Primitives
# ---------------------------------------------------------------------------


class MechanicsConstraintKind(StrEnum):
    """Universal classical/continuum mechanics constraint primitives (zero solver dialect)."""

    BILATERAL_COUPLING = "bilateral_coupling"
    COHESIVE_INTERFACE = "cohesive_interface"
    BOUNDARY_ATTACHMENT = "boundary_attachment"
    REVOLUTE_JOINT = "revolute_joint"
    PRISMATIC_JOINT = "prismatic_joint"
    PAIRWISE_CONTACT_EXCLUSION = "pairwise_contact_exclusion"
    HOLLOW_SHELL_COLLIDER = "hollow_shell_collider"


class HollowShellSpec(BaseModel):
    """Envelope-bounded interior cavity collider preserving outer pushing walls (H_cav)."""

    container_part_id: str
    occupant_entity_id: str | None = None
    outer_half_extents_m: Vec3 = (0.055, 0.055, 0.065)
    wall_thickness_m: float = Field(default=0.008, gt=0.001)
    open_face: Literal["-z", "+z"] = "-z"
    verified_against_motion: bool = False


class MechanicalDomainKind(StrEnum):
    """Engine-agnostic mechanical continuum/rigid domain classification."""

    RIGID = "rigid"
    SOLID = "solid"
    SHELL = "shell"
    ROD = "rod"


class MechanicalDomainSpec(BaseModel):
    """Engine-agnostic physical material and geometric domain (zero solver discretization)."""

    domain_kind: MechanicalDomainKind = MechanicalDomainKind.RIGID
    thickness_m: float | None = Field(default=None, gt=0.0)
    cross_section_radius_m: float | None = Field(default=None, gt=0.0)
    young_modulus_pa: float = Field(default=1.5e4, gt=0.0)
    poisson_ratio: float = Field(default=0.3, ge=0.0, lt=0.49)
    damping: float = Field(default=1.5, ge=0.0)
    density_kg_m3: float | None = Field(default=None, gt=0.0)


class AttachmentRegionSpec(BaseModel):
    """Engine-agnostic geometric attachment region in part-local coordinates."""

    anchor_local_m: Vec3 = (0.0, 0.0, 0.0)
    radius_m: float = Field(default=0.015, gt=0.0)
    target_part_id: str


class SceneEventKind(StrEnum):
    """Physical/epistemic scene lifecycle and contact-regime transition events."""

    OCCLUSION_REVEAL = "occlusion_reveal"
    FIELD_ENTRY = "field_entry"
    FISSION_SPLIT = "fission_split"
    GRASP_ENGAGE = "grasp_engage"
    GRASP_RELEASE = "grasp_release"


class SceneEventSpec(BaseModel):
    """Time-stamped engine-agnostic scene event distinguishing visibility from physical birth."""

    event_id: str
    kind: SceneEventKind
    time_s: float = Field(ge=0.0)
    entity_ids: list[str] = Field(min_length=1)
    parent_entity_id: str | None = None
    evidence_frame: int | None = Field(default=None, ge=0)


class ContinuumPartSpec(BaseModel):
    """Legacy continuum discretization parameters retained strictly for backward compatibility."""

    dim: Literal[1, 2, 3] = 3
    grid_counts: tuple[int, int, int] = (3, 3, 3)
    spacing_m: Vec3 = (0.025, 0.025, 0.025)
    young_modulus_pa: float = Field(default=1.5e4, gt=0.0)
    poisson_ratio: float = Field(default=0.3, ge=0.0, lt=0.49)
    damping: float = Field(default=1.5, ge=0.0)
    radius_m: float = Field(default=0.008, gt=0.0)
    pinned_vertex_ids: list[int] = Field(default_factory=list)


class MechanicsConstraintSpec(BaseModel):
    """One engine-agnostic bilateral, cohesive, anchor, joint, or contact-exclusion constraint."""

    constraint_id: str
    kind: MechanicsConstraintKind
    part_a: str
    part_b: str
    persistent: bool = False
    active_from_frame: int = Field(default=0, ge=0)
    release_frame: int | None = Field(default=None, ge=0)
    axis: Vec3 = (0.0, 1.0, 0.0)
    anchor_local_m: Vec3 = (0.0, 0.0, 0.0)
    range_rad_or_m: tuple[float, float] = (-1.57, 1.57)
    max_force_n: float = Field(default=60.0, gt=0.0)
    joint_damping: float = Field(default=0.05, ge=0.0)
    joint_stiffness: float = Field(default=0.0, ge=0.0)
    joint_keyframes: list[tuple[int, float]] = Field(default_factory=list)


class PartSpec(BaseModel):
    """Mechanical part owned by an Entity (constitutive and interface axes attach here)."""

    part_id: str
    label: str
    constitutive: ConstitutiveKind = ConstitutiveKind.RIGID
    interface: InterfaceKind = InterfaceKind.CONVEX_HULL
    stiffness_tier: StiffnessTier = StiffnessTier.STIFF
    primitive: PrimitiveKind = "box"
    mesh_path: Path | None = None
    texture_path: Path | None = None
    collision_mesh_paths: list[Path] = Field(default_factory=list)
    size_m: Vec3 = (0.06, 0.06, 0.06)
    local_offset_m: Vec3 = (0.0, 0.0, 0.0)
    mass_kg: float = Field(default=0.2, gt=0.0)
    rgba: RgbaColor = (0.35, 0.62, 0.42, 1.0)
    mechanical_domain: MechanicalDomainSpec | None = None
    attachments: list[AttachmentRegionSpec] = Field(default_factory=list)
    continuum: ContinuumPartSpec | None = None
    hollow_shell: HollowShellSpec | None = None


class EntitySpec(BaseModel):
    """Separable physical entity owning one or more mechanical parts."""

    entity_id: str
    label: str
    topology: TopologyKind = TopologyKind.INTACT
    forcing: ForcingKind = ForcingKind.AUTONOMOUS
    observability: ObservabilityKind = ObservabilityKind.FULLY_VISIBLE
    support_state: SupportState = SupportState.UNKNOWN
    is_kinematic_carrier: bool = False
    split_parent_id: str | None = None
    ownership: OwnershipSpec | None = None
    phases: list[PhaseSpec] = Field(default_factory=list)
    parts: list[PartSpec] = Field(min_length=1)
    keyframes: list[KeyframePose] = Field(default_factory=list)


class HandoverWindow(BaseModel):
    """Bounded transition blank window W_k = [start_frame, end_frame]."""

    window_id: str
    entity_ids: list[str] = Field(min_length=1)
    carrier_entity_id: str | None = None
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    constraint_to_release: str | None = None
    observability: ObservabilityKind = ObservabilityKind.FULLY_VISIBLE
    max_clearance_steps: int = Field(default=40, ge=1)
    clearance_margin_m: float = Field(default=0.006, ge=0.0)

    @model_validator(mode="after")
    def _order_bounds(self) -> HandoverWindow:
        if self.end_frame < self.start_frame:
            self.start_frame, self.end_frame = self.end_frame, self.start_frame
        return self


class HandoverState(BaseModel):
    """Calibrated kinematic/dynamic state injected across handover window W_k."""

    entity_id: str
    position_m: Vec3
    quat_wxyz: QuatWxyz = (1.0, 0.0, 0.0, 0.0)
    linear_vel_mps: Vec3 = (0.0, 0.0, 0.0)
    angular_vel_rps: Vec3 = (0.0, 0.0, 0.0)
    ray_lambda: float = 1.0
    observability_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    input_view_iou: float = Field(default=0.0, ge=0.0, le=1.0)
    contact_stability: float = Field(default=0.0, ge=0.0, le=1.0)
    feasible: bool = True


class FactorizedSceneIR(BaseModel):
    """Canonical engine-agnostic intermediate representation of a dynamic 4D scene."""

    schema_version: int = Field(default=IR_SCHEMA_VERSION, ge=1)
    case_token: str
    num_frames: int = Field(ge=1)
    fps: float = Field(default=24.0, gt=0.0)
    floor_z_m: float = 0.0
    entities: list[EntitySpec] = Field(min_length=1)
    constraints: list[MechanicsConstraintSpec] = Field(default_factory=list)
    handover_windows: list[HandoverWindow] = Field(default_factory=list)
    events: list[SceneEventSpec] = Field(default_factory=list)
    reasoner_tag: str = "unspecified"
    reasoner_tokens_used: int = Field(default=0, ge=0)

    def part_map(self) -> dict[str, tuple[EntitySpec, PartSpec]]:
        """Map every part_id to its owning (EntitySpec, PartSpec)."""
        mapping: dict[str, tuple[EntitySpec, PartSpec]] = {}
        for entity in self.entities:
            for part in entity.parts:
                mapping[part.part_id] = (entity, part)
        return mapping

    def required_capabilities(
        self,
    ) -> tuple[frozenset[ConstitutiveKind], frozenset[MechanicsConstraintKind]]:
        """Return the exact constitutive and constraint capability sets required to solve this IR."""
        constitutive: set[ConstitutiveKind] = set()
        constraints: set[MechanicsConstraintKind] = {c.kind for c in self.constraints}
        for entity in self.entities:
            for part in entity.parts:
                constitutive.add(part.constitutive)
                if part.interface == InterfaceKind.HOLLOW_CAVITY or part.hollow_shell is not None:
                    constraints.add(MechanicsConstraintKind.HOLLOW_SHELL_COLLIDER)
                if part.interface == InterfaceKind.BOUNDARY_ATTACHMENT:
                    constraints.add(MechanicsConstraintKind.BOUNDARY_ATTACHMENT)
        return frozenset(constitutive), frozenset(constraints)


def axes_taxonomy_digest() -> str:
    """Return a deterministic SHA-256 fingerprint of all orthogonal axis and primitive enums."""
    payload = {
        "ir_schema_version": IR_SCHEMA_VERSION,
        "topology": [m.value for m in TopologyKind],
        "constitutive": [m.value for m in ConstitutiveKind],
        "interface": [m.value for m in InterfaceKind],
        "forcing": [m.value for m in ForcingKind],
        "observability": [m.value for m in ObservabilityKind],
        "activation": [m.value for m in ActivationMode],
        "constraints": [m.value for m in MechanicsConstraintKind],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Unified Physical Diagnostics, Verdicts & Evaluation Records
# ---------------------------------------------------------------------------


class PerturbationMetrics(BaseModel):
    """Fixed-time external-impulse perturbation survival diagnostics."""

    eligible_bodies: int = Field(default=0, ge=0)
    survived_bodies: int = Field(default=0, ge=0)
    survival_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    abstained_count: int = Field(default=0, ge=0)
    solver_reset_count: int = Field(default=0, ge=0)
    warning_count: int = Field(default=0, ge=0)
    failed_bodies: list[str] = Field(default_factory=list)


class EntityLocalDiagnostics(BaseModel):
    """Entity-scoped physical and observation residuals isolated from unrelated entities."""

    max_pen_norm: float = Field(default=0.0, ge=0.0)
    flex_max_pen_norm: float = Field(default=0.0, ge=0.0)
    floating_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    pos_err_norm: float | None = Field(default=None, ge=0.0)
    rot_err_rad: float | None = Field(default=None, ge=0.0)
    deform_err_norm: float | None = Field(default=None, ge=0.0)
    observed_samples: int = Field(default=0, ge=0)
    support_state: SupportState = SupportState.UNKNOWN


class PhysicsDiagnostics(BaseModel):
    """Engine-agnostic physical diagnostics used by Stage 5 verification and closed-loop refiner."""

    backend_id: str
    num_steps: int = Field(ge=1)
    stable: bool
    execution_stage: Literal["candidate_rollout", "replay_baseline", "committed_mixed_mode"] = (
        "candidate_rollout"
    )
    fatal_error: bool = False
    warning_flags: dict[str, int] = Field(default_factory=dict)
    scale_normalized_max_pen: float = Field(default=0.0, ge=0.0)
    flex_scale_normalized_max_pen: float = Field(default=0.0, ge=0.0)
    raw_max_penetration_m: float = Field(default=0.0, ge=0.0)
    per_entity_max_pen: dict[str, float] = Field(default_factory=dict)
    per_entity_floating_ratio: dict[str, float] = Field(default_factory=dict)
    per_entity_traj_err_norm: dict[str, float] = Field(default_factory=dict)
    per_entity_rot_err_rad: dict[str, float] = Field(default_factory=dict)
    per_entity_obs_samples: dict[str, int] = Field(default_factory=dict)
    per_entity_diagnostics: dict[str, EntityLocalDiagnostics] = Field(default_factory=dict)
    worst_contact_pair: str | None = None
    interval_start_s: float = Field(default=0.0, ge=0.0)
    interval_end_s: float = Field(default=0.0, ge=0.0)
    floating_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    handover_max_vel_jump_mps: float = Field(default=0.0, ge=0.0)
    handover_impulse_ns: float = Field(default=0.0, ge=0.0)
    cavity_conflict_detected: bool = False
    perturbation: PerturbationMetrics = Field(default_factory=PerturbationMetrics)
    notes: list[str] = Field(default_factory=list)


class WorthinessVerdict(BaseModel):
    """Two-stage non-circular decision (N1-N3 eligibility + occlusion-aware Delta_phys)."""

    entity_id: str
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    observability: ObservabilityKind = ObservabilityKind.FULLY_VISIBLE
    n1_reachable: bool
    n2_active_dof: bool
    n3_physical_trigger: bool
    kinematic_loss: float = Field(default=0.0, ge=0.0)
    physics_loss: float = Field(default=0.0, ge=0.0)
    delta_phys: float = 0.0
    threshold_delta: float = 0.02
    obs_consistent: bool | None = None
    support_state: SupportState = SupportState.UNKNOWN
    committed_mode: ActivationMode
    reason: str = ""


class DiagnosticRevision(BaseModel):
    """One bounded closed-loop refinement step proposed from structured PhysicsDiagnostics."""

    round_idx: int = Field(ge=1)
    triggered_by: list[str] = Field(default_factory=list)
    applied_changes: list[str] = Field(default_factory=list)
    resolved: bool = False


class EvaluationReport(BaseModel):
    """Full-video reconstruction and physics evaluation report for one scene."""

    case_id: str
    regime: PhysicalRegime
    method_tag: str
    backend_id: str
    committed_modes: dict[str, ActivationMode] = Field(default_factory=dict)
    recon_available: bool | None = None
    eval_camera_mode: str = "canonical"
    eval_frame0_align_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    eval_dynamic_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    input_view_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    input_view_psnr_db: float | None = None
    input_view_ssim: float | None = Field(default=None, ge=-1.0, le=1.0)
    input_view_lpips: float | None = Field(default=None, ge=0.0)
    recon_mean_iou: float = Field(default=0.0, ge=0.0, le=1.0)
    recon_masked_psnr_db: float = 0.0
    recon_masked_ssim: float | None = Field(default=None, ge=-1.0, le=1.0)
    recon_masked_lpips: float | None = Field(default=None, ge=0.0)
    recon_patch_cosine_sim: float = Field(default=0.0, ge=-1.0, le=1.0)
    geometry_3d: Geometry3DMetrics | None = None
    physics: PhysicsDiagnostics | None = None
    refinement_rounds: int = Field(default=0, ge=0)
    plugin_shift_warnings: list[str] = Field(default_factory=list)
    wall_time_s: float = Field(default=0.0, ge=0.0)
    reasoner_tokens_used: int = Field(default=0, ge=0)
