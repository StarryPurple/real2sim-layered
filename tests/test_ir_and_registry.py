"""Unit tests for FactorizedSceneIR orthogonal modeling and zero-default BackendRegistry."""

from __future__ import annotations

from typing import Any

import pytest

from real2sim_layered.schemas import (
    BackendCapabilitySpec,
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    ForcingKind,
    InterfaceKind,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    ObservabilityKind,
    PartSpec,
    StiffnessTier,
    TopologyKind,
    axes_taxonomy_digest,
)
from real2sim_layered.sim import (
    BackendRegistry,
    BackendSelectionError,
    CapabilityMismatchError,
)


class _StubBackend:
    def __init__(self, capability: BackendCapabilitySpec) -> None:
        self._capability = capability

    @property
    def capability(self) -> BackendCapabilitySpec:
        return self._capability

    def compile(self, ir: FactorizedSceneIR) -> Any:
        return ir


def _bag_detach_ir() -> FactorizedSceneIR:
    """Capybara + turtle backpack: single separable entity with heterogeneous rigid+soft parts."""
    return FactorizedSceneIR(
        case_token="clip_bag_detach",
        num_frames=30,
        entities=[
            EntitySpec(
                entity_id="capybara",
                label="capybara",
                topology=TopologyKind.DETACHABLE_COUPLING,
                forcing=ForcingKind.AGENT_GRASP,
                observability=ObservabilityKind.FULLY_VISIBLE,
                is_kinematic_carrier=True,
                parts=[
                    PartSpec(
                        part_id="capybara_body",
                        label="body",
                        constitutive=ConstitutiveKind.RIGID,
                        interface=InterfaceKind.CONVEX_HULL,
                    )
                ],
            ),
            EntitySpec(
                entity_id="turtle_backpack",
                label="green_turtle_backpack",
                topology=TopologyKind.DETACHABLE_COUPLING,
                forcing=ForcingKind.AUTONOMOUS,
                observability=ObservabilityKind.CONTACT_OCCLUDED,
                parts=[
                    PartSpec(
                        part_id="backpack_shell",
                        label="turtle_shell",
                        constitutive=ConstitutiveKind.RIGID,
                        interface=InterfaceKind.CONVEX_HULL,
                        stiffness_tier=StiffnessTier.STIFF,
                    ),
                    PartSpec(
                        part_id="strap_left",
                        label="left_strap",
                        constitutive=ConstitutiveKind.FLEXIBLE_1D_2D,
                        interface=InterfaceKind.BOUNDARY_ATTACHMENT,
                        stiffness_tier=StiffnessTier.SOFT,
                        continuum=ContinuumPartSpec(dim=1, pinned_vertex_ids=[0, 1]),
                    ),
                ],
            ),
        ],
        constraints=[
            MechanicsConstraintSpec(
                constraint_id="couple_bag_capybara",
                kind=MechanicsConstraintKind.BILATERAL_COUPLING,
                part_a="capybara_body",
                part_b="backpack_shell",
                persistent=False,
                active_from_frame=0,
                release_frame=12,
            ),
            MechanicsConstraintSpec(
                constraint_id="attach_strap_left",
                kind=MechanicsConstraintKind.BOUNDARY_ATTACHMENT,
                part_a="backpack_shell",
                part_b="strap_left",
                persistent=True,
            ),
        ],
    )


def test_factorized_ir_captures_orthogonal_heterogeneous_entity_parts() -> None:
    ir = _bag_detach_ir()
    const_req, cons_req = ir.required_capabilities()
    assert ConstitutiveKind.RIGID in const_req
    assert ConstitutiveKind.FLEXIBLE_1D_2D in const_req
    assert MechanicsConstraintKind.BILATERAL_COUPLING in cons_req
    assert MechanicsConstraintKind.BOUNDARY_ATTACHMENT in cons_req
    assert len(axes_taxonomy_digest()) == 64


def test_registry_enforces_zero_default_backend_and_fail_closed_capabilities() -> None:
    ir = _bag_detach_ir()
    registry = BackendRegistry()

    with pytest.raises(BackendSelectionError, match="no default backend"):
        registry.get(None)
    with pytest.raises(BackendSelectionError, match="no default backend"):
        registry.get("")

    rigid_only = _StubBackend(
        BackendCapabilitySpec(
            backend_id="rigid_only",
            supported_constitutive=frozenset({ConstitutiveKind.RIGID}),
            supported_constraints=frozenset({MechanicsConstraintKind.BILATERAL_COUPLING}),
        )
    )
    heterogeneous = _StubBackend(
        BackendCapabilitySpec(
            backend_id="mujoco",
            supported_constitutive=frozenset(
                {ConstitutiveKind.RIGID, ConstitutiveKind.FLEXIBLE_1D_2D}
            ),
            supported_constraints=frozenset(
                {
                    MechanicsConstraintKind.BILATERAL_COUPLING,
                    MechanicsConstraintKind.BOUNDARY_ATTACHMENT,
                }
            ),
        )
    )
    registry.register(rigid_only)
    registry.register(heterogeneous)

    with pytest.raises(CapabilityMismatchError) as exc_info:
        registry.resolve_for_ir(ir, "rigid_only", strict_capabilities=True)
    assert ConstitutiveKind.FLEXIBLE_1D_2D in exc_info.value.missing_constitutive
    assert MechanicsConstraintKind.BOUNDARY_ATTACHMENT in exc_info.value.missing_constraints

    resolved, missing_const, missing_cons = registry.resolve_for_ir(
        ir, "mujoco", strict_capabilities=True
    )
    assert resolved.capability.backend_id == "mujoco"
    assert not missing_const
    assert not missing_cons
