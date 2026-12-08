"""Explicit fail-closed physics backend registry and capability negotiation (zero default)."""

from __future__ import annotations

from dataclasses import dataclass, field

from real2sim_layered.schemas import (
    ConstitutiveKind,
    FactorizedSceneIR,
    MechanicsConstraintKind,
    PhysicsBackendProtocol,
)


class BackendSelectionError(ValueError):
    """Raised when no valid physics backend is explicitly selected or registered."""


class CapabilityMismatchError(ValueError):
    """Raised when a selected physics backend cannot satisfy an IR's required capabilities."""

    def __init__(
        self,
        backend_id: str,
        missing_constitutive: frozenset[ConstitutiveKind],
        missing_constraints: frozenset[MechanicsConstraintKind],
    ) -> None:
        self.backend_id = backend_id
        self.missing_constitutive = missing_constitutive
        self.missing_constraints = missing_constraints
        parts: list[str] = []
        if missing_constitutive:
            parts.append(f"constitutive={sorted(m.value for m in missing_constitutive)}")
        if missing_constraints:
            parts.append(f"constraints={sorted(c.value for c in missing_constraints)}")
        super().__init__(f"Backend '{backend_id}' lacks required capabilities: {', '.join(parts)}")


@dataclass
class BackendRegistry:
    """Registry of physics backend plugins with strict explicit selection (no default backend)."""

    _backends: dict[str, PhysicsBackendProtocol] = field(default_factory=dict)

    def register(self, backend: PhysicsBackendProtocol) -> None:
        """Register a backend plugin under its declared capability.backend_id."""
        backend_id = backend.capability.backend_id.strip()
        if not backend_id:
            raise BackendSelectionError("Backend plugin declared an empty backend_id.")
        if backend_id in self._backends:
            raise BackendSelectionError(f"Duplicate physics backend registration: '{backend_id}'.")
        self._backends[backend_id] = backend

    def get(self, backend_id: str | None) -> PhysicsBackendProtocol:
        """Resolve an explicitly requested backend_id; fail closed if omitted or unknown."""
        if backend_id is None or not backend_id.strip():
            raise BackendSelectionError(
                "Explicit physics_backend is required; no default backend is permitted."
            )
        key = backend_id.strip()
        if key not in self._backends:
            available = sorted(self._backends)
            raise BackendSelectionError(
                f"Unknown physics backend '{key}'. Registered backends: {available}."
            )
        return self._backends[key]

    def available_ids(self) -> list[str]:
        """Return sorted list of registered backend IDs."""
        return sorted(self._backends)

    def resolve_for_ir(
        self,
        ir: FactorizedSceneIR,
        backend_id: str | None,
        *,
        strict_capabilities: bool = True,
    ) -> tuple[
        PhysicsBackendProtocol, frozenset[ConstitutiveKind], frozenset[MechanicsConstraintKind]
    ]:
        """Resolve an explicit backend and compute missing capabilities for `ir`."""
        backend = self.get(backend_id)
        missing_const, missing_cons = backend.capability.missing_for(ir)
        if strict_capabilities and (missing_const or missing_cons):
            raise CapabilityMismatchError(
                backend.capability.backend_id, missing_const, missing_cons
            )
        return backend, missing_const, missing_cons
