"""Lineage-aware constraint-topology compiler and non-circular physics-worthiness gating."""

from __future__ import annotations

import itertools
from collections import defaultdict

from real2sim_layered.schemas import (
    CavitySpec,
    CompiledTopologyPlan,
    ConstraintKind,
    ConstraintSpec,
    DynamicCueSummary,
    FlexCageSpec,
    HandoverWindow,
    KeyframePose,
    LayeredMode,
    LineageKind,
    ObjectEntity,
    ObjectRoutingDecision,
    PhysicsRouterOutput,
    PhysicsWorthinessVerdict,
    PrimitiveKind,
    SceneObjectSpec,
    StiffnessTier,
)

_CONTACT_PROXIMITY_TRIGGER_PX = 25.0
_MASK_AREA_DELTA_TRIGGER = 0.05
_FLOW_MAG_TRIGGER = 1.0
_VALID_PRIMITIVES: frozenset[str] = frozenset({"box", "sphere", "cylinder", "capsule"})
_FLEX_TIER_PARAMS: dict[StiffnessTier, tuple[float, float]] = {
    StiffnessTier.SOFT: (5.0e3, 2.0),
    StiffnessTier.MEDIUM: (1.5e4, 1.5),
    StiffnessTier.STIFF: (5.0e4, 1.0),
}
_CONTROLLED_MODES: frozenset[LayeredMode] = frozenset(
    {LayeredMode.L1_CARRY, LayeredMode.L1_ARTICULATED, LayeredMode.L2_BRIDGE}
)
_ACTIVE_DOF_MODES: frozenset[LayeredMode] = frozenset(
    {
        LayeredMode.L1_ARTICULATED,
        LayeredMode.L2_BRIDGE,
        LayeredMode.L3_RIGID,
        LayeredMode.L3_FLEX,
    }
)
_ACTIVE_DOF_LINEAGES: frozenset[LineageKind] = frozenset(
    {
        LineageKind.RIGID_FREE,
        LineageKind.PRE_BISECTED,
        LineageKind.ARTICULATED,
        LineageKind.FLEX_CAGE,
        LineageKind.CONTAINMENT,
    }
)


def _cue_frame_bounds(cues: DynamicCueSummary) -> tuple[int, int]:
    if cues.frame_indices:
        start = max(0, min(cues.frame_indices))
        end = max(start, max(cues.frame_indices))
        return start, end
    return 0, max(0, cues.cutoff_frame - 1)


def _has_active_dof(decision: ObjectRoutingDecision, n1_reachable: bool) -> bool:
    if not n1_reachable or decision.mode == LayeredMode.L1_CARRY:
        return False
    if decision.mode in _ACTIVE_DOF_MODES:
        return True
    return decision.lineage in _ACTIVE_DOF_LINEAGES and decision.carrier_id is None


def _has_physical_trigger(cues: DynamicCueSummary) -> bool:
    if cues.detected_split_frame is not None or cues.detected_compression_peak is not None:
        return True
    has_contact = any(dist <= _CONTACT_PROXIMITY_TRIGGER_PX for dist in cues.contact_proximity_px)
    has_area = any(abs(delta) >= _MASK_AREA_DELTA_TRIGGER for delta in cues.mask_area_delta)
    has_flow = any(flow >= _FLOW_MAG_TRIGGER for flow in cues.mean_flow_mag)
    return has_contact or has_area or has_flow


def evaluate_physics_worthiness(
    object_id: str,
    decision: ObjectRoutingDecision,
    cues: DynamicCueSummary,
    *,
    kinematic_loss: float,
    physics_loss: float,
    threshold_delta: float = 0.02,
    feasible: bool = True,
) -> PhysicsWorthinessVerdict:
    """Two-stage non-circular decision: N1-N3 eligibility followed by matched Delta_phys."""
    start_frame, end_frame = _cue_frame_bounds(cues)
    n1_reachable = (
        decision.mode != LayeredMode.L0_OOD and decision.lineage != LineageKind.OOD_ABSTAIN
    )
    n2_active_dof = _has_active_dof(decision, n1_reachable)
    n3_physical_trigger = _has_physical_trigger(cues)

    kin_loss = max(0.0, float(kinematic_loss))
    phys_loss = max(0.0, float(physics_loss))
    delta_phys = kin_loss - phys_loss

    if not n1_reachable:
        committed_mode = LayeredMode.L0_OOD
        reason = "Failed N1: governing mechanics lie outside rigid/articulated/elastic scope."
    elif not feasible or decision.mode == LayeredMode.L0_INFEASIBLE:
        committed_mode = LayeredMode.L0_INFEASIBLE
        reason = "Handover or geometry feasibility failed; abstaining to L0_INFEASIBLE."
    elif not n2_active_dof:
        committed_mode = LayeredMode.L0_LOW_GAIN
        reason = "Failed N2: object coordinates are externally locked with no active DoF."
    elif not n3_physical_trigger:
        committed_mode = LayeredMode.L0_LOW_GAIN
        reason = "Failed N3: no observable contact, motion, split, or compression trigger."
    elif delta_phys > threshold_delta:
        is_flex = decision.mode == LayeredMode.L3_FLEX or decision.lineage == LineageKind.FLEX_CAGE
        committed_mode = LayeredMode.L3_FLEX if is_flex else LayeredMode.L3_RIGID
        reason = (
            f"Passed N1-N3 and matched Delta_phys={delta_phys:.4f} > {threshold_delta:.4f}; "
            f"committing {committed_mode.value}."
        )
    else:
        committed_mode = LayeredMode.L0_LOW_GAIN
        reason = (
            f"Matched counterfactual gain Delta_phys={delta_phys:.4f} <= {threshold_delta:.4f}; "
            "abstaining to L0_LOW_GAIN."
        )

    return PhysicsWorthinessVerdict(
        object_id=object_id,
        start_frame=start_frame,
        end_frame=end_frame,
        n1_reachable=n1_reachable,
        n2_active_dof=n2_active_dof,
        n3_physical_trigger=n3_physical_trigger,
        kinematic_loss=kin_loss,
        physics_loss=phys_loss,
        delta_phys=delta_phys,
        threshold_delta=threshold_delta,
        committed_mode=committed_mode,
        reason=reason,
    )


def _as_primitive(name: str) -> PrimitiveKind:
    if name in _VALID_PRIMITIVES:
        return name  # type: ignore[return-value]  # Validated against PrimitiveKind literal members
    return "box"


def _synthesize_from_entity(object_id: str, entity: ObjectEntity | None) -> SceneObjectSpec:
    return SceneObjectSpec(
        object_id=object_id,
        label=entity.label if entity is not None else object_id,
        primitive=_as_primitive(entity.primitive_proxy) if entity is not None else "box",
        size_m=(0.05, 0.05, 0.05),
        mass_kg=0.25,
        is_dynamic=entity.is_dynamic if entity is not None else True,
        material_hint=entity.material_hint if entity is not None else "rigid_solid",
        keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.06))],
    )


def _synthesize_bisected_child(
    child_id: str,
    parent: SceneObjectSpec,
    sibling_idx: int,
    sibling_count: int,
) -> SceneObjectSpec:
    hx, hy, hz = parent.size_m
    part_hx = max(0.01, hx / max(2, sibling_count))
    center_offset = (sibling_idx - 0.5 * (sibling_count - 1)) * (2.0 * part_hx + 0.002)
    shifted_kfs = [
        kf.model_copy(
            update={
                "position": (
                    kf.position[0] + center_offset,
                    kf.position[1],
                    kf.position[2],
                )
            }
        )
        for kf in parent.keyframes
    ]
    return parent.model_copy(
        update={
            "object_id": child_id,
            "label": f"{parent.label} ({child_id})",
            "size_m": (part_hx, hy, hz),
            "mass_kg": max(0.02, parent.mass_kg / max(2, sibling_count)),
            "is_dynamic": True,
            "keyframes": shifted_kfs,
        }
    )


def _resolve_carriers(
    carrier_ids: set[str],
    base_by_id: dict[str, SceneObjectSpec],
    entity_by_id: dict[str, ObjectEntity],
) -> list[SceneObjectSpec]:
    carriers: list[SceneObjectSpec] = []
    for cid in sorted(carrier_ids):
        if cid in base_by_id:
            carriers.append(base_by_id[cid].model_copy(update={"is_dynamic": False}))
        else:
            carrier_spec = _synthesize_from_entity(cid, entity_by_id.get(cid)).model_copy(
                update={
                    "size_m": (0.03, 0.03, 0.03),
                    "is_dynamic": False,
                    "keyframes": [KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.16))],
                }
            )
            carriers.append(carrier_spec)
    return carriers


def _resolve_scene_objects(
    router_out: PhysicsRouterOutput,
    base_objects: list[SceneObjectSpec],
) -> tuple[list[SceneObjectSpec], list[SceneObjectSpec]]:
    base_by_id = {obj.object_id: obj.model_copy(deep=True) for obj in base_objects}
    entity_by_id = {ent.object_id: ent for ent in router_out.ikg.objects}

    split_groups: dict[str, list[str]] = defaultdict(list)
    for dec in router_out.object_decisions:
        if dec.split_parent_id is not None:
            split_groups[dec.split_parent_id].append(dec.object_id)

    split_parents = {
        parent_id: base_by_id[parent_id]
        if parent_id in base_by_id
        else _synthesize_from_entity(parent_id, entity_by_id[parent_id])
        for parent_id in split_groups.keys() & (base_by_id.keys() | entity_by_id.keys())
    }

    carrier_ids = {dec.carrier_id for dec in router_out.object_decisions if dec.carrier_id}
    payload_by_id: dict[str, SceneObjectSpec] = {}

    for dec in router_out.object_decisions:
        if dec.object_id in carrier_ids:
            continue
        if dec.object_id in base_by_id:
            spec = base_by_id[dec.object_id].model_copy(deep=True)
        elif dec.split_parent_id is not None and dec.split_parent_id in split_parents:
            siblings = split_groups[dec.split_parent_id]
            spec = _synthesize_bisected_child(
                dec.object_id,
                split_parents[dec.split_parent_id],
                siblings.index(dec.object_id),
                len(siblings),
            )
        else:
            spec = _synthesize_from_entity(dec.object_id, entity_by_id.get(dec.object_id))

        if dec.mode not in (LayeredMode.L0_OOD, LayeredMode.L0_LOW_GAIN, LayeredMode.L0_INFEASIBLE):
            spec = spec.model_copy(update={"is_dynamic": True})
        payload_by_id[dec.object_id] = spec

    # Preserve unmentioned base objects unless they were split into children or promoted to carriers.
    excluded = set(payload_by_id) | carrier_ids | set(split_groups)
    for obj_id, obj in base_by_id.items():
        if obj_id not in excluded:
            payload_by_id[obj_id] = obj.model_copy(deep=True)

    carriers = _resolve_carriers(carrier_ids, base_by_id, entity_by_id)
    payloads = list(payload_by_id.values())
    if not payloads:
        payloads = [obj.model_copy(deep=True) for obj in base_objects] or [
            _synthesize_from_entity(router_out.object_decisions[0].object_id, None)
        ]
    return payloads, carriers


def _window_release_frame(
    object_id: str,
    windows: list[HandoverWindow],
    fallback_frame: int | None,
) -> int | None:
    for win in windows:
        if object_id in win.object_ids:
            return win.start_frame
    return fallback_frame


def _compile_constraints(
    router_out: PhysicsRouterOutput,
    cues: DynamicCueSummary,
    num_frames: int,
    payload_ids: set[str],
) -> list[ConstraintSpec]:
    max_frame = max(0, num_frames - 1)
    constraints: list[ConstraintSpec] = []
    seen_ids: set[str] = set()
    existing_pairs: set[tuple[ConstraintKind, frozenset[str]]] = set()

    for spec in router_out.constraints:
        if spec.constraint_id in seen_ids:
            continue
        release = min(max_frame, spec.release_frame) if spec.release_frame is not None else None
        clamped = spec.model_copy(
            update={
                "active_from_frame": min(max_frame, spec.active_from_frame),
                "release_frame": release,
            }
        )
        constraints.append(clamped)
        seen_ids.add(clamped.constraint_id)
        existing_pairs.add((clamped.kind, frozenset((clamped.body_a, clamped.body_b))))

    split_groups: dict[str, list[str]] = defaultdict(list)
    for dec in router_out.object_decisions:
        if dec.carrier_id and dec.object_id in payload_ids:
            pair_key = (ConstraintKind.WELD, frozenset((dec.carrier_id, dec.object_id)))
            if pair_key not in existing_pairs:
                rel = _window_release_frame(dec.object_id, router_out.handover_windows, None)
                cid = f"weld_{dec.carrier_id}_{dec.object_id}"
                constraints.append(
                    ConstraintSpec(
                        constraint_id=cid,
                        kind=ConstraintKind.WELD,
                        body_a=dec.carrier_id,
                        body_b=dec.object_id,
                        active_from_frame=0,
                        release_frame=min(max_frame, rel) if rel is not None else None,
                        is_carrier_weld=True,
                    )
                )
                existing_pairs.add(pair_key)

        if dec.lineage == LineageKind.PRE_BISECTED and dec.split_parent_id:
            split_groups[dec.split_parent_id].append(dec.object_id)

        if (
            dec.lineage == LineageKind.ARTICULATED or dec.mode == LayeredMode.L1_ARTICULATED
        ) and dec.object_id in payload_ids:
            has_joint = any(
                c.kind in (ConstraintKind.HINGE, ConstraintKind.SLIDE)
                and dec.object_id in (c.body_a, c.body_b)
                for c in constraints
            )
            if not has_joint:
                parent_body = (
                    dec.carrier_id
                    if dec.carrier_id is not None and dec.carrier_id in payload_ids
                    else "world"
                )
                constraints.append(
                    ConstraintSpec(
                        constraint_id=f"hinge_{dec.object_id}",
                        kind=ConstraintKind.HINGE,
                        body_a=parent_body,
                        body_b=dec.object_id,
                        active_from_frame=0,
                        is_carrier_weld=False,
                    )
                )

    for parent_id, children in split_groups.items():
        for left_id, right_id in itertools.pairwise(children):
            pair_key = (ConstraintKind.WELD, frozenset((left_id, right_id)))
            if pair_key in existing_pairs:
                continue
            rel = _window_release_frame(
                left_id, router_out.handover_windows, cues.detected_split_frame
            )
            constraints.append(
                ConstraintSpec(
                    constraint_id=f"cohesive_{parent_id}_{left_id}_{right_id}",
                    kind=ConstraintKind.WELD,
                    body_a=left_id,
                    body_b=right_id,
                    active_from_frame=0,
                    release_frame=min(max_frame, rel) if rel is not None else None,
                    is_carrier_weld=False,
                )
            )
            existing_pairs.add(pair_key)

    return constraints


def _compile_handover_windows(
    router_out: PhysicsRouterOutput,
    constraints: list[ConstraintSpec],
    num_frames: int,
) -> list[HandoverWindow]:
    max_frame = max(0, num_frames - 1)
    windows: list[HandoverWindow] = [
        win.model_copy(
            update={
                "start_frame": min(max_frame, win.start_frame),
                "end_frame": min(max_frame, win.end_frame),
            }
        )
        for win in router_out.handover_windows
    ]
    covered_constraints = {w.constraint_to_release for w in windows if w.constraint_to_release}
    covered_objects = {oid for w in windows for oid in w.object_ids}

    for spec in constraints:
        if spec.release_frame is None or spec.constraint_id in covered_constraints:
            continue
        if spec.body_b in covered_objects:
            continue
        start = min(max_frame, spec.release_frame)
        end = min(max_frame, start + 4)
        windows.append(
            HandoverWindow(
                window_id=f"bridge_{spec.constraint_id}",
                object_ids=[spec.body_b] if spec.is_carrier_weld else [spec.body_a, spec.body_b],
                carrier_id=spec.body_a if spec.is_carrier_weld else None,
                start_frame=start,
                end_frame=end,
                source_mode=LayeredMode.L1_CARRY if spec.is_carrier_weld else LayeredMode.L2_BRIDGE,
                target_mode=LayeredMode.L3_RIGID,
                constraint_to_release=spec.constraint_id,
            )
        )
        covered_constraints.add(spec.constraint_id)
        covered_objects.add(spec.body_b)

    return windows


def _compile_cavities(
    router_out: PhysicsRouterOutput,
    object_by_id: dict[str, SceneObjectSpec],
) -> list[CavitySpec]:
    cavities = [cav.model_copy(deep=True) for cav in router_out.cavities]
    existing = {(cav.container_id, cav.occupant_id) for cav in cavities}

    for dec in router_out.object_decisions:
        if dec.lineage != LineageKind.CONTAINMENT or not dec.container_id:
            continue
        key = (dec.container_id, dec.object_id)
        if key in existing:
            continue
        container = object_by_id.get(dec.container_id)
        outer_extents = container.size_m if container is not None else (0.055, 0.055, 0.065)
        min_extent = min(outer_extents)
        wall_thickness = max(0.002, min(0.008, 0.25 * min_extent))
        cavities.append(
            CavitySpec(
                container_id=dec.container_id,
                occupant_id=dec.object_id,
                outer_half_extents_m=outer_extents,
                wall_thickness_m=wall_thickness,
                open_face="-z",
            )
        )
        existing.add(key)

    return cavities


def _compile_flex_cages(
    router_out: PhysicsRouterOutput,
    object_by_id: dict[str, SceneObjectSpec],
) -> list[FlexCageSpec]:
    cages = [cage.model_copy(deep=True) for cage in router_out.flex_cages]
    existing = {cage.object_id for cage in cages}

    for dec in router_out.object_decisions:
        if dec.lineage != LineageKind.FLEX_CAGE and dec.mode != LayeredMode.L3_FLEX:
            continue
        if dec.object_id in existing:
            continue
        obj = object_by_id.get(dec.object_id)
        young_modulus, damping = _FLEX_TIER_PARAMS[dec.stiffness_tier]
        if obj is not None:
            sx, sy, sz = obj.size_m
            spacing = (max(0.01, sx / 2.0), max(0.01, sy / 2.0), max(0.01, sz / 2.0))
            mass_kg = obj.mass_kg
        else:
            spacing = (0.03, 0.03, 0.03)
            mass_kg = 0.2
        cages.append(
            FlexCageSpec(
                object_id=dec.object_id,
                spacing_m=spacing,
                young_modulus=young_modulus,
                damping=damping,
                mass_kg=mass_kg,
                stiffness_tier=dec.stiffness_tier,
            )
        )
        existing.add(dec.object_id)

    return cages


def _compile_initial_verdicts(
    router_out: PhysicsRouterOutput,
    cues: DynamicCueSummary,
) -> list[PhysicsWorthinessVerdict]:
    start_frame, end_frame = _cue_frame_bounds(cues)
    verdicts: list[PhysicsWorthinessVerdict] = []

    for dec in router_out.object_decisions:
        if dec.mode == LayeredMode.L0_OOD or dec.lineage == LineageKind.OOD_ABSTAIN:
            verdict = evaluate_physics_worthiness(
                dec.object_id, dec, cues, kinematic_loss=0.0, physics_loss=0.0
            )
        elif dec.mode == LayeredMode.L0_INFEASIBLE:
            verdict = evaluate_physics_worthiness(
                dec.object_id, dec, cues, kinematic_loss=0.0, physics_loss=0.0, feasible=False
            )
        elif dec.mode == LayeredMode.L0_LOW_GAIN:
            verdict = evaluate_physics_worthiness(
                dec.object_id, dec, cues, kinematic_loss=0.0, physics_loss=0.0
            )
        elif dec.mode in _CONTROLLED_MODES:
            n2_active = _has_active_dof(dec, True)
            n3_trigger = _has_physical_trigger(cues)
            verdict = PhysicsWorthinessVerdict(
                object_id=dec.object_id,
                start_frame=start_frame,
                end_frame=end_frame,
                n1_reachable=True,
                n2_active_dof=n2_active,
                n3_physical_trigger=n3_trigger,
                kinematic_loss=0.0,
                physics_loss=0.0,
                delta_phys=0.0,
                committed_mode=dec.mode,
                reason=f"Compiled controlled/transition mode {dec.mode.value} from router plan.",
            )
        else:
            verdict = evaluate_physics_worthiness(
                dec.object_id, dec, cues, kinematic_loss=0.05, physics_loss=0.0
            )
        verdicts.append(verdict)

    return verdicts


def compile_router_output_to_plan(
    router_out: PhysicsRouterOutput,
    base_objects: list[SceneObjectSpec],
    cues: DynamicCueSummary,
    *,
    num_frames: int,
    fps: float = 24.0,
) -> CompiledTopologyPlan:
    """Compile discrete PhysicsRouterOutput into a predeclared single-model CompiledTopologyPlan."""
    payloads, carriers = _resolve_scene_objects(router_out, base_objects)
    payload_ids = {obj.object_id for obj in payloads}
    object_by_id = {obj.object_id: obj for obj in [*payloads, *carriers]}

    constraints = _compile_constraints(router_out, cues, num_frames, payload_ids)
    handover_windows = _compile_handover_windows(router_out, constraints, num_frames)
    cavities = _compile_cavities(router_out, object_by_id)
    flex_cages = _compile_flex_cages(router_out, object_by_id)
    verdicts = _compile_initial_verdicts(router_out, cues)
    abstained_ood = bool(verdicts) and all(v.committed_mode == LayeredMode.L0_OOD for v in verdicts)

    return CompiledTopologyPlan(
        case_token=router_out.case_token,
        num_frames=max(1, num_frames),
        fps=fps,
        floor_z=0.0,
        objects=payloads,
        carriers=carriers,
        constraints=constraints,
        handover_windows=handover_windows,
        cavities=cavities,
        flex_cages=flex_cages,
        verdicts=verdicts,
        abstained_ood=abstained_ood,
    )
