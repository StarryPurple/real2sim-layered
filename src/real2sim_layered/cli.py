"""Explicit-profile reconstruction, artifact export, and dual-track evaluation CLI."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from real2sim_layered.agent import (
    SceneExecutionResult,
    execute_factorized_scene,
    load_pipeline_profile,
    resolve_ray_consistent_contacts,
    run_preflight_checks,
)
from real2sim_layered.eval import (
    CaseArtifactPaths,
    CaseStageArtifacts,
    DualTrackRunMeta,
    ExtraMediaInputs,
    assemble_dual_track_report,
    estimate_clean_static_background,
    evaluate_prefix_tail_forecast,
    export_case_artifacts,
    format_dual_track_markdown,
)
from real2sim_layered.schemas import (
    ActivationMode,
    AssetLifterProtocol,
    CameraDepthBundle,
    CameraSpec,
    ConstitutiveKind,
    DualTrackReport,
    FactorizedReasonerProtocol,
    FactorizedSceneIR,
    ForcingKind,
    HandoverState,
    InstanceTrackBundle,
    InterfaceKind,
    LiftedAssetBundle,
    MechanicsConstraintKind,
    MvoikCase,
    PhysicalRegime,
    PipelineProfile,
    PrefixForecastMetrics,
    PreflightOutcome,
    PreflightReport,
    RuntimeConfig,
    SlotCapabilitySpec,
    TopologyKind,
    resolve_hunyuan3d_dir,
)
from real2sim_layered.sim import MuJoCoBackend, build_backend_registry
from real2sim_layered.tools import (
    DEFAULT_PROBE_MANIFEST,
    AlphaConnectedComponentTracker,
    CanonicalFloorDepthEstimator,
    GroundedSam2Tracker,
    HeuristicFactorizedReasoner,
    Hunyuan3DLifter,
    MoGe2DepthEstimator,
    OpenAICompatVlmClient,
    PassthroughPartDecomposer,
    ProceduralProxyLifter,
    VlmFactorizedReasoner,
    build_slot_capabilities,
    list_cases,
    load_case,
    load_rgba_frame,
    sample_frame_indices,
    truncate_case_prefix,
)

_BASELINE_MODES = ("none", "always_rigid", "always_l1", "no_cavity", "no_refiner")


@dataclass(frozen=True)
class ReconstructionOptions:
    """Execution controls shared by single-case and benchmark entry points."""

    num_steps: int = 60
    max_frames: int = 12
    render_frames: int | None = None
    device: str | None = None
    vlm_url: str | None = None
    vlm_model: str | None = None
    no_render: bool = False
    prefix_only: bool = False
    skip_track_b: bool = False
    asset_cache_dir: Path | None = None
    baseline_mode: str = "none"


@dataclass
class ReconstructionRun:
    """Report, serialized evidence, and paths produced by one reconstruction."""

    report: DualTrackReport
    artifacts: CaseArtifactPaths
    stages: CaseStageArtifacts


def resolve_mvoik4d_root() -> Path:
    """Resolve the dataset through the repository-owned local-resource contract."""
    return RuntimeConfig.from_env().dataset_root


def resolve_outputs_root() -> Path:
    """Resolve the output root through the repository-owned local-resource contract."""
    return RuntimeConfig.from_env().outputs_root


def _profile_preflight(
    profile: PipelineProfile,
) -> tuple[dict[str, SlotCapabilitySpec], PreflightReport]:
    available = build_slot_capabilities()
    active: dict[str, SlotCapabilitySpec] = {}
    errors = []
    for slot in (
        "mask_tracker",
        "depth_camera",
        "asset_lifter",
        "part_decomposer",
        "reasoner",
        "visual_renderer",
    ):
        plugin = profile.reasoner.plugin_id if slot == "reasoner" else getattr(profile, slot)
        if plugin is None and slot == "depth_camera":
            continue
        if plugin not in available:
            errors.append(f"Unknown {slot} plugin: {plugin!r}")
        else:
            active[slot] = available[plugin]
    report = run_preflight_checks(profile, active, build_backend_registry())
    report.errors.extend(errors)
    if report.errors:
        report.outcome = PreflightOutcome.BLOCK
    return active, report


def _require_profile(profile: PipelineProfile) -> dict[str, SlotCapabilitySpec]:
    active, report = _profile_preflight(profile)
    if report.outcome == PreflightOutcome.BLOCK:
        raise ValueError("Preflight blocked: " + "; ".join(report.errors))
    supported = {
        "mask_tracker": {"alpha_cc", "grounded_sam2"},
        "depth_camera": {"canonical_floor", "moge2_metric"},
        "asset_lifter": {"procedural_proxy", "hunyuan3d_2", "hunyuan3d_2_full"},
        "part_decomposer": {"passthrough"},
        "reasoner": {"heuristic_factorized", "vlm_factorized"},
        "visual_renderer": {"mujoco_egl"},
    }
    for slot, plugins in supported.items():
        selected = profile.reasoner.plugin_id if slot == "reasoner" else getattr(profile, slot)
        if selected not in plugins:
            raise ValueError(f"CLI has no implementation for {slot}={selected!r}")
    return active


def _optional_kwargs(factory: Any, values: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(factory).parameters
    return {key: value for key, value in values.items() if key in parameters and value is not None}


def _vlm_config(profile: PipelineProfile, options: ReconstructionOptions) -> Any:
    config = RuntimeConfig.from_env().vlm
    updates = {"base_url": options.vlm_url, "model": options.vlm_model or profile.reasoner.model_id}
    return config.model_copy(
        update={key: value for key, value in updates.items() if value is not None}
    )


def _make_tracker(profile: PipelineProfile, options: ReconstructionOptions, out_dir: Path) -> Any:
    if profile.mask_tracker == "grounded_sam2":
        return GroundedSam2Tracker(
            device=options.device or "cuda:0",
            vlm_config=_vlm_config(profile, options),
            crop_out_dir=out_dir / "01_perception" / "crops",
            mask_out_dir=out_dir / "01_perception" / "masks",
        )
    return AlphaConnectedComponentTracker(
        **_optional_kwargs(
            AlphaConnectedComponentTracker, {"crop_out_dir": out_dir / "01_perception" / "crops"}
        )
    )


def _make_depth_estimator(
    profile: PipelineProfile, options: ReconstructionOptions, out_dir: Path
) -> Any:
    if profile.depth_camera == "moge2_metric":
        return MoGe2DepthEstimator(
            device=options.device or "cuda:0",
            pointcloud_out_dir=out_dir / "01_perception" / "pointclouds",
        )
    return CanonicalFloorDepthEstimator()


def _make_lifter(
    profile: PipelineProfile, options: ReconstructionOptions, out_dir: Path
) -> AssetLifterProtocol:
    if profile.asset_lifter == "procedural_proxy":
        return ProceduralProxyLifter()
    if profile.asset_lifter == "hunyuan3d_2_full":
        return Hunyuan3DLifter(
            repo_dir=resolve_hunyuan3d_dir(),
            model_variant="full",
            enable_paint=True,
            octree_resolution=256,
            num_inference_steps=30,
            **_optional_kwargs(
                Hunyuan3DLifter, {"out_dir": out_dir / "02_assets_3d", "device": options.device}
            ),
        )
    return Hunyuan3DLifter(
        repo_dir=resolve_hunyuan3d_dir(),
        **_optional_kwargs(
            Hunyuan3DLifter, {"out_dir": out_dir / "02_assets_3d", "device": options.device}
        ),
    )


def _make_reasoner(
    profile: PipelineProfile, options: ReconstructionOptions
) -> FactorizedReasonerProtocol:
    if profile.reasoner.plugin_id == "heuristic_factorized":
        return HeuristicFactorizedReasoner()
    return VlmFactorizedReasoner(client=OpenAICompatVlmClient(config=_vlm_config(profile, options)))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _cached_paths_exist(
    tracks: InstanceTrackBundle, depth: CameraDepthBundle, assets: LiftedAssetBundle
) -> bool:
    """Verify every disk artifact referenced by cached perception/asset manifests still exists."""
    paths: list[Path] = [
        *tracks.cropped_rgba_paths.values(),
        *(p for per_f in tracks.mask_paths_by_instance.values() for p in per_f.values()),
        *depth.pointcloud_paths_by_instance.values(),
    ]
    for rec in assets.assets.values():
        if rec.mesh_path is not None:
            paths.append(rec.mesh_path)
        if rec.texture_path is not None:
            paths.append(rec.texture_path)
        paths.extend(rec.collision_mesh_paths)
        paths.extend(rec.pre_segmented_part_paths.values())
    return all(p.is_file() for p in paths)


def _load_or_build_perception_assets(
    case: MvoikCase,
    profile: PipelineProfile,
    options: ReconstructionOptions,
    out_dir: Path,
) -> tuple[InstanceTrackBundle, CameraDepthBundle, LiftedAssetBundle]:
    """Run or load leak-free cached perception, metric depth, and 3D lifted assets."""
    if options.asset_cache_dir is not None:
        slot_name = (
            f"{_safe_component(case.case_id)}__f{case.num_frames}__m{options.max_frames}"
            f"__{_safe_component(profile.mask_tracker)}"
            f"__{_safe_component(profile.depth_camera or 'none')}"
            f"__{_safe_component(profile.asset_lifter)}"
        )
        work_dir = options.asset_cache_dir / slot_name
        tracks_p = work_dir / "01_perception" / "tracks.json"
        depth_p = work_dir / "01_perception" / "depth.json"
        assets_p = work_dir / "02_assets_3d" / "assets_manifest.json"
        if tracks_p.is_file() and depth_p.is_file() and assets_p.is_file():
            tracks = InstanceTrackBundle.model_validate_json(tracks_p.read_text(encoding="utf-8"))
            depth = CameraDepthBundle.model_validate_json(depth_p.read_text(encoding="utf-8"))
            assets = LiftedAssetBundle.model_validate_json(assets_p.read_text(encoding="utf-8"))
            if _cached_paths_exist(tracks, depth, assets):
                return tracks, depth, assets
    else:
        work_dir = out_dir

    work_dir.mkdir(parents=True, exist_ok=True)
    tracker = _make_tracker(profile, options, work_dir)
    tracks = tracker.track(case, max_frames=options.max_frames)
    depth_est = _make_depth_estimator(profile, options, work_dir)
    depth = (
        depth_est.estimate(case, tracks=tracks)
        if "tracks" in inspect.signature(depth_est.estimate).parameters
        else depth_est.estimate(case)
    )
    assets = _make_lifter(profile, options, work_dir).lift(case, tracks, depth)
    if options.asset_cache_dir is not None:
        _atomic_write_text(
            work_dir / "01_perception" / "tracks.json", tracks.model_dump_json(indent=2)
        )
        _atomic_write_text(
            work_dir / "01_perception" / "depth.json", depth.model_dump_json(indent=2)
        )
        _atomic_write_text(
            work_dir / "02_assets_3d" / "assets_manifest.json", assets.model_dump_json(indent=2)
        )
    return tracks, depth, assets


def _apply_baseline_mode(
    initial: FactorizedSceneIR,
    profile: PipelineProfile,
    baseline_mode: str,
) -> tuple[FactorizedSceneIR, PipelineProfile]:
    """Transform IR/profile cleanly for controlled benchmark baselines and ablations."""
    if baseline_mode not in _BASELINE_MODES:
        raise ValueError(f"Unsupported baseline_mode={baseline_mode!r}; choose {_BASELINE_MODES}")
    if baseline_mode == "none":
        return initial, profile
    if baseline_mode == "no_refiner":
        return initial, profile.model_copy(
            update={"reasoner": profile.reasoner.model_copy(update={"max_refinement_rounds": 0})},
            deep=True,
        )
    if baseline_mode == "no_cavity":
        entities = [
            ent.model_copy(
                update={
                    "parts": [
                        part.model_copy(
                            update={
                                "interface": (
                                    InterfaceKind.CONVEX_HULL
                                    if part.interface == InterfaceKind.HOLLOW_CAVITY
                                    else part.interface
                                ),
                                "hollow_shell": None,
                            }
                        )
                        for part in ent.parts
                    ]
                }
            )
            for ent in initial.entities
        ]
        return initial.model_copy(update={"entities": entities}, deep=True), profile
    if baseline_mode == "always_rigid":
        entities = [
            ent.model_copy(
                update={
                    "forcing": ForcingKind.AUTONOMOUS,
                    "is_kinematic_carrier": False,
                    "parts": [
                        part.model_copy(
                            update={
                                "constitutive": ConstitutiveKind.RIGID,
                                "interface": InterfaceKind.CONVEX_HULL,
                                "hollow_shell": None,
                                "continuum": None,
                            }
                        )
                        for part in ent.parts
                    ],
                }
            )
            for ent in initial.entities
        ]
        return (
            initial.model_copy(update={"entities": entities, "constraints": []}, deep=True),
            profile.model_copy(
                update={
                    "reasoner": profile.reasoner.model_copy(update={"max_refinement_rounds": 0})
                },
                deep=True,
            ),
        )
    # always_l1: kinematic tracking replay without autonomous physics escalation.
    return initial, profile.model_copy(
        update={"reasoner": profile.reasoner.model_copy(update={"max_refinement_rounds": 0})},
        deep=True,
    )


def _execute_stages(
    case: MvoikCase, profile: PipelineProfile, options: ReconstructionOptions, out_dir: Path
) -> tuple[CaseStageArtifacts, SceneExecutionResult]:
    active = _require_profile(profile)
    if options.num_steps < 1 or options.max_frames < 1:
        raise ValueError("num_steps and max_frames must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks, depth, assets = _load_or_build_perception_assets(case, profile, options, out_dir)
    parts = PassthroughPartDecomposer().decompose(assets)
    reasoner = _make_reasoner(profile, options)
    initial = reasoner.propose(case, tracks, parts, depth=depth)
    initial, effective_profile = _apply_baseline_mode(initial, profile, options.baseline_mode)
    ray_res = resolve_ray_consistent_contacts(initial, depth)
    initial = ray_res.ir
    result = execute_factorized_scene(
        initial,
        effective_profile,
        build_backend_registry(),
        slot_caps=active,
        reasoner=reasoner,
        num_steps=options.num_steps,
    )
    if options.baseline_mode == "always_rigid":
        result.committed_modes = {
            ent.entity_id: ActivationMode.L3_AUTONOMOUS for ent in result.ir.entities
        }
    elif options.baseline_mode == "always_l1":
        result.committed_modes = {
            ent.entity_id: ActivationMode.L1_DRIVEN for ent in result.ir.entities
        }
    if ray_res.residual_diagnostics:
        result.preflight.warnings.extend(ray_res.residual_diagnostics)
    return CaseStageArtifacts(
        tracks=tracks,
        depth=depth,
        assets=assets,
        part_graph=parts,
        ir_initial=initial,
        ir_final=result.ir,
        revisions=result.revisions,
        execution_result=result.model_dump(mode="json"),
    ), result


def _render_dimensions(case: MvoikCase, max_width: int = 640) -> tuple[int, int]:
    width = max(32, case.width)
    height = max(32, case.height)
    if width > max_width:
        scale = max_width / float(width)
        width = max_width
        height = max(32, round(height * scale))
    return width, height


def _input_alpha_height_fraction(case: MvoikCase) -> float | None:
    """Measure observed foreground vertical fill strictly from input_frames[0] (leak-free)."""
    if not case.input_frames:
        return None
    frame_rgba = load_rgba_frame(case.input_frames[0])
    ys = np.nonzero(frame_rgba[..., 3] > 0.1)[0]
    if ys.size == 0 or frame_rgba.shape[0] <= 0:
        return None
    span = float(int(ys.max()) - int(ys.min()) + 1)
    return span / float(frame_rgba.shape[0])


def _scene_frame0_bounds(
    stages: CaseStageArtifacts,
) -> tuple[tuple[float, float, float], float]:
    """Compute initial scene center and vertical extent from reconstructed IR entities."""
    lows: list[np.ndarray] = []
    highs: list[np.ndarray] = []
    for entity in stages.ir_final.entities:
        origin = np.asarray(
            min(entity.keyframes, key=lambda key: key.frame_idx).position
            if entity.keyframes
            else (0.0, 0.0, stages.depth.floor_z_m + 0.12),
            dtype=float,
        )
        for part in entity.parts:
            center = origin + np.asarray(part.local_offset_m, dtype=float)
            half = np.asarray(part.size_m, dtype=float) * 0.5
            lows.append(center - half)
            highs.append(center + half)
    if not lows:
        return (0.0, 0.0, stages.depth.floor_z_m + 0.14), 0.14
    min_pt = np.min(np.stack(lows, axis=0), axis=0)
    max_pt = np.max(np.stack(highs, axis=0), axis=0)
    center = (min_pt + max_pt) * 0.5
    extent = max(float(max_pt[2] - min_pt[2]), float(np.max(max_pt - min_pt)) * 0.85, 0.08)
    return (float(center[0]), float(center[1]), float(center[2])), extent


def _canonical_cameras(case: MvoikCase, stages: CaseStageArtifacts) -> list[CameraSpec]:
    """Use calibrated MoGe-2 input camera when available, else input-view scale-matched ring."""
    width, height = _render_dimensions(case)
    if stages.depth.estimator_id == "moge2_metric":
        in_cam = stages.depth.camera.model_copy(update={"width": width, "height": height})
        target, _ = _scene_frame0_bounds(stages)
        dist = max(
            0.35,
            float(np.linalg.norm(np.asarray(in_cam.position) - np.asarray(target))),
        )
        tx, ty, tz = target
        cameras = [in_cam]
        for name, az_deg, el_deg in (
            ("eval_0", 0.0, 12.0),
            ("eval_1", 90.0, 12.0),
            ("eval_2", 180.0, 12.0),
            ("eval_3", 45.0, 58.0),
        ):
            az = math.radians(az_deg)
            el = math.radians(el_deg)
            horiz = dist * math.cos(el)
            cameras.append(
                CameraSpec(
                    name=name,
                    position=(
                        tx + horiz * math.sin(az),
                        ty - horiz * math.cos(az),
                        tz + dist * math.sin(el),
                    ),
                    target=target,
                    fov_deg=in_cam.fov_deg,
                    width=width,
                    height=height,
                )
            )
        return cameras

    fov_deg = 49.1
    target, scene_height = _scene_frame0_bounds(stages)
    obs_frac_h = _input_alpha_height_fraction(case)
    if obs_frac_h is not None and obs_frac_h > 0.05:
        clamped_frac = max(0.18, min(0.75, obs_frac_h))
        distance = (scene_height / clamped_frac) / (2.0 * math.tan(math.radians(fov_deg) * 0.5))
        distance = max(0.32, min(1.35, distance))
    else:
        distance = 0.65
    specs = (
        ("input", -30.0, 12.0),
        ("eval_0", 0.0, 10.0),
        ("eval_1", 90.0, 10.0),
        ("eval_2", 180.0, 10.0),
        ("eval_3", 45.0, 58.0),
    )
    tx, ty, tz = target
    cameras = []
    for name, az_deg, el_deg in specs:
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        horiz = distance * math.cos(el)
        cameras.append(
            CameraSpec(
                name=name,
                position=(
                    tx + horiz * math.sin(az),
                    ty - horiz * math.cos(az),
                    tz + distance * math.sin(el),
                ),
                target=target,
                fov_deg=fov_deg,
                width=width,
                height=height,
            )
        )
    return cameras


def _committed_render_ir(result: SceneExecutionResult) -> FactorizedSceneIR | None:
    """Build the executable rendering IR honoring committed L0/L1/L3 modes and bilateral welds."""
    part_owner = {part_id: ent.entity_id for part_id, (ent, _) in result.ir.part_map().items()}
    kept_ids = {
        entity.entity_id
        for entity in result.ir.entities
        if result.committed_modes.get(entity.entity_id) != ActivationMode.L0_OOD
    }
    welded_targets = {
        part_owner[c.part_b]
        for c in result.ir.constraints
        if c.kind
        in {
            MechanicsConstraintKind.BILATERAL_COUPLING,
            MechanicsConstraintKind.COHESIVE_INTERFACE,
        }
        and c.part_a in part_owner
        and c.part_b in part_owner
        and part_owner[c.part_a] in kept_ids
        and part_owner[c.part_b] in kept_ids
    }
    kept = []
    for entity in result.ir.entities:
        mode = result.committed_modes.get(entity.entity_id)
        if mode == ActivationMode.L0_OOD:
            continue
        # Preserve dynamic freejoint on welded targets so MuJoCo compiles a real bilateral weld.
        is_welded_child = (not entity.is_kinematic_carrier) and (entity.entity_id in welded_targets)
        kinematic = entity.is_kinematic_carrier or (
            not is_welded_child
            and mode
            in {
                ActivationMode.L1_DRIVEN,
                ActivationMode.L0_LOW_GAIN,
                ActivationMode.L0_INFEASIBLE,
            }
        )
        kept.append(entity.model_copy(update={"is_kinematic_carrier": kinematic}, deep=True))
    if not kept:
        return None
    kept_parts = {part.part_id for entity in kept for part in entity.parts}
    return result.ir.model_copy(
        update={
            "entities": kept,
            "constraints": [
                c
                for c in result.ir.constraints
                if c.part_a in kept_parts and c.part_b in kept_parts
            ],
        },
        deep=True,
    )


def _scheduled_handovers(result: SceneExecutionResult) -> list[tuple[int, HandoverState]]:
    window_start: dict[str, int] = {}
    for window in result.ir.handover_windows:
        for entity_id in window.entity_ids:
            window_start.setdefault(entity_id, window.start_frame)
    return [
        (window_start.get(state.entity_id, 0), state)
        for state in result.handover_states
        if result.committed_modes.get(state.entity_id) == ActivationMode.L3_AUTONOMOUS
    ]


def _render_execution(
    case: MvoikCase,
    stages: CaseStageArtifacts,
    result: SceneExecutionResult,
    indices: list[int],
    *,
    no_render: bool,
    include_debug: bool = False,
) -> tuple[
    dict[str, list[np.ndarray]],
    str | None,
    dict[str, list[np.ndarray]] | None,
    list[dict[str, float | int]] | None,
]:
    backend = MuJoCoBackend()
    render_ir = _committed_render_ir(result)
    if render_ir is None or any(backend.capability.missing_for(render_ir)):
        return {}, None, None, None
    session = backend.compile(render_ir)
    if no_render:
        return {}, session.mjcf_xml, None, None
    cameras = _canonical_cameras(case, stages)
    handovers = _scheduled_handovers(result)
    views = session.render_views(cameras, indices, scheduled_handovers=handovers)
    debug_passes: dict[str, list[np.ndarray]] | None = None
    debug_telemetry: list[dict[str, float | int]] | None = None
    if include_debug and cameras:
        base_cam = cameras[0]
        tile_w = min(480, base_cam.width)
        tile_h = max(32, round(base_cam.height * (tile_w / max(1, base_cam.width))))
        debug_cam = base_cam.model_copy(update={"width": tile_w, "height": tile_h})
        debug_passes, debug_telemetry = session.render_debug_orthogonal_views(
            debug_cam,
            indices,
            committed_modes=result.committed_modes,
            scheduled_handovers=handovers,
        )
    return views, session.mjcf_xml, debug_passes, debug_telemetry


def _load_gt(
    case: MvoikCase, indices: list[int], *, include_input: bool = False
) -> dict[str, list[np.ndarray]]:
    paths = dict(case.eval_views)
    if include_input:
        paths["input"] = case.input_frames
    views = {}
    for name, frames in paths.items():
        if name not in {"input", "eval_0", "eval_1", "eval_2", "eval_3"}:
            raise ValueError(f"No canonical camera for GT view {name!r}")
        if len(frames) != case.num_frames:
            raise ValueError(f"Unsynchronized GT view {name!r}: {len(frames)} != {case.num_frames}")
        target_size = _render_dimensions(case)
        views[name] = [load_rgba_frame(frames[index], target_size=target_size) for index in indices]
    return views


def _tail_indices(total_frames: int, cutoff: int, max_frames: int) -> list[int]:
    tail_len = total_frames - cutoff
    if tail_len <= max_frames:
        return list(range(cutoff, total_frames))
    return [cutoff + offset for offset in sample_frame_indices(tail_len, max_frames=max_frames)]


def reconstruct_prefix_forecast(
    case: MvoikCase,
    profile: PipelineProfile,
    options: ReconstructionOptions,
    out_dir: Path,
) -> tuple[CaseStageArtifacts, dict[str, list[np.ndarray]]]:
    """Run every inference stage on an isolated 80% prefix and render the held-out horizon."""
    prefix, cutoff = truncate_case_prefix(case, 0.8)
    stages, result = _execute_stages(prefix, profile, options, out_dir)
    tail = _tail_indices(case.num_frames, cutoff, options.max_frames)
    views, _, _, _ = _render_execution(prefix, stages, result, tail, no_render=options.no_render)
    return stages, views


def _split_lineage_slots(ir: FactorizedSceneIR) -> list[str]:
    """Map predicted split children deterministically to canonical lineage slots."""
    children = [
        entity
        for entity in ir.entities
        if entity.split_parent_id is not None or entity.topology == TopologyKind.FISSION_SPLIT
    ]
    if not children:
        children = [entity for entity in ir.entities if not entity.is_kinematic_carrier]
    return [f"child_{idx}" for idx in range(len(children))]


def _forecast_metrics(
    case: MvoikCase,
    profile: PipelineProfile,
    options: ReconstructionOptions,
    out_dir: Path,
) -> PrefixForecastMetrics | None:
    if options.no_render or not case.eval_views or case.num_frames < 2:
        return None
    stages, predicted = reconstruct_prefix_forecast(
        case, profile, options, out_dir / "prefix_forecast"
    )
    (out_dir / "prefix_forecast" / "stages.json").write_text(
        stages.model_dump_json(indent=2), encoding="utf-8"
    )
    if not predicted:
        return None
    _, cutoff = truncate_case_prefix(case, 0.8)
    tail = _tail_indices(case.num_frames, cutoff, options.max_frames)
    gt = _load_gt(case, tail)
    is_split = case.regime == PhysicalRegime.TOPOLOGICAL_SPLIT
    metrics = evaluate_prefix_tail_forecast(
        predicted,
        gt,
        total_frames=case.num_frames,
        expected_child_ids=["child_0", "child_1"] if is_split else [],
        predicted_child_ids=_split_lineage_slots(stages.ir_final) if is_split else [],
    )
    return metrics


def reconstruct_case_pipeline(
    case: MvoikCase,
    profile: PipelineProfile,
    out_dir: Path,
    *,
    options: ReconstructionOptions | None = None,
) -> ReconstructionRun:
    """Reconstruct and export one case; Track B never consumes full-clip proposals."""
    options = options or ReconstructionOptions()
    started = time.perf_counter()
    visible = truncate_case_prefix(case, 0.8)[0] if options.prefix_only else case
    stages, result = _execute_stages(visible, profile, options, out_dir)
    render_cap = (
        min(visible.num_frames, 90)
        if options.render_frames == 0
        else (options.render_frames if options.render_frames is not None else options.max_frames)
    )
    indices = sample_frame_indices(visible.num_frames, max_frames=max(1, render_cap))
    predicted, xml, debug_passes, debug_telemetry = _render_execution(
        visible,
        stages,
        result,
        indices,
        no_render=options.no_render,
        include_debug=not options.no_render,
    )
    gt = _load_gt(visible, indices, include_input=True) if predicted else {}
    static_bg = (
        estimate_clean_static_background(visible.input_frames, _render_dimensions(visible))
        if predicted
        else None
    )
    forecast = (
        None
        if (options.prefix_only or options.skip_track_b)
        else _forecast_metrics(case, profile, options, out_dir)
    )
    warnings = list(result.preflight.warnings)
    if xml is None:
        warnings.append(
            "MJCF and renders unavailable: final IR requires unsupported backend mechanics."
        )
    if not options.prefix_only and not options.no_render and case.eval_views and forecast is None:
        warnings.append("Track B unavailable: insufficient frames or unsupported prefix mechanics.")
    if predicted:
        warnings.append("Canonical cameras are uncalibrated.")
    method_tag = (
        profile.profile_name
        if options.baseline_mode == "none"
        else f"{profile.profile_name}__{options.baseline_mode}"
    )
    report = assemble_dual_track_report(
        visible,
        method_tag=method_tag,
        committed_modes=result.committed_modes,
        recon_pred_by_view=predicted if gt else None,
        recon_gt_by_view=gt or None,
        physics=result.diagnostics,
        prefix_forecast=forecast,
        meta=DualTrackRunMeta(
            backend_id=result.backend_id,
            wall_time_s=time.perf_counter() - started,
            reasoner_tokens_used=result.ir.reasoner_tokens_used,
            refinement_rounds=len(result.revisions),
            plugin_shift_warnings=tuple(warnings),
        ),
    )
    fps = stages.ir_final.fps
    if len(indices) > 1:
        fps *= (len(indices) - 1) / (indices[-1] - indices[0])
    paths = export_case_artifacts(
        out_dir,
        stages=stages,
        report=report,
        gt_views=gt,
        pred_views=predicted,
        mjcf_xml=xml,
        fps=fps,
        extra_media=ExtraMediaInputs(
            debug_passes=debug_passes,
            debug_telemetry=debug_telemetry,
            static_bg_rgb=static_bg,
        ),
    )
    return ReconstructionRun(report=report, artifacts=paths, stages=stages)


def _cmd_probe_inspect() -> None:
    manifest = DEFAULT_PROBE_MANIFEST
    print(f"Probe manifest: {manifest.name} ({len(manifest.cases)} cases)")
    for spec in manifest.cases:
        print(f"  - {spec.case_id} [{spec.regime.value}]: {spec.rationale}")


def _safe_component(value: str) -> str:
    if not value or Path(value).name != value or value in {".", ".."}:
        raise ValueError(f"Expected a single path component, got {value!r}")
    return value


def _cmd_reconstruct(args: argparse.Namespace, profile: PipelineProfile) -> None:
    _require_profile(profile)
    dataset_root = args.dataset_root if args.dataset_root is not None else resolve_mvoik4d_root()
    out_root = (
        args.out_dir
        if args.out_dir is not None
        else resolve_outputs_root() / _safe_component(profile.profile_name)
    )
    if args.case:
        case_ids = [args.case]
    elif getattr(args, "cases", None):
        case_ids = [cid.strip() for cid in args.cases.split(",") if cid.strip()]
    elif args.probe:
        case_ids = [spec.case_id for spec in DEFAULT_PROBE_MANIFEST.cases]
    else:
        case_ids = list_cases(dataset_root)
    if not case_ids:
        raise ValueError("No cases selected")
    options = ReconstructionOptions(
        num_steps=args.num_steps,
        max_frames=args.max_frames,
        render_frames=args.render_frames,
        device=args.device,
        vlm_url=args.vlm_url,
        vlm_model=args.vlm_model,
        no_render=args.no_render,
        prefix_only=args.prefix_only,
        skip_track_b=args.skip_track_b,
        asset_cache_dir=args.asset_cache_dir,
        baseline_mode=args.baseline_mode,
    )
    reports = []
    for case_id in case_ids:
        case = load_case(dataset_root, _safe_component(case_id))
        run = reconstruct_case_pipeline(case, profile, out_root / case_id, options=options)
        reports.append(run.report)
        print(f"{case_id}: {run.artifacts.root_dir}")
    if args.command == "eval-dual-track":
        (out_root / "summary_dual_track.json").write_text(
            json.dumps([report.model_dump(mode="json") for report in reports], indent=2),
            encoding="utf-8",
        )
        (out_root / "summary_dual_track.md").write_text(
            format_dual_track_markdown(reports, rollout_only=args.no_render) + "\n",
            encoding="utf-8",
        )


def _add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--num-steps", type=int, default=60)
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument(
        "--render-frames",
        type=int,
        default=None,
        help="Optional frame count for smooth video rendering (0 = all frames up to 90).",
    )
    parser.add_argument("--device")
    parser.add_argument("--vlm-url")
    parser.add_argument("--vlm-model")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument(
        "--skip-track-b",
        action="store_true",
        help="Skip 80%%-prefix Track B rollout for 2x faster visual/physics iteration.",
    )
    parser.add_argument(
        "--asset-cache-dir",
        type=Path,
        default=None,
        help="Optional leak-free cache dir for perception, depth, and lifted 3D assets.",
    )
    parser.add_argument(
        "--baseline-mode",
        choices=_BASELINE_MODES,
        default="none",
        help="Optional controlled baseline/ablation override.",
    )
    parser.set_defaults(prefix_only=False, probe=False)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="real2sim-layered")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("probe-inspect", help="Inspect the cross-regime probe manifest.")
    validation = sub.add_parser("validate-profile", help="Validate all declared profile slots.")
    validation.add_argument("--profile", type=Path, required=True)
    reconstruction = sub.add_parser("reconstruct-case", help="Reconstruct and export all stages.")
    _add_execution_arguments(reconstruction)
    reconstruction.add_argument("--case", required=True)
    reconstruction.add_argument("--prefix-only", action="store_true")
    evaluation = sub.add_parser(
        "eval-dual-track", help="Evaluate explicit cases with leak-free forecasting."
    )
    _add_execution_arguments(evaluation)
    selection = evaluation.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case")
    selection.add_argument("--cases", help="Comma-separated list of explicit MVOIK-4D case IDs.")
    selection.add_argument("--probe", action="store_true")
    selection.add_argument("--all-cases", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "probe-inspect":
        _cmd_probe_inspect()
        return
    try:
        profile = load_pipeline_profile(args.profile)
        if args.command == "validate-profile":
            _, report = _profile_preflight(profile)
            print(report.model_dump_json(indent=2))
            if report.outcome == PreflightOutcome.BLOCK:
                raise SystemExit(1)
        else:
            _cmd_reconstruct(args, profile)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        print(f"ERROR: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
