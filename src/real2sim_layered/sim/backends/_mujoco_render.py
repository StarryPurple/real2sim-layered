"""MuJoCo offscreen camera rendering and orthogonal semantic debug views."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, cast

import mujoco
import numpy as np

from real2sim_layered.schemas.ir import (
    ActivationMode,
    ConstitutiveKind,
    EntitySpec,
    FactorizedSceneIR,
    HandoverState,
    InterfaceKind,
    ObservabilityKind,
    PartSpec,
)
from real2sim_layered.schemas.models import CameraSpec
from real2sim_layered.sim._mujoco import body_name_id
from real2sim_layered.sim.backends._mujoco_skinning import FlexVisualSyncer

_mj = cast(Any, mujoco)

_ACTIVATION_RGBA: dict[ActivationMode, tuple[float, float, float, float]] = {
    ActivationMode.L3_AUTONOMOUS: (0.00, 0.62, 0.45, 1.0),
    ActivationMode.L2_BRIDGE: (0.34, 0.71, 0.91, 1.0),
    ActivationMode.L1_DRIVEN: (0.90, 0.62, 0.00, 1.0),
    ActivationMode.L0_OOD: (0.84, 0.37, 0.00, 1.0),
    ActivationMode.L0_LOW_GAIN: (0.84, 0.37, 0.00, 1.0),
    ActivationMode.L0_INFEASIBLE: (0.65, 0.22, 0.22, 1.0),
}

_CONSTITUTIVE_RGBA: dict[ConstitutiveKind, tuple[float, float, float, float]] = {
    ConstitutiveKind.RIGID: (0.00, 0.45, 0.70, 1.0),
    ConstitutiveKind.ELASTIC_SOLID: (0.80, 0.47, 0.65, 1.0),
    ConstitutiveKind.FLEXIBLE_1D_2D: (0.94, 0.89, 0.26, 1.0),
    ConstitutiveKind.PLASTIC_OR_FRACTURE: (0.84, 0.37, 0.00, 1.0),
    ConstitutiveKind.FLUID_OR_MULTIPHYSICS: (0.45, 0.45, 0.45, 1.0),
}

_INTERFACE_RGBA: dict[InterfaceKind, tuple[float, float, float, float]] = {
    InterfaceKind.HOLLOW_CAVITY: (0.00, 0.72, 0.85, 0.40),
    InterfaceKind.CONVEX_HULL: (0.18, 0.65, 0.58, 1.0),
    InterfaceKind.BOUNDARY_ATTACHMENT: (0.95, 0.76, 0.12, 1.0),
    InterfaceKind.FRICTION_SUPPORT: (0.50, 0.56, 0.68, 1.0),
}


class RenderableMuJoCoSession(Protocol):
    """Minimal session surface needed by the MuJoCo renderer helpers."""

    model: Any
    data: Any

    @property
    def scene_ir(self) -> FactorizedSceneIR: ...

    @property
    def flex_syncer(self) -> FlexVisualSyncer: ...

    def step(self, num_steps: int = 1) -> None: ...

    def snapshot(self) -> Any: ...

    def restore(self, snap: Any) -> None: ...

    def inject_state(self, state: HandoverState) -> None: ...


def camera_basis(camera: CameraSpec) -> tuple[np.ndarray, np.ndarray]:
    """Compute orthonormal (forward, up) camera vectors from a CameraSpec."""
    direction = np.asarray(camera.target, dtype=float) - np.asarray(camera.position, dtype=float)
    right = np.cross(direction, camera.up)
    if np.linalg.norm(direction) == 0 or np.linalg.norm(right) < 1e-12:
        raise ValueError("Camera direction and up must form a nondegenerate frame")
    direction /= np.linalg.norm(direction)
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    return direction, up


def configure_renderer_camera(
    renderer: Any, camera: CameraSpec, direction: np.ndarray, up: np.ndarray
) -> None:
    """Apply CameraSpec extrinsics and vertical FOV to a MuJoCo Renderer scene."""
    for view in renderer.scene.camera:
        view.pos[:] = camera.position
        view.forward[:] = direction
        view.up[:] = up
        view.frustum_center = 0
        view.frustum_top = view.frustum_near * np.tan(np.deg2rad(camera.fov_deg) / 2)
        view.frustum_bottom = -view.frustum_top


def _apply_semantic_palette(
    model: Any,
    palette_by_part: Mapping[str, tuple[float, float, float, float]],
    *,
    include_collision_group: bool,
) -> None:
    for part_id, rgba in palette_by_part.items():
        for name in (part_id, f"{part_id}__flexvis"):
            body_id = body_name_id(model, name)
            if body_id is None:
                continue
            start = int(model.body_geomadr[body_id])
            stop = start + int(model.body_geomnum[body_id])
            for gid in range(start, stop):
                if not include_collision_group and int(model.geom_group[gid]) == 3:
                    continue
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = rgba
        flex_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_FLEX, part_id))
        if flex_id >= 0 and model.nflex > 0:
            model.flex_rgba[flex_id] = rgba


def _interface_obs_rgba(entity: EntitySpec, part: PartSpec) -> tuple[float, float, float, float]:
    if part.interface == InterfaceKind.HOLLOW_CAVITY:
        return _INTERFACE_RGBA[InterfaceKind.HOLLOW_CAVITY]
    if entity.observability == ObservabilityKind.ENCLOSED_UNOBSERVED:
        return (0.86, 0.20, 0.62, 1.0)
    if entity.observability == ObservabilityKind.CONTACT_OCCLUDED:
        return (0.92, 0.50, 0.72, 1.0)
    return _INTERFACE_RGBA.get(part.interface, (0.18, 0.65, 0.58, 1.0))


def build_orthogonal_palettes(
    ir: FactorizedSceneIR, committed_modes: Mapping[str, ActivationMode]
) -> tuple[
    dict[str, tuple[float, float, float, float]],
    dict[str, tuple[float, float, float, float]],
    dict[str, tuple[float, float, float, float]],
]:
    """Build per-part RGBA lookup tables for activation, constitutive, and interface passes."""
    activation_palette: dict[str, tuple[float, float, float, float]] = {}
    constitutive_palette: dict[str, tuple[float, float, float, float]] = {}
    interface_palette: dict[str, tuple[float, float, float, float]] = {}
    for entity in ir.entities:
        mode = committed_modes.get(entity.entity_id, ActivationMode.L1_DRIVEN)
        act_rgba = _ACTIVATION_RGBA.get(mode, (0.90, 0.62, 0.00, 1.0))
        for part in entity.parts:
            activation_palette[part.part_id] = act_rgba
            constitutive_palette[part.part_id] = _CONSTITUTIVE_RGBA.get(
                part.constitutive, (0.5, 0.5, 0.5, 1.0)
            )
            interface_palette[part.part_id] = _interface_obs_rgba(entity, part)
    return activation_palette, constitutive_palette, interface_palette


def _advance_to_frame(
    session: RenderableMuJoCoSession,
    frame: int,
    pending: list[tuple[int, HandoverState]],
    handover_idx: int,
) -> int:
    fps = session.scene_ir.fps
    timestep = session.model.opt.timestep
    while handover_idx < len(pending) and pending[handover_idx][0] <= frame:
        h_frame, h_state = pending[handover_idx]
        h_steps = round((h_frame / fps - session.data.time) / timestep)
        if h_steps > 0:
            session.step(h_steps)
        session.inject_state(h_state)
        handover_idx += 1
    steps = round((frame / fps - session.data.time) / timestep)
    session.step(max(0, steps))
    return handover_idx


def _frame_contact_telemetry(data: Any, frame: int) -> dict[str, float | int]:
    ncon = int(data.ncon)
    max_pen_m = max(
        (-float(data.contact[i].dist) for i in range(ncon) if float(data.contact[i].dist) < 0.0),
        default=0.0,
    )
    return {"frame_idx": frame, "ncon": ncon, "max_pen_mm": round(max_pen_m * 1000.0, 2)}


def _render_debug_pass(
    session: RenderableMuJoCoSession,
    renderer: Any,
    camera: CameraSpec,
    basis: tuple[np.ndarray, np.ndarray],
    *,
    palette: Mapping[str, tuple[float, float, float, float]] | None,
    show_col_group: bool,
    show_contacts: bool,
) -> np.ndarray:
    if palette is not None:
        _apply_semantic_palette(session.model, palette, include_collision_group=show_col_group)
    options = _mj.MjvOption()
    options.geomgroup[3] = 1 if show_col_group else 0
    options.flexgroup[3] = 1 if show_col_group else 0
    options.geomgroup[5] = 1
    if show_contacts:
        options.flags[_mj.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
    renderer.update_scene(session.data, scene_option=options)
    configure_renderer_camera(renderer, camera, basis[0], basis[1])
    return np.asarray(renderer.render(), dtype=np.uint8)


def render_camera_rgba(session: RenderableMuJoCoSession, camera: CameraSpec) -> np.ndarray:
    """Render one RGBA frame (RGB in [0, 1], binary foreground alpha in {0, 1})."""
    direction, up = camera_basis(camera)
    model = session.model
    width, height = model.vis.global_.offwidth, model.vis.global_.offheight
    model.vis.global_.offwidth = max(width, camera.width)
    model.vis.global_.offheight = max(height, camera.height)
    try:
        session.flex_syncer.sync()
        with _mj.Renderer(model, height=camera.height, width=camera.width) as renderer:
            options = _mj.MjvOption()
            options.geomgroup[3] = 0
            options.flexgroup[3] = 0
            options.geomgroup[5] = 1
            renderer.disable_segmentation_rendering()
            renderer.update_scene(session.data, scene_option=options)
            configure_renderer_camera(renderer, camera, direction, up)
            rgb = renderer.render().astype(np.float32) / 255
            renderer.enable_segmentation_rendering()
            try:
                segmentation = renderer.render()
            finally:
                renderer.disable_segmentation_rendering()
            floor_id = _mj.mj_name2id(model, _mj.mjtObj.mjOBJ_GEOM, "__floor")
            foreground = (segmentation[..., 1] == _mj.mjtObj.mjOBJ_GEOM) & (
                segmentation[..., 0] != floor_id
            )
            foreground |= segmentation[..., 1] == _mj.mjtObj.mjOBJ_FLEX
            alpha = foreground.astype(np.float32)[..., None]
            return np.concatenate((rgb, alpha), axis=2)
    finally:
        session.flex_syncer.restore()
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height


def render_views(
    session: RenderableMuJoCoSession,
    cameras: list[CameraSpec],
    frame_indices: list[int],
    *,
    scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
) -> dict[str, list[np.ndarray]]:
    """Render absolute frame times at IR fps without mutating the session state."""
    if len({camera.name for camera in cameras}) != len(cameras):
        raise ValueError("Camera names must be unique")
    if any(
        frame < 0 or frame / session.scene_ir.fps < session.data.time - 1e-9
        for frame in frame_indices
    ):
        raise ValueError("Cannot render frames preceding the current simulation time")
    checkpoint = session.snapshot()
    frames: dict[str, dict[int, np.ndarray]] = {camera.name: {} for camera in cameras}
    pending = sorted(scheduled_handovers or [], key=lambda item: item[0])
    handover_idx = 0
    try:
        for frame in sorted(set(frame_indices)):
            handover_idx = _advance_to_frame(session, frame, pending, handover_idx)
            for camera in cameras:
                frames[camera.name][frame] = render_camera_rgba(session, camera)
    finally:
        session.restore(checkpoint)
    return {
        camera.name: [frames[camera.name][frame].copy() for frame in frame_indices]
        for camera in cameras
    }


def render_debug_orthogonal_views(
    session: RenderableMuJoCoSession,
    camera: CameraSpec,
    frame_indices: list[int],
    *,
    committed_modes: Mapping[str, ActivationMode],
    scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
) -> tuple[dict[str, list[np.ndarray]], list[dict[str, float | int]]]:
    """Render 4 orthogonal debug passes (textured, activation, constitutive, interface) in one pass."""
    if any(
        frame < 0 or frame / session.scene_ir.fps < session.data.time - 1e-9
        for frame in frame_indices
    ):
        raise ValueError("Cannot render frames preceding the current simulation time")
    basis = camera_basis(camera)
    act_pal, const_pal, iface_pal = build_orthogonal_palettes(session.scene_ir, committed_modes)
    pass_specs: tuple[
        tuple[str, Mapping[str, tuple[float, float, float, float]] | None, bool, bool], ...
    ] = (
        ("textured", None, False, False),
        ("activation", act_pal, False, False),
        ("constitutive", const_pal, False, False),
        ("interface_contacts", iface_pal, True, True),
    )
    model = session.model
    checkpoint = session.snapshot()
    orig_geom_rgba = model.geom_rgba.copy()
    orig_geom_matid = model.geom_matid.copy()
    orig_flex_rgba = model.flex_rgba.copy() if model.nflex > 0 else None
    width, height = model.vis.global_.offwidth, model.vis.global_.offheight
    model.vis.global_.offwidth = max(width, camera.width)
    model.vis.global_.offheight = max(height, camera.height)
    rendered: dict[str, dict[int, np.ndarray]] = {spec[0]: {} for spec in pass_specs}
    telemetry_by_frame: dict[int, dict[str, float | int]] = {}
    pending = sorted(scheduled_handovers or [], key=lambda item: item[0])
    handover_idx = 0

    def _restore_appearance() -> None:
        model.geom_rgba[:] = orig_geom_rgba
        model.geom_matid[:] = orig_geom_matid
        if orig_flex_rgba is not None:
            model.flex_rgba[:] = orig_flex_rgba

    try:
        with _mj.Renderer(model, height=camera.height, width=camera.width) as renderer:
            renderer.disable_segmentation_rendering()
            for frame in sorted(set(frame_indices)):
                handover_idx = _advance_to_frame(session, frame, pending, handover_idx)
                session.flex_syncer.sync(renderer)
                telemetry_by_frame[frame] = _frame_contact_telemetry(session.data, frame)
                for name, palette, show_col, show_con in pass_specs:
                    _restore_appearance()
                    rendered[name][frame] = _render_debug_pass(
                        session,
                        renderer,
                        camera,
                        basis,
                        palette=palette,
                        show_col_group=show_col,
                        show_contacts=show_con,
                    )
    finally:
        session.flex_syncer.restore()
        _restore_appearance()
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height
        session.restore(checkpoint)

    return (
        {spec[0]: [rendered[spec[0]][f].copy() for f in frame_indices] for spec in pass_specs},
        [dict(telemetry_by_frame[frame]) for frame in frame_indices],
    )
