"""MuJoCo offscreen camera rendering and orthogonal semantic debug views."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from typing import Any, Protocol, cast

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter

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
from real2sim_layered.schemas.pipeline import RenderPassBundle
from real2sim_layered.sim._mujoco import body_name_id
from real2sim_layered.sim.backends._mujoco_skinning import FlexVisualSyncer

_mj = cast(Any, mujoco)

_SHADOW_FLOOR_MIN = 0.35
_SHADOW_BLUR_SIGMA = 2.2

_ACTIVATION_RGBA: dict[ActivationMode, tuple[float, float, float, float]] = {
    ActivationMode.L3_AUTONOMOUS: (0.00, 0.62, 0.45, 1.0),
    ActivationMode.L2_BRIDGE: (0.34, 0.71, 0.91, 1.0),
    ActivationMode.L1_DRIVEN: (0.90, 0.62, 0.00, 1.0),
    ActivationMode.L0_OOD: (0.84, 0.37, 0.00, 1.0),
    ActivationMode.L0_LOW_GAIN: (0.84, 0.37, 0.00, 1.0),
    ActivationMode.L0_INFEASIBLE: (0.65, 0.22, 0.22, 1.0),
    ActivationMode.L0_UNVERIFIABLE: (0.55, 0.45, 0.72, 1.0),
    ActivationMode.L0_INCONSISTENT: (0.75, 0.20, 0.35, 1.0),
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
    _configure_studio_lights(renderer, camera)
    configure_renderer_camera(renderer, camera, basis[0], basis[1])
    return np.asarray(renderer.render(), dtype=np.uint8)


def _default_render_options() -> Any:
    options = _mj.MjvOption()
    options.geomgroup[3] = 0
    options.flexgroup[3] = 0
    options.geomgroup[5] = 1
    return options


def _shadow_clip_for_camera(model: Any, camera: CameraSpec, orig_clip: float) -> float:
    cam_dist = float(
        np.linalg.norm(
            np.asarray(camera.position, dtype=np.float64)
            - np.asarray(camera.target, dtype=np.float64)
        )
    )
    extent = max(float(model.stat.extent), 1e-3)
    return max(orig_clip, max(4.0, 2.5 * cam_dist) / extent)


def _studio_camera_frame(camera: CameraSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit (forward, right, key_dir) vectors in the camera's front hemisphere."""
    target = np.asarray(camera.target, dtype=np.float32)
    cam_forward = target - np.asarray(camera.position, dtype=np.float32)
    cam_norm = float(np.linalg.norm(cam_forward))
    if cam_norm > 1e-6:
        cam_forward = cam_forward / cam_norm
    else:
        cam_forward = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    cam_right = np.cross(cam_forward, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    if float(np.linalg.norm(cam_right)) < 1e-6:
        cam_right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        cam_right = cam_right / float(np.linalg.norm(cam_right))
    key_dir = 0.52 * cam_forward + 0.55 * cam_right + np.array([0.0, 0.0, -0.65], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    return cam_forward, cam_right, key_dir


def _configure_studio_lights(renderer: Any, camera: CameraSpec) -> None:
    """Configure unit-gain front-hemisphere key + soft fill studio lights on the scene."""
    renderer.scene.flags[_mj.mjtRndFlag.mjRND_SHADOW] = 1
    target = np.asarray(camera.target, dtype=np.float32)
    cam_dist = float(
        np.linalg.norm(
            np.asarray(camera.position, dtype=np.float64)
            - np.asarray(camera.target, dtype=np.float64)
        )
    )
    shadow_dist = max(1.5, cam_dist)
    cam_forward, cam_right, key_dir = _studio_camera_frame(camera)
    fill_dir = 0.78 * cam_forward - 0.42 * cam_right + np.array([0.0, 0.0, -0.45], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)

    # Calibrated so a front-facing surface receives ~1.0 total gain (no highlight clipping or darkening).
    renderer.scene.nlight = 3
    key = renderer.scene.lights[0]
    key.type = int(_mj.mjtLightType.mjLIGHT_DIRECTIONAL)
    key.headlight = 0
    key.castshadow = 1
    key.dir[:] = key_dir
    key.pos[:] = target - shadow_dist * key_dir
    key.ambient[:] = (0.16, 0.16, 0.16)
    key.diffuse[:] = (0.45, 0.45, 0.45)
    key.specular[:] = (0.08, 0.08, 0.08)

    fill = renderer.scene.lights[1]
    fill.type = int(_mj.mjtLightType.mjLIGHT_DIRECTIONAL)
    fill.headlight = 0
    fill.castshadow = 0
    fill.dir[:] = fill_dir
    fill.pos[:] = target - shadow_dist * fill_dir
    fill.ambient[:] = (0.08, 0.08, 0.08)
    fill.diffuse[:] = (0.18, 0.18, 0.18)
    fill.specular[:] = (0.0, 0.0, 0.0)

    rim = renderer.scene.lights[2]
    rim.type = int(_mj.mjtLightType.mjLIGHT_DIRECTIONAL)
    rim.headlight = 0
    rim.castshadow = 0
    rim.dir[:] = cam_forward
    rim.pos[:] = np.asarray(camera.position, dtype=np.float32)
    rim.ambient[:] = (0.04, 0.04, 0.04)
    rim.diffuse[:] = (0.20, 0.20, 0.20)
    rim.specular[:] = (0.0, 0.0, 0.0)


def _render_shadow_transmittance(
    model: Any,
    data: Any,
    renderer: Any,
    camera: CameraSpec,
    basis: tuple[np.ndarray, np.ndarray],
    floor_mask: np.ndarray,
    floor_id: int,
) -> np.ndarray:
    """Render physical floor shadow transmittance in [0.35, 1.0] (1.0 off-floor)."""
    if floor_id < 0 or not np.any(floor_mask):
        return np.ones((camera.height, camera.width), dtype=np.float32)

    orig_rgba = model.geom_rgba[floor_id].copy()
    orig_matid = int(model.geom_matid[floor_id])
    orig_clip = float(model.vis.map.shadowclip)
    target = np.asarray(camera.target, dtype=np.float32)
    cam_dist = float(
        np.linalg.norm(
            np.asarray(camera.position, dtype=np.float64)
            - np.asarray(camera.target, dtype=np.float64)
        )
    )
    shadow_dist = max(1.5, cam_dist)
    try:
        model.geom_rgba[floor_id] = (1.0, 1.0, 1.0, 1.0)
        model.geom_matid[floor_id] = -1
        model.vis.map.shadowclip = _shadow_clip_for_camera(model, camera, orig_clip)
        renderer.disable_segmentation_rendering()
        renderer.update_scene(data, scene_option=_default_render_options())
        configure_renderer_camera(renderer, camera, basis[0], basis[1])
        renderer.scene.flags[_mj.mjtRndFlag.mjRND_SHADOW] = 1
        renderer.scene.nlight = 1
        light = renderer.scene.lights[0]
        light.type = int(_mj.mjtLightType.mjLIGHT_DIRECTIONAL)
        light.headlight = 0
        light.ambient[:] = (0.0, 0.0, 0.0)
        light.diffuse[:] = (1.0, 1.0, 1.0)
        light.specular[:] = (0.0, 0.0, 0.0)

        acc_shadow = np.zeros((camera.height, camera.width), dtype=np.float32)
        acc_unlit = np.zeros((camera.height, camera.width), dtype=np.float32)
        _, cam_right, key_dir = _studio_camera_frame(camera)
        jitter_up = np.cross(cam_right, key_dir)
        jitter_up /= max(float(np.linalg.norm(jitter_up)), 1e-6)
        dome_samples = (
            (key_dir, 3.0),
            (key_dir + 0.09 * cam_right, 1.0),
            (key_dir - 0.09 * cam_right, 1.0),
            (key_dir + 0.09 * jitter_up, 1.0),
            (key_dir - 0.09 * jitter_up, 1.0),
        )
        for raw_dir, weight in dome_samples:
            light_dir = np.asarray(raw_dir, dtype=np.float32)
            light_dir /= np.linalg.norm(light_dir)
            light.dir[:] = light_dir
            light.pos[:] = target - shadow_dist * light_dir
            light.castshadow = 1
            lit_shadow = renderer.render().astype(np.float32).mean(axis=2) / 255.0
            light.castshadow = 0
            lit_floor = renderer.render().astype(np.float32).mean(axis=2) / 255.0
            acc_shadow += weight * lit_shadow
            acc_unlit += weight * lit_floor
    finally:
        model.geom_rgba[floor_id] = orig_rgba
        model.geom_matid[floor_id] = orig_matid
        model.vis.map.shadowclip = orig_clip

    raw = np.where(floor_mask, acc_shadow / np.maximum(acc_unlit, 1e-3), 1.0).astype(np.float32)
    mask_f = floor_mask.astype(np.float32)
    num = gaussian_filter(raw * mask_f, sigma=_SHADOW_BLUR_SIGMA)
    den = gaussian_filter(mask_f, sigma=_SHADOW_BLUR_SIGMA)
    soft = np.where(floor_mask, num / np.maximum(den, 1e-6), 1.0)
    return np.where(floor_mask, np.clip(soft, _SHADOW_FLOOR_MIN, 1.0), 1.0).astype(np.float32)


def _render_camera_with_renderer(
    session: RenderableMuJoCoSession,
    renderer: Any,
    camera: CameraSpec,
    basis: tuple[np.ndarray, np.ndarray],
    *,
    include_shadow: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    model = session.model
    orig_clip = float(model.vis.map.shadowclip)
    try:
        model.vis.map.shadowclip = _shadow_clip_for_camera(model, camera, orig_clip)
        renderer.disable_segmentation_rendering()
        renderer.update_scene(session.data, scene_option=_default_render_options())
        _configure_studio_lights(renderer, camera)
        configure_renderer_camera(renderer, camera, basis[0], basis[1])
        rgb = renderer.render().astype(np.float32) / 255.0
        renderer.enable_segmentation_rendering()
        try:
            segmentation = renderer.render()
        finally:
            renderer.disable_segmentation_rendering()
    finally:
        model.vis.map.shadowclip = orig_clip

    floor_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_GEOM, "__floor"))
    is_geom = segmentation[..., 1] == _mj.mjtObj.mjOBJ_GEOM
    foreground = (is_geom & (segmentation[..., 0] != floor_id)) | (
        segmentation[..., 1] == _mj.mjtObj.mjOBJ_FLEX
    )
    alpha = foreground.astype(np.float32)[..., None]
    rgba = np.concatenate((rgb, alpha), axis=2)
    if not include_shadow:
        return rgba, None
    floor_mask = is_geom & (segmentation[..., 0] == floor_id)
    shadow = _render_shadow_transmittance(
        model, session.data, renderer, camera, basis, floor_mask, floor_id
    )
    return rgba, shadow


@contextmanager
def frame0_silhouette_renderer(
    session: RenderableMuJoCoSession,
    width: int,
    height: int,
    *,
    scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
) -> Iterator[Callable[[CameraSpec], np.ndarray]]:
    """Reuse one segmentation-only EGL renderer at frame 0 for fast camera alignment."""
    model = session.model
    checkpoint = session.snapshot()
    orig_offwidth, orig_offheight = model.vis.global_.offwidth, model.vis.global_.offheight
    model.vis.global_.offwidth = max(orig_offwidth, width)
    model.vis.global_.offheight = max(orig_offheight, height)
    floor_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_GEOM, "__floor"))
    options = _default_render_options()
    try:
        for frame_idx, state in sorted(scheduled_handovers or [], key=lambda item: item[0]):
            if frame_idx <= 0:
                session.inject_state(state)
        with _mj.Renderer(model, height=height, width=width) as renderer:
            session.flex_syncer.sync(renderer)

            def _render_candidate(camera: CameraSpec) -> np.ndarray:
                basis = camera_basis(camera)
                renderer.enable_segmentation_rendering()
                try:
                    renderer.update_scene(session.data, scene_option=options)
                    configure_renderer_camera(renderer, camera, basis[0], basis[1])
                    segmentation = renderer.render()
                finally:
                    renderer.disable_segmentation_rendering()
                is_geom = segmentation[..., 1] == _mj.mjtObj.mjOBJ_GEOM
                foreground = (is_geom & (segmentation[..., 0] != floor_id)) | (
                    segmentation[..., 1] == _mj.mjtObj.mjOBJ_FLEX
                )
                rgba = np.zeros((height, width, 4), dtype=np.float32)
                rgba[..., 3] = foreground.astype(np.float32)
                return rgba

            yield _render_candidate
    finally:
        session.flex_syncer.restore()
        model.vis.global_.offwidth, model.vis.global_.offheight = orig_offwidth, orig_offheight
        session.restore(checkpoint)


def render_camera_rgba(session: RenderableMuJoCoSession, camera: CameraSpec) -> np.ndarray:
    """Render one RGBA frame (RGB in [0, 1], binary foreground alpha in {0, 1})."""
    basis = camera_basis(camera)
    model = session.model
    width, height = model.vis.global_.offwidth, model.vis.global_.offheight
    model.vis.global_.offwidth = max(width, camera.width)
    model.vis.global_.offheight = max(height, camera.height)
    try:
        with _mj.Renderer(model, height=camera.height, width=camera.width) as renderer:
            session.flex_syncer.sync(renderer)
            rgba, _ = _render_camera_with_renderer(
                session, renderer, camera, basis, include_shadow=False
            )
            return rgba
    finally:
        session.flex_syncer.restore()
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height


def render_views_with_passes(
    session: RenderableMuJoCoSession,
    cameras: list[CameraSpec],
    frame_indices: list[int],
    *,
    scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
    include_shadows: bool = True,
) -> RenderPassBundle:
    """Render foreground RGBA and optional floor shadow transmittance reusing EGL renderers."""
    if len({camera.name for camera in cameras}) != len(cameras):
        raise ValueError("Camera names must be unique")
    if any(
        frame < 0 or frame / session.scene_ir.fps < session.data.time - 1e-9
        for frame in frame_indices
    ):
        raise ValueError("Cannot render frames preceding the current simulation time")
    bases = {camera.name: camera_basis(camera) for camera in cameras}
    if not cameras or not frame_indices:
        empty_rgba = {camera.name: [] for camera in cameras}
        empty_sh = {camera.name: [] for camera in cameras} if include_shadows else {}
        return RenderPassBundle(foreground_rgba=empty_rgba, shadow_transmittance=empty_sh)

    model = session.model
    checkpoint = session.snapshot()
    orig_offwidth, orig_offheight = model.vis.global_.offwidth, model.vis.global_.offheight
    model.vis.global_.offwidth = max(orig_offwidth, *(camera.width for camera in cameras))
    model.vis.global_.offheight = max(orig_offheight, *(camera.height for camera in cameras))

    frames: dict[str, dict[int, np.ndarray]] = {camera.name: {} for camera in cameras}
    shadows: dict[str, dict[int, np.ndarray]] = {camera.name: {} for camera in cameras}
    pending = sorted(scheduled_handovers or [], key=lambda item: item[0])
    handover_idx = 0
    try:
        with ExitStack() as stack:
            renderers: dict[tuple[int, int], Any] = {}
            for camera in cameras:
                size_key = (camera.width, camera.height)
                if size_key not in renderers:
                    renderers[size_key] = stack.enter_context(
                        _mj.Renderer(model, height=camera.height, width=camera.width)
                    )
            for frame in sorted(set(frame_indices)):
                handover_idx = _advance_to_frame(session, frame, pending, handover_idx)
                for renderer in renderers.values():
                    session.flex_syncer.sync(renderer)
                for camera in cameras:
                    renderer = renderers[(camera.width, camera.height)]
                    rgba, shadow = _render_camera_with_renderer(
                        session,
                        renderer,
                        camera,
                        bases[camera.name],
                        include_shadow=include_shadows,
                    )
                    frames[camera.name][frame] = rgba
                    if shadow is not None:
                        shadows[camera.name][frame] = shadow
    finally:
        session.flex_syncer.restore()
        model.vis.global_.offwidth, model.vis.global_.offheight = orig_offwidth, orig_offheight
        session.restore(checkpoint)

    return RenderPassBundle(
        foreground_rgba={
            camera.name: [frames[camera.name][frame].copy() for frame in frame_indices]
            for camera in cameras
        },
        shadow_transmittance=(
            {
                camera.name: [shadows[camera.name][frame].copy() for frame in frame_indices]
                for camera in cameras
            }
            if include_shadows
            else {}
        ),
    )


def render_views(
    session: RenderableMuJoCoSession,
    cameras: list[CameraSpec],
    frame_indices: list[int],
    *,
    scheduled_handovers: list[tuple[int, HandoverState]] | None = None,
) -> dict[str, list[np.ndarray]]:
    """Render absolute frame times at IR fps without mutating the session state."""
    return render_views_with_passes(
        session,
        cameras,
        frame_indices,
        scheduled_handovers=scheduled_handovers,
        include_shadows=False,
    ).foreground_rgba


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
