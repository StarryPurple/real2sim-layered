"""MuJoCo MJCF compiler and offscreen kinematic/foreground RGBA renderer."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import mujoco
import numpy as np

from real2sim_layered.schemas import (
    CameraSpec,
    CoarseSceneSpec,
    CompiledTopologyPlan,
    KeyframePose,
    SceneObjectSpec,
)
from real2sim_layered.sim._mujoco import (
    MujocoFatalError,
    build_weld_schedule,
    foreground_scene_option,
    geom_name_id,
    joint_qpos_adr,
    load_mjcf_model,
    mj_forward,
    mj_step,
    new_mj_data,
    resolve_weld_schedule,
)


def _camera_xyaxes(cam: CameraSpec) -> str:
    """Compute MuJoCo camera `xyaxes` (right_xyz up_xyz) looking from position to target."""
    pos = np.array(cam.position, dtype=np.float64)
    target = np.array(cam.target, dtype=np.float64)
    forward = target - pos
    norm = float(np.linalg.norm(forward))
    forward = np.array([0.0, 1.0, 0.0]) if norm < 1e-8 else forward / norm
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward, world_up))) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    right /= max(1e-8, float(np.linalg.norm(right)))
    up = np.cross(right, forward)
    up /= max(1e-8, float(np.linalg.norm(up)))
    vals = [*right.tolist(), *up.tolist()]
    return " ".join(f"{v:.5f}" for v in vals)


def _uses_ellipsoid(obj: SceneObjectSpec) -> bool:
    return obj.primitive == "sphere" and any(
        abs(kf.scale[0] - kf.scale[1]) > 1e-4 or abs(kf.scale[0] - kf.scale[2]) > 1e-4
        for kf in obj.keyframes
    )


def _geom_type_and_size_str(obj: SceneObjectSpec) -> tuple[str, str]:
    hx, hy, hz = obj.size_m
    if _uses_ellipsoid(obj):
        r = max(0.01, (hx + hy + hz) / 3.0)
        return "ellipsoid", f"{r:.4f} {r:.4f} {r:.4f}"
    if obj.primitive == "sphere":
        r = max(0.01, (hx + hy + hz) / 3.0)
        return "sphere", f"{r:.4f}"
    if obj.primitive in ("cylinder", "capsule"):
        r = max(0.01, 0.5 * (hx + hy))
        return obj.primitive, f"{r:.4f} {max(0.01, hz):.4f}"
    return obj.primitive, f"{max(0.01, hx):.4f} {max(0.01, hy):.4f} {max(0.01, hz):.4f}"


def _euler_to_quat_wxyz(euler_xyz: tuple[float, float, float]) -> tuple[float, float, float, float]:
    rx, ry, rz = euler_xyz
    cx, sx = math.cos(0.5 * rx), math.sin(0.5 * rx)
    cy, sy = math.cos(0.5 * ry), math.sin(0.5 * ry)
    cz, sz = math.cos(0.5 * rz), math.sin(0.5 * rz)
    return (
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    )


def interpolate_object_pose(
    keyframes: list[KeyframePose],
    frame_idx: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Linearly interpolate (position, euler_xyz, scale) for `frame_idx` across sorted keyframes."""
    ordered = sorted(keyframes, key=lambda k: k.frame_idx)
    if frame_idx <= ordered[0].frame_idx:
        return ordered[0].position, ordered[0].euler_xyz, ordered[0].scale
    if frame_idx >= ordered[-1].frame_idx:
        return ordered[-1].position, ordered[-1].euler_xyz, ordered[-1].scale

    for left, right in itertools.pairwise(ordered):
        if left.frame_idx <= frame_idx <= right.frame_idx:
            span = max(1, right.frame_idx - left.frame_idx)
            alpha = (frame_idx - left.frame_idx) / float(span)
            pos = tuple(
                left.position[i] * (1.0 - alpha) + right.position[i] * alpha for i in range(3)
            )
            eul = tuple(
                left.euler_xyz[i] * (1.0 - alpha) + right.euler_xyz[i] * alpha for i in range(3)
            )
            scl = tuple(left.scale[i] * (1.0 - alpha) + right.scale[i] * alpha for i in range(3))
            return (pos[0], pos[1], pos[2]), (eul[0], eul[1], eul[2]), (scl[0], scl[1], scl[2])
    return ordered[-1].position, ordered[-1].euler_xyz, ordered[-1].scale


def _collect_mesh_assets(
    scene: CoarseSceneSpec,
    include_floor: bool,
) -> tuple[list[str], dict[str, list[str]], dict[str, str]]:
    """Build `<asset>` XML lines for mesh-backed objects, returning collision names & material map."""
    asset_lines: list[str] = []
    col_names: dict[str, list[str]] = {}
    mat_names: dict[str, str] = {}

    for obj in scene.objects:
        if not obj.visual_mesh_path or not Path(obj.visual_mesh_path).is_file():
            continue
        safe_id = escape(obj.object_id)
        vis_file = escape(str(Path(obj.visual_mesh_path).resolve()))
        asset_lines.append(f'    <mesh name="{safe_id}_vis_mesh" file="{vis_file}"/>')
        if obj.texture_path and Path(obj.texture_path).is_file():
            tex_file = escape(str(Path(obj.texture_path).resolve()))
            asset_lines.append(f'    <texture name="{safe_id}_tex" type="2d" file="{tex_file}"/>')
            asset_lines.append(
                f'    <material name="{safe_id}_mat" texture="{safe_id}_tex" '
                'specular="0.15" shininess="0.2"/>'
            )
            mat_names[obj.object_id] = f"{safe_id}_mat"
        if include_floor:
            names: list[str] = []
            for idx, col_path in enumerate(obj.collision_mesh_paths):
                if Path(col_path).is_file():
                    cname = f"{safe_id}_col_{idx}"
                    cfile = escape(str(Path(col_path).resolve()))
                    asset_lines.append(f'    <mesh name="{cname}" file="{cfile}"/>')
                    names.append(cname)
            if names:
                col_names[obj.object_id] = names
    return asset_lines, col_names, mat_names


def _append_object_geoms(
    lines: list[str],
    obj: SceneObjectSpec,
    safe_id: str,
    rgba_s: str,
    include_floor: bool,
    col_names: dict[str, list[str]],
    mat_names: dict[str, str],
) -> None:
    has_vis_mesh = bool(obj.visual_mesh_path and Path(obj.visual_mesh_path).is_file())
    if has_vis_mesh and include_floor and obj.object_id in col_names:
        hulls = col_names[obj.object_id]
        part_mass = max(0.01, obj.mass_kg / float(len(hulls)))
        for idx, cname in enumerate(hulls):
            lines.append(
                f'      <geom name="{safe_id}_col_{idx}_geom" type="mesh" mesh="{cname}" '
                f'mass="{part_mass:.4f}" friction="{obj.friction:.3f} 0.01 0.001" rgba="{rgba_s}"/>'
            )
        return
    if has_vis_mesh:
        mat_attr = (
            f'material="{mat_names[obj.object_id]}"'
            if obj.object_id in mat_names
            else f'rgba="{rgba_s}"'
        )
        lines.append(
            f'      <geom name="{safe_id}_geom" type="mesh" mesh="{safe_id}_vis_mesh" '
            f'mass="{obj.mass_kg:.4f}" friction="{obj.friction:.3f} 0.01 0.001" {mat_attr}/>'
        )
        return
    geom_type, size_s = _geom_type_and_size_str(obj)
    lines.append(
        f'      <geom name="{safe_id}_geom" type="{geom_type}" size="{size_s}" '
        f'mass="{obj.mass_kg:.4f}" friction="{obj.friction:.3f} 0.01 0.001" rgba="{rgba_s}"/>'
    )


def build_mjcf_xml(scene: CoarseSceneSpec, include_floor: bool = True) -> str:
    """Compile a CoarseSceneSpec into an executable MuJoCo MJCF XML string."""
    asset_lines, col_names, mat_names = _collect_mesh_assets(scene, include_floor=include_floor)
    lines = [
        f'<mujoco model="{escape(scene.case_id)}">',
        '  <option gravity="0 0 -9.81" timestep="0.005"/>',
        '  <visual><rgba haze="0 0 0 0"/></visual>',
    ]
    if asset_lines:
        lines.append("  <asset>")
        lines.extend(asset_lines)
        lines.append("  </asset>")
    lines.extend(
        [
            "  <worldbody>",
            '    <light pos="0.5 -1.2 1.8" dir="-0.2 0.6 -0.8" diffuse="0.9 0.9 0.9"/>',
            '    <light pos="-1.0 1.0 1.5" dir="0.4 -0.4 -0.8" diffuse="0.5 0.5 0.5"/>',
        ]
    )
    if include_floor:
        lines.append(
            f'    <geom name="floor" type="plane" pos="0 0 {scene.floor_z:.4f}" '
            'size="3 3 0.1" rgba="0.95 0.95 0.95 1" friction="0.7 0.01 0.001"/>'
        )
    for cam in scene.cameras:
        pos_s = " ".join(f"{v:.4f}" for v in cam.position)
        xy_s = _camera_xyaxes(cam)
        lines.append(
            f'    <camera name="{escape(cam.name)}" pos="{pos_s}" '
            f'xyaxes="{xy_s}" fovy="{cam.fov_y_deg:.2f}"/>'
        )

    for obj in scene.objects:
        kf0 = sorted(obj.keyframes, key=lambda k: k.frame_idx)[0]
        pos_s = " ".join(f"{v:.4f}" for v in kf0.position)
        quat_s = " ".join(f"{v:.5f}" for v in _euler_to_quat_wxyz(kf0.euler_xyz))
        rgba_s = " ".join(f"{v:.4f}" for v in obj.color_rgba)
        safe_id = escape(obj.object_id)
        lines.append(f'    <body name="{safe_id}" pos="{pos_s}" quat="{quat_s}">')
        if obj.is_dynamic:
            lines.append(f'      <freejoint name="{safe_id}_jnt"/>')
        _append_object_geoms(lines, obj, safe_id, rgba_s, include_floor, col_names, mat_names)
        lines.append("    </body>")

    lines.extend(["  </worldbody>", "</mujoco>"])
    return "\n".join(lines) + "\n"


def _quat_wxyz_to_euler_xyz(
    quat: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    w, x, y, z = quat
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return (roll, pitch, yaw)


def simulate_mujoco_keyframes(
    scene: CoarseSceneSpec,
    frame_indices: list[int],
) -> CoarseSceneSpec:
    """Roll out MuJoCo dynamics from frame 0 and record simulated poses at `frame_indices`."""
    model = load_mjcf_model(build_mjcf_xml(scene, include_floor=True))
    data = new_mj_data(model)
    dt = float(model.opt.timestep)

    body_qpos_adr: dict[str, int] = {}
    for obj in scene.objects:
        if obj.is_dynamic:
            adr = joint_qpos_adr(model, f"{obj.object_id}_jnt")
            if adr is not None:
                body_qpos_adr[obj.object_id] = adr

    ordered_frames = sorted(set(frame_indices))
    recorded: dict[str, list[KeyframePose]] = {obj.object_id: [] for obj in scene.objects}
    mj_forward(model, data)

    cur_step = 0
    for frame_idx in ordered_frames:
        target_step = max(0, round((frame_idx / scene.fps) / dt))
        while cur_step < target_step:
            mj_step(model, data)
            cur_step += 1

        for obj in scene.objects:
            adr = body_qpos_adr.get(obj.object_id)
            if adr is None or not np.all(np.isfinite(data.qpos[adr : adr + 7])):
                pos, eul, _ = interpolate_object_pose(obj.keyframes, frame_idx)
            else:
                q = data.qpos[adr : adr + 7]
                pos = (float(q[0]), float(q[1]), float(q[2]))
                eul = _quat_wxyz_to_euler_xyz((float(q[3]), float(q[4]), float(q[5]), float(q[6])))
            recorded[obj.object_id].append(
                KeyframePose(frame_idx=frame_idx, position=pos, euler_xyz=eul)
            )

    new_objs = [
        obj.model_copy(update={"keyframes": recorded[obj.object_id]}) for obj in scene.objects
    ]
    return scene.model_copy(update={"objects": new_objs})


def _apply_geom_scale(
    model: Any,
    obj: SceneObjectSpec,
    gid: int,
    base_sz: np.ndarray,
    scl: tuple[float, float, float],
) -> None:
    if obj.primitive == "sphere" and not _uses_ellipsoid(obj):
        model.geom_size[gid][0] = max(0.005, float(base_sz[0]) * float(np.mean(scl)))
    elif obj.primitive in ("cylinder", "capsule"):
        model.geom_size[gid][0] = max(0.005, float(base_sz[0]) * 0.5 * (scl[0] + scl[1]))
        model.geom_size[gid][1] = max(0.005, float(base_sz[1]) * scl[2])
    else:
        model.geom_size[gid][:] = np.maximum(0.005, base_sz * np.array(scl, dtype=np.float64))


def render_coarse_scene_mujoco(
    scene: CoarseSceneSpec,
    frame_indices: list[int],
    views: list[str],
    width: int = 160,
    height: int = 120,
) -> dict[str, list[np.ndarray]]:
    """Render kinematic keyframe-interpolated CoarseSceneSpec across views as float32 RGBA."""
    # Omit floor plane during foreground RGBA rendering so alpha matches segmented object masks.
    model = load_mjcf_model(build_mjcf_xml(scene, include_floor=False))
    data = new_mj_data(model)

    body_qpos_adr: dict[str, int] = {}
    geom_base_sizes: dict[str, tuple[int, np.ndarray]] = {}
    for obj in scene.objects:
        if obj.is_dynamic:
            adr = joint_qpos_adr(model, f"{obj.object_id}_jnt")
            if adr is not None:
                body_qpos_adr[obj.object_id] = adr
        if not obj.visual_mesh_path:
            geom_id = geom_name_id(model, f"{obj.object_id}_geom")
            if geom_id is not None:
                geom_base_sizes[obj.object_id] = (geom_id, model.geom_size[geom_id].copy())

    available_cams = {cam.name for cam in scene.cameras}
    active_views = [v for v in views if v in available_cams]

    def advance(frame_idx: int) -> None:
        for obj in scene.objects:
            pos, eul, scl = interpolate_object_pose(obj.keyframes, frame_idx)
            adr = body_qpos_adr.get(obj.object_id)
            if adr is not None:
                data.qpos[adr : adr + 3] = pos
                data.qpos[adr + 3 : adr + 7] = _euler_to_quat_wxyz(eul)
            if obj.object_id in geom_base_sizes:
                gid, base_sz = geom_base_sizes[obj.object_id]
                _apply_geom_scale(model, obj, gid, base_sz, scl)
        mj_forward(model, data)

    return _render_rgba(model, data, frame_indices, active_views, (width, height), advance)


def _render_rgba(
    model: Any,
    data: Any,
    frame_indices: list[int],
    views: list[str],
    size: tuple[int, int],
    advance: Callable[[int], None],
) -> dict[str, list[np.ndarray]]:
    rendered: dict[str, list[np.ndarray]] = {name: [] for name in views}
    if not views:
        return rendered

    width, height = size
    options = foreground_scene_option()
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for frame_idx in frame_indices:
            advance(frame_idx)
            for view_name in views:
                renderer.update_scene(data, camera=view_name, scene_option=options)
                rgb = renderer.render().astype(np.float32) / 255.0
                renderer.enable_segmentation_rendering()
                seg = renderer.render()
                renderer.disable_segmentation_rendering()
                alpha = (seg[..., 0] >= 0).astype(np.float32)
                rendered[view_name].append(np.concatenate([rgb, alpha[..., None]], axis=-1))
    return rendered


def render_compiled_scene_mujoco(
    mjcf_xml: str,
    plan: CompiledTopologyPlan,
    cameras: list[CameraSpec],
    frame_indices: list[int],
    size: tuple[int, int] = (160, 120),
) -> dict[str, list[np.ndarray]]:
    """Replay compiled dynamics at source-frame times and render synchronized foreground RGBA."""
    if frame_indices != sorted(set(frame_indices)) or any(
        not 0 <= frame < plan.num_frames for frame in frame_indices
    ):
        raise ValueError("Render indices must be unique, ordered, and within the clip")
    root = ET.fromstring(mjcf_xml)
    world = root.find("worldbody")
    if world is None:
        raise ValueError("Compiled MJCF is missing worldbody")
    floor = world.find("geom[@name='floor']")
    if floor is not None:
        floor.set("group", "5")
    for camera in cameras:
        ET.SubElement(
            world,
            "camera",
            name=camera.name,
            pos=" ".join(str(value) for value in camera.position),
            xyaxes=_camera_xyaxes(camera),
            fovy=str(camera.fov_y_deg),
        )

    model = load_mjcf_model(ET.tostring(root, encoding="unicode"))
    data = new_mj_data(model)
    steps_per_frame = 1.0 / (plan.fps * float(model.opt.timestep))
    num_steps = math.ceil(plan.num_frames * steps_per_frame)
    events = resolve_weld_schedule(
        model, build_weld_schedule(plan, steps_per_frame, num_steps), num_steps
    )

    step = 0

    def advance(frame_idx: int) -> None:
        nonlocal step
        target_step = round(frame_idx * steps_per_frame)
        while step < target_step:
            for eq_id, active in events.pop(step, {}).items():
                data.eq_active[eq_id] = active
            mj_step(model, data)
            step += 1
        for eq_id, active in events.pop(step, {}).items():
            data.eq_active[eq_id] = active
        mj_forward(model, data)

    try:
        return _render_rgba(
            model, data, frame_indices, [cam.name for cam in cameras], size, advance
        )
    except MujocoFatalError as exc:
        raise RuntimeError(str(exc)) from exc
