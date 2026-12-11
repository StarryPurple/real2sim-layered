#!/usr/bin/env python3
"""Side-by-side counterfactual physical perturbation demo: Selective Real2Sim vs always_l1."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import cv2
import imageio
import mujoco
import numpy as np

from real2sim_layered.schemas import (
    ActivationMode,
    CameraDepthBundle,
    CameraSpec,
    ConstitutiveKind,
    EntitySpec,
    EvaluationReport,
    FactorizedSceneIR,
    MechanicsConstraintKind,
    PartSpec,
    PhysicsBackendProtocol,
)
from real2sim_layered.sim import MuJoCoSession, build_backend_registry

_mj = cast(Any, mujoco)

PerturbationKind = Literal["impulse", "remove_support"]

_LATERAL_IMPULSE_MPS = 1.5
_FLOOR_DROP_M = 0.5
_VIDEO_FPS = 30.0
_RENDER_WIDTH = 480
_RENDER_HEIGHT = 360
_HEADER_HEIGHT = 58
_DIVIDER_WIDTH = 4

_MUJOCO_CONSTITUTIVE = frozenset(
    {
        ConstitutiveKind.RIGID,
        ConstitutiveKind.ELASTIC_SOLID,
        ConstitutiveKind.FLEXIBLE_1D_2D,
    }
)
_STRUCTURAL_CONSTRAINTS = frozenset(
    {
        MechanicsConstraintKind.REVOLUTE_JOINT,
        MechanicsConstraintKind.PRISMATIC_JOINT,
        MechanicsConstraintKind.BOUNDARY_ATTACHMENT,
    }
)
_WELD_CONSTRAINTS = frozenset(
    {
        MechanicsConstraintKind.BILATERAL_COUPLING,
        MechanicsConstraintKind.COHESIVE_INTERFACE,
    }
)


@dataclass(frozen=True)
class CounterfactualDemoResult:
    """Summary of a completed counterfactual perturbation rollout and rendered MP4."""

    case_id: str
    perturbation: PerturbationKind
    out_mp4: Path
    num_steps: int
    perturb_step: int
    l3_entity_ids: tuple[str, ...]
    max_l3_position_delta_m: float


def _sanitize_part(part: PartSpec, *, force_rigid: bool) -> PartSpec:
    updates: dict[str, Any] = {}
    if part.mesh_path is not None and not part.mesh_path.is_file():
        updates["mesh_path"] = None
        updates["texture_path"] = None
        updates["collision_mesh_paths"] = []
    else:
        if part.texture_path is not None and not part.texture_path.is_file():
            updates["texture_path"] = None
        if part.collision_mesh_paths:
            updates["collision_mesh_paths"] = [
                path for path in part.collision_mesh_paths if path.is_file()
            ]
    needs_rigid = force_rigid or part.constitutive not in _MUJOCO_CONSTITUTIVE
    if needs_rigid:
        updates["constitutive"] = ConstitutiveKind.RIGID
        updates["mechanical_domain"] = None
        updates["continuum"] = None
        updates["attachments"] = []
    return part.model_copy(update=updates, deep=True)


def _build_rollout_ir(
    ir: FactorizedSceneIR,
    *,
    dynamic_entity_ids: set[str],
    floor_z_offset: float = 0.0,
) -> FactorizedSceneIR:
    entities: list[EntitySpec] = []
    part_owner: dict[str, tuple[bool, ConstitutiveKind, bool]] = {}
    for entity in ir.entities:
        is_dynamic = entity.entity_id in dynamic_entity_ids
        parts = [_sanitize_part(part, force_rigid=not is_dynamic) for part in entity.parts]
        for part in parts:
            part_owner[part.part_id] = (
                not is_dynamic,
                part.constitutive,
                part.hollow_shell is not None,
            )
        entities.append(
            entity.model_copy(
                update={"is_kinematic_carrier": not is_dynamic, "parts": parts},
                deep=True,
            )
        )

    kept_constraints = []
    for constraint in ir.constraints:
        if constraint.part_a not in part_owner or constraint.part_b not in part_owner:
            continue
        kin_a, const_a, has_hollow_a = part_owner[constraint.part_a]
        kin_b, const_b, _ = part_owner[constraint.part_b]
        if constraint.kind in _STRUCTURAL_CONSTRAINTS and (
            kin_b or const_a != ConstitutiveKind.RIGID
        ):
            continue
        if constraint.kind in _WELD_CONSTRAINTS and (
            const_a != ConstitutiveKind.RIGID or const_b != ConstitutiveKind.RIGID
        ):
            continue
        if constraint.kind == MechanicsConstraintKind.HOLLOW_SHELL_COLLIDER and not has_hollow_a:
            continue
        if (
            constraint.kind
            in {MechanicsConstraintKind.REVOLUTE_JOINT, MechanicsConstraintKind.PRISMATIC_JOINT}
            and const_b != ConstitutiveKind.RIGID
        ):
            continue
        if kin_a and kin_b and constraint.kind in (_STRUCTURAL_CONSTRAINTS | _WELD_CONSTRAINTS):
            continue
        kept_constraints.append(constraint.model_copy(deep=True))

    return ir.model_copy(
        update={
            "floor_z_m": ir.floor_z_m + floor_z_offset,
            "entities": entities,
            "constraints": kept_constraints,
            "handover_windows": [],
        },
        deep=True,
    )


def _select_camera(
    ir: FactorizedSceneIR,
    case_dir: Path,
    perturbation: PerturbationKind,
) -> CameraSpec:
    depth_path = case_dir / "01_perception" / "depth.json"
    if depth_path.is_file():
        bundle = CameraDepthBundle.model_validate(
            json.loads(depth_path.read_text(encoding="utf-8"))
        )
        cam = bundle.camera
        target = list(cam.target)
        pos = np.asarray(cam.position, dtype=np.float64)
        if perturbation == "remove_support":
            target[2] -= 0.16
            tgt_arr = np.asarray(target, dtype=np.float64)
            pos = tgt_arr + 1.25 * (pos - tgt_arr)
        return cam.model_copy(
            update={
                "position": (float(pos[0]), float(pos[1]), float(pos[2])),
                "target": (float(target[0]), float(target[1]), float(target[2])),
                "width": _RENDER_WIDTH,
                "height": _RENDER_HEIGHT,
            }
        )

    pts = [
        np.asarray(entity.keyframes[0].position, dtype=np.float64)
        for entity in ir.entities
        if entity.keyframes
    ]
    center = (
        np.mean(np.stack(pts, axis=0), axis=0)
        if pts
        else np.array([0.0, 0.0, ir.floor_z_m + 0.1], dtype=np.float64)
    )
    radius = max(float(np.linalg.norm(pt - center)) for pt in pts) if len(pts) > 1 else 0.25
    span = max(0.45, radius * 2.6)
    z_shift = -0.18 if perturbation == "remove_support" else 0.0
    dist_mult = 2.2 if perturbation == "remove_support" else 1.8
    return CameraSpec(
        name="counterfactual_cam",
        position=(
            float(center[0] + 0.35 * span),
            float(center[1] - dist_mult * span),
            float(center[2] + 0.85 * span),
        ),
        target=(float(center[0]), float(center[1]), float(center[2] + z_shift)),
        up=(0.0, 0.0, 1.0),
        fov_deg=45.0,
        width=_RENDER_WIDTH,
        height=_RENDER_HEIGHT,
    )


def _camera_basis(camera: CameraSpec) -> tuple[np.ndarray, np.ndarray]:
    forward = np.asarray(camera.target, dtype=np.float64) - np.asarray(
        camera.position, dtype=np.float64
    )
    right = np.cross(forward, np.asarray(camera.up, dtype=np.float64))
    forward /= max(float(np.linalg.norm(forward)), 1e-12)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, forward)
    return forward, up


def _render_rgb_frame(
    session: MuJoCoSession,
    renderer: Any,
    camera: CameraSpec,
    basis: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    session.flex_syncer.sync(renderer)
    options = _mj.MjvOption()
    options.geomgroup[3] = 0
    options.flexgroup[3] = 0
    options.geomgroup[5] = 1
    renderer.update_scene(session.data, scene_option=options)
    for view in renderer.scene.camera:
        view.pos[:] = camera.position
        view.forward[:] = basis[0]
        view.up[:] = basis[1]
        view.frustum_center = 0
        view.frustum_top = view.frustum_near * np.tan(np.deg2rad(camera.fov_deg) / 2.0)
        view.frustum_bottom = -view.frustum_top
    return np.asarray(renderer.render(), dtype=np.uint8)


def _compile_mujoco(backend: PhysicsBackendProtocol, ir: FactorizedSceneIR) -> MuJoCoSession:
    import xml.etree.ElementTree as ET

    session = backend.compile(ir)
    if not isinstance(session, MuJoCoSession):
        raise TypeError(f"Expected MuJoCoSession from mujoco backend, got {type(session)!r}")
    root = ET.fromstring(session.mjcf_xml)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1="0.86 0.91 0.97",
        rgb2="0.97 0.98 1.00",
        width="256",
        height="256",
    )
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    hl = visual.find("headlight")
    if hl is not None:
        hl.set("ambient", "0.52 0.52 0.52")
        hl.set("diffuse", "0.55 0.55 0.55")
        hl.set("specular", "0.10 0.10 0.10")
    return MuJoCoSession(ET.tostring(root, encoding="unicode"), ir)


def _apply_lateral_impulse(
    session: MuJoCoSession,
    l3_entity_ids: set[str],
    delta_vx_mps: float,
) -> None:
    model = session.model
    data = session.data
    for entity in session.scene_ir.entities:
        if entity.entity_id not in l3_entity_ids:
            continue
        for part in entity.parts:
            body_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_BODY, part.part_id))
            if body_id >= 0 and int(model.body_jntnum[body_id]) > 0:
                jnt_id = int(model.body_jntadr[body_id])
                if int(model.jnt_type[jnt_id]) == int(_mj.mjtJoint.mjJNT_FREE):
                    dof_adr = int(model.jnt_dofadr[jnt_id])
                    data.qvel[dof_adr] += delta_vx_mps
            flex_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_FLEX, part.part_id))
            if flex_id >= 0 and int(model.nflex) > 0:
                start = int(model.flex_vertadr[flex_id])
                count = int(model.flex_vertnum[flex_id])
                for vert_idx in range(start, start + count):
                    vbody = int(model.flex_vertbodyid[vert_idx])
                    if vbody > 0 and int(model.body_jntnum[vbody]) > 0:
                        vjnt = int(model.body_jntadr[vbody])
                        vdof = int(model.jnt_dofadr[vjnt])
                        data.qvel[vdof] += delta_vx_mps
    _mj.mj_forward(model, data)


def _recompile_with_floor_drop(
    backend: PhysicsBackendProtocol,
    old_session: MuJoCoSession,
    drop_m: float,
) -> MuJoCoSession:
    dropped_ir = old_session.scene_ir.model_copy(
        update={"floor_z_m": old_session.scene_ir.floor_z_m - drop_m},
        deep=True,
    )
    new_session = _compile_mujoco(backend, dropped_ir)
    new_session.data.time = float(old_session.data.time)
    if new_session.data.qpos.shape == old_session.data.qpos.shape:
        new_session.data.qpos[:] = old_session.data.qpos
    if new_session.data.qvel.shape == old_session.data.qvel.shape:
        new_session.data.qvel[:] = old_session.data.qvel
    if new_session.data.mocap_pos.shape == old_session.data.mocap_pos.shape:
        new_session.data.mocap_pos[:] = old_session.data.mocap_pos
    if new_session.data.mocap_quat.shape == old_session.data.mocap_quat.shape:
        new_session.data.mocap_quat[:] = old_session.data.mocap_quat
    if new_session.data.eq_active.shape == old_session.data.eq_active.shape:
        new_session.data.eq_active[:] = old_session.data.eq_active
    _mj.mj_forward(new_session.model, new_session.data)
    return new_session


def _entity_world_position(session: MuJoCoSession, entity_id: str) -> np.ndarray | None:
    entity = next((e for e in session.scene_ir.entities if e.entity_id == entity_id), None)
    if entity is None:
        return None
    for part in entity.parts:
        body_id = int(_mj.mj_name2id(session.model, _mj.mjtObj.mjOBJ_BODY, part.part_id))
        if body_id >= 0:
            return np.asarray(session.data.xpos[body_id], dtype=np.float64).copy()
        flex_id = int(_mj.mj_name2id(session.model, _mj.mjtObj.mjOBJ_FLEX, part.part_id))
        if flex_id >= 0 and int(session.model.flex_vertnum[flex_id]) > 0:
            start = int(session.model.flex_vertadr[flex_id])
            count = int(session.model.flex_vertnum[flex_id])
            verts = np.asarray(session.data.flexvert_xpos[start : start + count], dtype=np.float64)
            return np.mean(verts, axis=0)
    return None


def _compose_side_by_side(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    *,
    case_id: str,
    perturbation: PerturbationKind,
    sim_time_s: float,
    perturbed: bool,
    l3_count: int,
    total_entities: int,
) -> np.ndarray:
    height, width = left_rgb.shape[:2]
    total_w = width * 2 + _DIVIDER_WIDTH
    total_h = height + _HEADER_HEIGHT
    total_w += total_w % 2
    total_h += total_h % 2

    canvas = np.full((total_h, total_w, 3), (22, 30, 46), dtype=np.uint8)
    canvas[_HEADER_HEIGHT : _HEADER_HEIGHT + height, :width] = left_rgb
    canvas[_HEADER_HEIGHT : _HEADER_HEIGHT + height, width : width + _DIVIDER_WIDTH] = (58, 72, 96)
    canvas[
        _HEADER_HEIGHT : _HEADER_HEIGHT + height,
        width + _DIVIDER_WIDTH : width * 2 + _DIVIDER_WIDTH,
    ] = right_rgb

    perturb_desc = (
        f"+{_LATERAL_IMPULSE_MPS:.1f} m/s X-Impulse"
        if perturbation == "impulse"
        else f"Remove Support (floor z -{_FLOOR_DROP_M:.1f}m)"
    )
    status_tag = "PERTURBATION ACTIVE" if perturbed else "PRE-PERTURBATION"
    status_color = (255, 110, 90) if perturbed else (160, 180, 205)

    cv2.putText(
        canvas,
        f"{case_id} | {perturb_desc} | L3={l3_count}/{total_entities} | t={sim_time_s:.2f}s",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 240, 248),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"[{status_tag}]",
        (total_w - 220, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        status_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Selective Real2Sim (L3 Autonomous)",
        (12, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (95, 225, 175),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "always_l1 (Kinematic Freeze)",
        (width + _DIVIDER_WIDTH + 12, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 185, 75),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _open_renderer(session: MuJoCoSession, camera: CameraSpec) -> Any:
    model = session.model
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), camera.width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), camera.height)
    return _mj.Renderer(model, height=camera.height, width=camera.width)


def _write_h264_mp4(frames: list[np.ndarray], out_mp4: Path, fps: float) -> Path:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        out_mp4,
        format="FFMPEG",
        mode="I",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    with writer:
        for frame in frames:
            writer.append_data(frame)
    return out_mp4


def _max_l3_delta(
    selective_session: MuJoCoSession,
    always_l1_session: MuJoCoSession,
    l3_ids: set[str],
) -> float:
    delta = 0.0
    for eid in l3_ids:
        pos_sel = _entity_world_position(selective_session, eid)
        pos_l1 = _entity_world_position(always_l1_session, eid)
        if pos_sel is not None and pos_l1 is not None:
            delta = max(delta, float(np.linalg.norm(pos_sel - pos_l1)))
    return delta


def _rollout_frames(
    backend: PhysicsBackendProtocol,
    selective_session: MuJoCoSession,
    always_l1_session: MuJoCoSession,
    *,
    camera: CameraSpec,
    case_id: str,
    perturbation: PerturbationKind,
    l3_ids: set[str],
    num_steps: int,
) -> tuple[list[np.ndarray], int, float]:
    basis = _camera_basis(camera)
    perturb_step = max(1, min(num_steps - 1, num_steps // 6))
    total_entities = len(selective_session.scene_ir.entities)
    frames: list[np.ndarray] = []
    max_delta_m = 0.0
    sel_renderer = _open_renderer(selective_session, camera)
    l1_renderer = _open_renderer(always_l1_session, camera)
    try:
        for step_idx in range(num_steps):
            if step_idx == perturb_step:
                if perturbation == "impulse":
                    _apply_lateral_impulse(selective_session, l3_ids, _LATERAL_IMPULSE_MPS)
                else:
                    sel_renderer.close()
                    l1_renderer.close()
                    selective_session = _recompile_with_floor_drop(
                        backend, selective_session, _FLOOR_DROP_M
                    )
                    always_l1_session = _recompile_with_floor_drop(
                        backend, always_l1_session, _FLOOR_DROP_M
                    )
                    sel_renderer = _open_renderer(selective_session, camera)
                    l1_renderer = _open_renderer(always_l1_session, camera)

            target_t = step_idx / _VIDEO_FPS
            if target_t > selective_session.time_s + 1e-9:
                selective_session.advance_to(target_t)
            if target_t > always_l1_session.time_s + 1e-9:
                always_l1_session.advance_to(target_t)

            max_delta_m = max(
                max_delta_m,
                _max_l3_delta(selective_session, always_l1_session, l3_ids),
            )
            left_rgb = _render_rgb_frame(selective_session, sel_renderer, camera, basis)
            right_rgb = _render_rgb_frame(always_l1_session, l1_renderer, camera, basis)
            frames.append(
                _compose_side_by_side(
                    left_rgb,
                    right_rgb,
                    case_id=case_id,
                    perturbation=perturbation,
                    sim_time_s=target_t,
                    perturbed=step_idx >= perturb_step,
                    l3_count=len(l3_ids),
                    total_entities=total_entities,
                )
            )
    finally:
        sel_renderer.close()
        l1_renderer.close()
    return frames, perturb_step, max_delta_m


def run_counterfactual_demo(
    case_dir: Path,
    out_mp4: Path,
    *,
    perturbation: PerturbationKind = "impulse",
    num_steps: int = 90,
) -> CounterfactualDemoResult:
    """Compile Selective Real2Sim vs always_l1 rollouts and render side-by-side MP4."""
    if num_steps < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps}")
    ir_path = case_dir / "03_factorized_ir" / "ir_final.json"
    report_path = case_dir / "report.json"
    if not ir_path.is_file():
        raise FileNotFoundError(f"Missing IR file: {ir_path}")
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing report file: {report_path}")

    ir = FactorizedSceneIR.model_validate(json.loads(ir_path.read_text(encoding="utf-8")))
    report = EvaluationReport.model_validate(json.loads(report_path.read_text(encoding="utf-8")))
    l3_ids = {
        eid for eid, mode in report.committed_modes.items() if mode == ActivationMode.L3_AUTONOMOUS
    }

    backend = build_backend_registry().get("mujoco")
    selective_session = _compile_mujoco(backend, _build_rollout_ir(ir, dynamic_entity_ids=l3_ids))
    always_l1_session = _compile_mujoco(backend, _build_rollout_ir(ir, dynamic_entity_ids=set()))
    camera = _select_camera(ir, case_dir, perturbation)

    frames, perturb_step, max_delta_m = _rollout_frames(
        backend,
        selective_session,
        always_l1_session,
        camera=camera,
        case_id=report.case_id,
        perturbation=perturbation,
        l3_ids=l3_ids,
        num_steps=num_steps,
    )
    _write_h264_mp4(frames, out_mp4, fps=_VIDEO_FPS)
    return CounterfactualDemoResult(
        case_id=report.case_id,
        perturbation=perturbation,
        out_mp4=out_mp4,
        num_steps=num_steps,
        perturb_step=perturb_step,
        l3_entity_ids=tuple(sorted(l3_ids)),
        max_l3_position_delta_m=max_delta_m,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Render side-by-side counterfactual perturbation demo (Selective Real2Sim vs always_l1)."
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
        help="Case directory containing 03_factorized_ir/ir_final.json and report.json.",
    )
    parser.add_argument(
        "--out-mp4",
        type=Path,
        required=True,
        help="Destination path for the rendered side-by-side H.264 MP4 video.",
    )
    parser.add_argument(
        "--perturbation",
        choices=("impulse", "remove_support"),
        default="impulse",
        help="Counterfactual perturbation to apply (default: impulse).",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=90,
        help="Number of rendered rollout steps at 30 FPS (default: 90).",
    )
    args = parser.parse_args(argv)
    result = run_counterfactual_demo(
        args.case_dir,
        args.out_mp4,
        perturbation=cast(PerturbationKind, args.perturbation),
        num_steps=args.num_steps,
    )
    print(
        f"Rendered counterfactual demo ({result.perturbation}) for {result.case_id}: "
        f"{result.out_mp4} (L3={list(result.l3_entity_ids)}, "
        f"max_l3_delta={result.max_l3_position_delta_m:.4f}m)"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
