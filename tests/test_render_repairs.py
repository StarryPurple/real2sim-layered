"""Tests for SO(3)-covariant flex skinning, studio shadow transmittance, and renderer reuse."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from real2sim_layered.sim.backends._mujoco_skinning import (
    FlexVisualBinding,
    _bind_flex_1d,
    _bind_flex_2d,
    _bind_flex_3d,
    deform_flex_vertices,
)


def _dummy_mesh_arrays(num_verts: int) -> tuple[np.ndarray, np.ndarray]:
    verts = np.zeros((num_verts, 3), dtype=np.float32)
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (num_verts, 1))
    return verts, normals


def test_flex_skinning_3d_rigid_rotation_covariant() -> None:
    nx, ny, nz = 3, 4, 3
    xs = np.linspace(-0.08, 0.08, nx)
    ys = np.linspace(-0.12, 0.12, ny)
    zs = np.linspace(-0.05, 0.15, nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    base_grid = np.stack((gx, gy, gz), axis=-1)
    # Give the rest grid a non-trivial initial orientation as well.
    rest_rot = Rotation.from_euler("xyz", [15.0, -20.0, 30.0], degrees=True).as_matrix()
    grid = base_grid @ rest_rot.T + np.array([0.1, -0.2, 0.3])
    rest_flex = grid.reshape(-1, 3)

    rng = np.random.default_rng(42)
    # Include interior vertices and vertices protruding well outside the cage.
    v_world = np.vstack(
        (
            rng.uniform(-0.18, 0.18, size=(40, 3)) @ rest_rot.T + np.array([0.1, -0.2, 0.3]),
            np.array(
                [
                    [0.35, 0.15, 0.48],
                    [-0.25, -0.45, 0.02],
                    [0.10, -0.20, 0.72],
                ],
                dtype=np.float64,
            ),
        )
    )
    indices, weights, residual, rest_basis_inv = _bind_flex_3d(grid, v_world, rest_flex)
    assert float(np.max(np.linalg.norm(residual, axis=1))) > 0.05

    dummy_v, dummy_n = _dummy_mesh_arrays(len(v_world))
    binding = FlexVisualBinding(
        flex_id=0,
        mesh_id=0,
        geom_id=0,
        dim=3,
        indices=indices,
        weights=weights,
        rest_residual=residual,
        rest_mesh_vert=dummy_v,
        rest_mesh_normal=dummy_n,
        rest_basis_inv=rest_basis_inv,
    )

    np.testing.assert_allclose(deform_flex_vertices(binding, rest_flex), v_world, atol=1e-12)

    rot = (
        Rotation.from_euler("z", 60.0, degrees=True)
        * Rotation.from_euler("x", 90.0, degrees=True)
        * Rotation.from_euler("y", 25.0, degrees=True)
    ).as_matrix()
    trans = np.array([0.7, -0.4, 1.2], dtype=np.float64)
    curr_flex = rest_flex @ rot.T + trans
    expected = v_world @ rot.T + trans
    deformed = deform_flex_vertices(binding, curr_flex)
    assert float(np.max(np.abs(deformed - expected))) < 1e-5

    # Degenerate collapsed grid should stay finite without NaN/Inf.
    collapsed = np.zeros_like(rest_flex)
    assert np.isfinite(deform_flex_vertices(binding, collapsed)).all()


def test_flex_skinning_2d_rigid_rotation_covariant() -> None:
    nx, ny = 4, 3
    xs = np.linspace(-0.15, 0.15, nx)
    ys = np.linspace(-0.10, 0.10, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    grid = np.stack((gx, gy, np.full_like(gx, 0.25)), axis=-1)[:, :, None, :]
    rest_flex = grid.reshape(-1, 3)

    rng = np.random.default_rng(7)
    v_world = rng.uniform([-0.24, -0.18, 0.18], [0.24, 0.18, 0.34], size=(48, 3))
    indices, weights, residual_local, tx, ty, rest_frame = _bind_flex_2d(grid, v_world, rest_flex)
    assert float(np.max(np.linalg.norm(residual_local, axis=1))) > 0.05

    dummy_v, dummy_n = _dummy_mesh_arrays(len(v_world))
    binding = FlexVisualBinding(
        flex_id=0,
        mesh_id=0,
        geom_id=0,
        dim=2,
        indices=indices,
        weights=weights,
        rest_residual=residual_local,
        rest_mesh_vert=dummy_v,
        rest_mesh_normal=dummy_n,
        tx=tx,
        ty=ty,
        rest_frame=rest_frame,
    )

    np.testing.assert_allclose(deform_flex_vertices(binding, rest_flex), v_world, atol=1e-12)

    rot = (
        Rotation.from_euler("z", 60.0, degrees=True)
        * Rotation.from_euler("x", 90.0, degrees=True)
        * Rotation.from_euler("y", -35.0, degrees=True)
    ).as_matrix()
    trans = np.array([-0.5, 0.9, 0.4], dtype=np.float64)
    curr_flex = rest_flex @ rot.T + trans
    expected = v_world @ rot.T + trans
    deformed = deform_flex_vertices(binding, curr_flex)
    assert float(np.max(np.abs(deformed - expected))) < 1e-5

    # Degenerate collapsed sheet falls back gracefully to rest_frame.
    collapsed = np.zeros_like(rest_flex)
    assert np.isfinite(deform_flex_vertices(binding, collapsed)).all()


def test_flex_skinning_1d_rigid_rotation_covariant() -> None:
    nx = 5
    xs = np.linspace(0.0, 0.4, nx)
    grid = np.stack((xs, np.zeros_like(xs), np.full_like(xs, 0.2)), axis=-1)[:, None, None, :]
    rest_flex = grid.reshape(-1, 3)

    rng = np.random.default_rng(13)
    v_world = rng.uniform([-0.08, -0.06, 0.14], [0.48, 0.06, 0.26], size=(36, 3))
    indices, weights, residual_local, rest_frame = _bind_flex_1d(grid, v_world, rest_flex)
    assert float(np.max(np.linalg.norm(residual_local, axis=1))) > 0.04

    dummy_v, dummy_n = _dummy_mesh_arrays(len(v_world))
    binding = FlexVisualBinding(
        flex_id=0,
        mesh_id=0,
        geom_id=0,
        dim=1,
        indices=indices,
        weights=weights,
        rest_residual=residual_local,
        rest_mesh_vert=dummy_v,
        rest_mesh_normal=dummy_n,
        rest_frame=rest_frame,
    )

    np.testing.assert_allclose(deform_flex_vertices(binding, rest_flex), v_world, atol=1e-12)

    # Arbitrary oblique 3D swing rotation perpendicular to rod tangent (1, 0, 0).
    swing_axis = np.array([0.0, 0.6, 0.8], dtype=np.float64)
    rot_swing = Rotation.from_rotvec(swing_axis * np.deg2rad(110.0)).as_matrix()
    trans = np.array([0.3, -0.6, 0.8], dtype=np.float64)
    curr_flex = rest_flex @ rot_swing.T + trans
    expected = v_world @ rot_swing.T + trans
    deformed = deform_flex_vertices(binding, curr_flex)
    assert float(np.max(np.abs(deformed - expected))) < 1e-5

    # Antiparallel 180-degree flip: exact rigid offset norm & axial projection, zero NaN.
    rot_180 = Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
    curr_180 = rest_flex @ rot_180.T + trans
    deformed_180 = deform_flex_vertices(binding, curr_180)
    assert np.isfinite(deformed_180).all()
    base_rest = np.einsum("ij,ijk->ik", weights, rest_flex[indices])
    base_180 = np.einsum("ij,ijk->ik", weights, curr_180[indices])
    np.testing.assert_allclose(
        np.linalg.norm(deformed_180 - base_180, axis=1),
        np.linalg.norm(v_world - base_rest, axis=1),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.einsum(
            "ij,ij->i", deformed_180 - base_180, np.full_like(deformed_180, [-1.0, 0.0, 0.0])
        ),
        residual_local[:, 0],
        atol=1e-12,
    )

    # Combined rotation including axial twist: exact radial norm & axial projection preservation.
    rot_general = (
        Rotation.from_euler("z", 60.0, degrees=True) * Rotation.from_euler("x", 90.0, degrees=True)
    ).as_matrix()
    curr_gen = rest_flex @ rot_general.T + trans
    deformed_gen = deform_flex_vertices(binding, curr_gen)
    base_gen = np.einsum("ij,ijk->ik", weights, curr_gen[indices])
    new_tangent = rot_general @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    np.testing.assert_allclose(
        np.linalg.norm(deformed_gen - base_gen, axis=1),
        np.linalg.norm(v_world - base_rest, axis=1),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        (deformed_gen - base_gen) @ new_tangent,
        residual_local[:, 0],
        atol=1e-12,
    )


def test_render_views_with_passes_shadows_reuse_and_state_preservation() -> None:
    program = """
import mujoco
import numpy as np
from real2sim_layered.schemas.ir import EntitySpec, FactorizedSceneIR, PartSpec
from real2sim_layered.schemas.models import CameraSpec, KeyframePose
from real2sim_layered.schemas.pipeline import RenderPassBundle
from real2sim_layered.sim.backends import MuJoCoBackend
from real2sim_layered.sim.backends import _mujoco_render as render_mod

ir = FactorizedSceneIR(
    case_token="shadow_probe",
    num_frames=12,
    entities=[
        EntitySpec(
            entity_id="box",
            label="box",
            parts=[PartSpec(part_id="box", label="box", size_m=(0.2, 0.2, 0.1))],
            keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.05))],
        )
    ],
)
session = MuJoCoBackend().compile(ir)
checkpoint = session.snapshot()
orig_qpos = session.data.qpos.copy()
orig_qvel = session.data.qvel.copy()
orig_time = float(session.data.time)
orig_rgba = session.model.geom_rgba.copy()
orig_matid = session.model.geom_matid.copy()
orig_clip = float(session.model.vis.map.shadowclip)
orig_offw = int(session.model.vis.global_.offwidth)
orig_offh = int(session.model.vis.global_.offheight)
orig_ntex = int(session.model.ntex)

# Track Renderer instantiations across 3 cameras (2 distinct resolutions) x 3 frames.
created = []
orig_renderer_cls = mujoco.Renderer

def counting_renderer(model, height, width):
    created.append((width, height))
    return orig_renderer_cls(model, height=height, width=width)

cameras = [
    CameraSpec(name="front", position=(0.8, -0.8, 0.6), target=(0.0, 0.0, 0.05), width=128, height=96),
    CameraSpec(name="side", position=(-0.8, -0.8, 0.6), target=(0.0, 0.0, 0.05), width=128, height=96),
    CameraSpec(name="wide", position=(0.9, -0.9, 0.7), target=(0.0, 0.0, 0.05), width=96, height=64),
]

orig_mj = render_mod._mj
class _CountingProxy:
    def __getattr__(self, name):
        if name == "Renderer":
            return counting_renderer
        return getattr(orig_mj, name)

render_mod._mj = _CountingProxy()
try:
    bundle = render_mod.render_views_with_passes(session, cameras, [0, 2, 0], include_shadows=True)
finally:
    render_mod._mj = orig_mj

assert isinstance(bundle, RenderPassBundle)
# Must create only 2 renderers (one per distinct (W, H)), NOT 3 cameras * 2 unique frames = 6.
assert len(created) == 2
assert set(created) == {(128, 96), (96, 64)}

for cam in cameras:
    rgba_list = bundle.foreground_rgba[cam.name]
    sh_list = bundle.shadow_transmittance[cam.name]
    assert len(rgba_list) == 3
    assert len(sh_list) == 3
    rgba0 = rgba_list[0]
    sh0 = sh_list[0]
    assert rgba0.shape == (cam.height, cam.width, 4)
    assert rgba0.dtype == np.float32
    alpha = rgba0[..., 3]
    assert set(np.unique(alpha).tolist()).issubset({0.0, 1.0})
    assert 0.01 < float(alpha.mean()) < 0.6
    assert float(rgba0[..., :3][alpha == 1.0].std()) > 0.01

    assert sh0.shape == (cam.height, cam.width)
    assert sh0.dtype == np.float32
    assert np.isfinite(sh0).all()
    assert float(sh0.min()) >= 0.35 - 1e-6
    assert float(sh0.max()) <= 1.0 + 1e-6
    # Foreground pixels must be unshadowed (1.0).
    np.testing.assert_allclose(sh0[alpha == 1.0], 1.0, atol=1e-6)
    # Genuine cast/contact shadow on floor near box, bright distant floor.
    assert float(sh0.min()) < 0.90, f"{cam.name} min shadow too bright: {sh0.min()}"
    assert float(np.percentile(sh0[alpha == 0.0], 90)) > 0.97
    # Duplicate frame index [0, 2, 0] matches identically.
    np.testing.assert_array_equal(rgba_list[0], rgba_list[2])
    np.testing.assert_array_equal(sh_list[0], sh_list[2])

# Verify include_shadows=False skips shadow pass cleanly.
no_sh = render_mod.render_views_with_passes(session, [cameras[0]], [0], include_shadows=False)
assert no_sh.shadow_transmittance == {}
np.testing.assert_array_equal(no_sh.foreground_rgba["front"][0], bundle.foreground_rgba["front"][0])

# Verify reusable segmentation-only frame-0 silhouette renderer matches foreground alpha identically.
with session.open_frame0_renderer(cameras[0].width, cameras[0].height) as render_f0:
    sil0 = render_f0(cameras[0])
    sil1 = render_f0(cameras[1])
np.testing.assert_array_equal(sil0[..., 3], bundle.foreground_rgba["front"][0][..., 3])
np.testing.assert_array_equal(sil1[..., 3], bundle.foreground_rgba["side"][0][..., 3])

# Bit-identical physics & model visual state after rendering.
np.testing.assert_array_equal(session.data.qpos, orig_qpos)
np.testing.assert_array_equal(session.data.qvel, orig_qvel)
assert float(session.data.time) == orig_time
np.testing.assert_array_equal(session.data.qpos, checkpoint.state["qpos"])
np.testing.assert_array_equal(session.model.geom_rgba, orig_rgba)
np.testing.assert_array_equal(session.model.geom_matid, orig_matid)
assert float(session.model.vis.map.shadowclip) == orig_clip
assert int(session.model.vis.global_.offwidth) == orig_offw
assert int(session.model.vis.global_.offheight) == orig_offh
assert int(session.model.ntex) == orig_ntex
print("PASS shadow_min=", float(bundle.shadow_transmittance["front"][0].min()), "renderers=", len(created))
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "MUJOCO_GL": "egl"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_flex_skinning_1d_antiparallel_is_globally_rotation_covariant() -> None:
    """Rotating both rest and antiparallel-flipped 1D rod by Q must rotate output by Q."""
    grid0 = np.array([[[[0.0, 0.0, 0.0]]], [[[1.0, 0.0, 0.0]]]], dtype=np.float64)
    rest0 = grid0.reshape(-1, 3)
    v0 = np.array([[0.5, 0.2, 0.0], [0.25, 0.0, 0.15]], dtype=np.float64)
    flipped0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)

    idx0, w0, res0, frame0 = _bind_flex_1d(grid0, v0, rest0)
    mv, mn = _dummy_mesh_arrays(len(v0))
    b0 = FlexVisualBinding(0, 0, 0, 1, idx0, w0, res0, mv, mn, rest_frame=frame0)
    out0 = deform_flex_vertices(b0, flipped0)

    q_mat = Rotation.from_euler("xyz", [45.0, -30.0, 60.0], degrees=True).as_matrix()
    grid1 = (grid0.reshape(-1, 3) @ q_mat.T).reshape(grid0.shape)
    rest1 = grid1.reshape(-1, 3)
    v1 = v0 @ q_mat.T
    flipped1 = flipped0 @ q_mat.T
    idx1, w1, res1, frame1 = _bind_flex_1d(grid1, v1, rest1)
    b1 = FlexVisualBinding(0, 0, 0, 1, idx1, w1, res1, mv, mn, rest_frame=frame1)
    out1 = deform_flex_vertices(b1, flipped1)

    assert float(np.max(np.abs(out1 - out0 @ q_mat.T))) < 1e-6
