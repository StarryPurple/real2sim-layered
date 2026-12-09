"""MuJoCo flexcomp-to-visual-mesh cage skinning and normal synchronization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import mujoco
import numpy as np

from real2sim_layered.schemas.ir import ConstitutiveKind, FactorizedSceneIR, PartSpec
from real2sim_layered.sim._mujoco import flex_name_id, geom_name_id

_mj = cast(Any, mujoco)


@dataclass(frozen=True)
class FlexVisualBinding:
    """Cage binding mapping a MuJoCo flexcomp grid onto a textured visual mesh."""

    flex_id: int
    mesh_id: int
    geom_id: int
    dim: int
    indices: np.ndarray
    weights: np.ndarray
    rest_residual: np.ndarray
    rest_mesh_vert: np.ndarray
    rest_mesh_normal: np.ndarray
    tx: np.ndarray | None = None
    ty: np.ndarray | None = None
    rest_basis_inv: np.ndarray | None = None
    rest_frame: np.ndarray | None = None


def _cell_edges_3d(corners: np.ndarray) -> np.ndarray:
    """Compute cell-averaged edge vectors [ex, ey, ez] as columns of shape (N, 3, 3)."""
    ex = 0.25 * (
        (corners[:, 4] - corners[:, 0])
        + (corners[:, 5] - corners[:, 1])
        + (corners[:, 6] - corners[:, 2])
        + (corners[:, 7] - corners[:, 3])
    )
    ey = 0.25 * (
        (corners[:, 2] - corners[:, 0])
        + (corners[:, 3] - corners[:, 1])
        + (corners[:, 6] - corners[:, 4])
        + (corners[:, 7] - corners[:, 5])
    )
    ez = 0.25 * (
        (corners[:, 1] - corners[:, 0])
        + (corners[:, 3] - corners[:, 2])
        + (corners[:, 5] - corners[:, 4])
        + (corners[:, 7] - corners[:, 6])
    )
    return np.stack((ex, ey, ez), axis=2)


def _polar_rotation_so3(deform_grad: np.ndarray) -> np.ndarray:
    """Extract proper SO(3) polar rotations from batched 3x3 deformation gradients."""
    u, singular, vt = np.linalg.svd(deform_grad)
    rot = u @ vt
    det_neg = np.linalg.det(rot) < 0.0
    if np.any(det_neg):
        u_fixed = u.copy()
        u_fixed[det_neg, :, 2] *= -1.0
        rot = u_fixed @ vt
    collapsed = singular[:, 0] < 1e-10
    if np.any(collapsed):
        rot[collapsed] = np.eye(3, dtype=np.float64)
    return rot


def _quad_tangent_frames(
    corners: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Build right-handed orthonormal [t1, t2, n] frames on bilinear quad cells."""
    tx_c = np.clip(tx, 0.0, 1.0)[:, None]
    ty_c = np.clip(ty, 0.0, 1.0)[:, None]
    du = (1.0 - ty_c) * (corners[:, 1] - corners[:, 0]) + ty_c * (corners[:, 3] - corners[:, 2])
    dv = (1.0 - tx_c) * (corners[:, 2] - corners[:, 0]) + tx_c * (corners[:, 3] - corners[:, 1])
    normals = np.cross(du, dv)
    n_norm = np.linalg.norm(normals, axis=1, keepdims=True)
    u_norm = np.linalg.norm(du, axis=1, keepdims=True)
    valid = (n_norm[:, 0] > 1e-12) & (u_norm[:, 0] > 1e-12)
    unit_n = normals / np.maximum(n_norm, 1e-12)
    t1 = du / np.maximum(u_norm, 1e-12)
    t2 = np.cross(unit_n, t1)
    frames = np.stack((t1, t2, unit_n), axis=2)
    if not np.all(valid):
        if fallback is not None:
            frames[~valid] = fallback[~valid]
        else:
            frames[~valid] = np.eye(3, dtype=np.float64)
    return frames


def _orthonormal_frame_from_tangent(
    tangents: np.ndarray,
    transverse_hints: np.ndarray | None = None,
) -> np.ndarray:
    """Build right-handed orthonormal [e_x, e_y, e_z] frames covariantly aligned with tangents."""
    fallback_ref = np.where(
        np.abs(tangents[:, 0:1]) < 0.9,
        np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
        np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
    )
    e_y_fallback = np.cross(tangents, fallback_ref)
    e_y_fallback = e_y_fallback / np.maximum(
        np.linalg.norm(e_y_fallback, axis=1, keepdims=True), 1e-12
    )
    if transverse_hints is not None:
        proj = np.einsum("ij,ij->i", transverse_hints, tangents)[:, None] * tangents
        perp = transverse_hints - proj
        perp_norm = np.linalg.norm(perp, axis=1, keepdims=True)
        has_perp = perp_norm[:, 0] > 1e-9
        e_y = np.where(
            has_perp[:, None],
            perp / np.maximum(perp_norm, 1e-12),
            e_y_fallback,
        )
    else:
        e_y = e_y_fallback
    e_z = np.cross(tangents, e_y)
    return np.stack((tangents, e_y, e_z), axis=2)


def _minimal_rotation_between(
    src: np.ndarray, dst: np.ndarray, perp_axis: np.ndarray
) -> np.ndarray:
    """Compute minimal-angle SO(3) rotations mapping unit vectors `src` onto `dst`."""
    n = src.shape[0]
    v = np.cross(src, dst)
    c = np.einsum("ij,ij->i", src, dst)
    skew = np.zeros((n, 3, 3), dtype=np.float64)
    skew[:, 0, 1] = -v[:, 2]
    skew[:, 0, 2] = v[:, 1]
    skew[:, 1, 0] = v[:, 2]
    skew[:, 1, 2] = -v[:, 0]
    skew[:, 2, 0] = -v[:, 1]
    skew[:, 2, 1] = v[:, 0]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3))
    denom = np.maximum(1.0 + c, 1e-12)[:, None, None]
    rot = eye + skew + (skew @ skew) / denom
    anti = c <= -1.0 + 1e-8
    if np.any(anti):
        axis = perp_axis[anti]
        rot[anti] = 2.0 * np.einsum("ni,nj->nij", axis, axis) - np.eye(3, dtype=np.float64)
    return rot


def _bind_flex_3d(
    grid: np.ndarray, v_world: np.ndarray, rest_flex: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nx, ny, nz, _ = grid.shape
    origin = grid[0, 0, 0]
    basis = np.column_stack(
        (
            (grid[-1, 0, 0] - origin) / (nx - 1),
            (grid[0, -1, 0] - origin) / (ny - 1),
            (grid[0, 0, -1] - origin) / (nz - 1),
        )
    )
    u = (v_world - origin) @ np.linalg.inv(basis).T
    ix = np.clip(np.floor(u[:, 0]).astype(int), 0, nx - 2)
    iy = np.clip(np.floor(u[:, 1]).astype(int), 0, ny - 2)
    iz = np.clip(np.floor(u[:, 2]).astype(int), 0, nz - 2)
    tx = np.clip(u[:, 0] - ix, -0.5, 1.5)
    ty = np.clip(u[:, 1] - iy, -0.5, 1.5)
    tz = np.clip(u[:, 2] - iz, -0.5, 1.5)
    idx_cols: list[np.ndarray] = []
    w_cols: list[np.ndarray] = []
    for dx in (0, 1):
        wx = tx if dx else 1.0 - tx
        for dy in (0, 1):
            wy = ty if dy else 1.0 - ty
            for dz in (0, 1):
                wz = tz if dz else 1.0 - tz
                idx_cols.append(((ix + dx) * ny + (iy + dy)) * nz + (iz + dz))
                w_cols.append(wx * wy * wz)
    indices = np.column_stack(idx_cols)
    weights = np.column_stack(w_cols)
    corners = rest_flex[indices]
    interp = np.einsum("ij,ijk->ik", weights, corners)
    rest_edges = _cell_edges_3d(corners)
    valid = np.abs(np.linalg.det(rest_edges)) > 1e-15
    rest_basis_inv = np.broadcast_to(np.eye(3, dtype=np.float64), rest_edges.shape).copy()
    if np.any(valid):
        rest_basis_inv[valid] = np.linalg.inv(rest_edges[valid])
    return indices, weights, v_world - interp, rest_basis_inv


def _bind_flex_2d(
    grid: np.ndarray, v_world: np.ndarray, rest_flex: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nx, ny, _, _ = grid.shape
    origin = grid[0, 0, 0]
    ex = (grid[-1, 0, 0] - origin) / (nx - 1)
    ey = (grid[0, -1, 0] - origin) / (ny - 1)
    en = np.cross(ex, ey)
    en = en / max(float(np.linalg.norm(en)), 1e-12)
    basis = np.column_stack((ex, ey, en))
    u = (v_world - origin) @ np.linalg.inv(basis).T
    ix = np.clip(np.floor(u[:, 0]).astype(int), 0, nx - 2)
    iy = np.clip(np.floor(u[:, 1]).astype(int), 0, ny - 2)
    tx = np.clip(u[:, 0] - ix, -0.5, 1.5)
    ty = np.clip(u[:, 1] - iy, -0.5, 1.5)
    indices = np.column_stack(
        (ix * ny + iy, (ix + 1) * ny + iy, ix * ny + (iy + 1), (ix + 1) * ny + (iy + 1))
    )
    weights = np.column_stack(((1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty))
    corners = rest_flex[indices]
    base_rest = np.einsum("ij,ijk->ik", weights, corners)
    rest_frame = _quad_tangent_frames(corners, tx, ty)
    rest_residual_local = np.einsum("nji,nj->ni", rest_frame, v_world - base_rest)
    return indices, weights, rest_residual_local, tx, ty, rest_frame


def _bind_flex_1d(
    grid: np.ndarray, v_world: np.ndarray, rest_flex: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nx = grid.shape[0]
    origin = grid[0, 0, 0]
    ex = (grid[-1, 0, 0] - origin) / (nx - 1)
    ux = ((v_world - origin) @ ex) / max(float(np.dot(ex, ex)), 1e-12)
    ix = np.clip(np.floor(ux).astype(int), 0, nx - 2)
    tx = np.clip(ux - ix, -0.5, 1.5)
    indices = np.column_stack((ix, ix + 1))
    weights = np.column_stack((1.0 - tx, tx))
    corners = rest_flex[indices]
    base_rest = np.einsum("ij,ijk->ik", weights, corners)
    seg_rest = corners[:, 1] - corners[:, 0]
    seg_norm = np.linalg.norm(seg_rest, axis=1, keepdims=True)
    fallback_x = np.broadcast_to(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), seg_rest.shape)
    e_x_0 = np.where(seg_norm > 1e-12, seg_rest / np.maximum(seg_norm, 1e-12), fallback_x)
    residual_world = v_world - base_rest
    rest_frame = _orthonormal_frame_from_tangent(e_x_0, transverse_hints=residual_world)
    rest_residual_local = np.einsum("nji,nj->ni", rest_frame, residual_world)
    return indices, weights, rest_residual_local, rest_frame


def build_flex_visual_binding(
    model: Any,
    data: Any,
    part: PartSpec,
    *,
    dim: int,
    counts: tuple[int, int, int],
) -> FlexVisualBinding | None:
    """Bind a deformable part's visual mesh vertices to its compiled MuJoCo flexcomp cage."""
    if part.mesh_path is None:
        return None
    flex_id = flex_name_id(model, part.part_id)
    vis_name = f"{part.part_id}_vis"
    geom_id = geom_name_id(model, vis_name)
    mesh_id = int(_mj.mj_name2id(model, _mj.mjtObj.mjOBJ_MESH, vis_name))
    if flex_id is None or geom_id is None or mesh_id < 0:
        return None
    nx, ny, nz = int(counts[0]), int(counts[1]), int(counts[2])
    f_adr, f_num = int(model.flex_vertadr[flex_id]), int(model.flex_vertnum[flex_id])
    if f_num != nx * ny * nz:
        return None
    m_adr, m_num = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    n_adr, n_num = int(model.mesh_normaladr[mesh_id]), int(model.mesh_normalnum[mesh_id])
    rest_mesh_vert = np.asarray(model.mesh_vert[m_adr : m_adr + m_num], dtype=np.float32).copy()
    rest_mesh_normal = np.asarray(model.mesh_normal[n_adr : n_adr + n_num], dtype=np.float32).copy()
    rest_flex = np.asarray(data.flexvert_xpos[f_adr : f_adr + f_num], dtype=np.float64).copy()
    geom_xpos = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    geom_xmat = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    v_world = geom_xpos + rest_mesh_vert.astype(np.float64) @ geom_xmat.T
    grid = rest_flex.reshape(nx, ny, nz, 3)
    if dim == 3:
        indices, weights, residual, rest_basis_inv = _bind_flex_3d(grid, v_world, rest_flex)
        return FlexVisualBinding(
            flex_id,
            mesh_id,
            geom_id,
            3,
            indices,
            weights,
            residual,
            rest_mesh_vert,
            rest_mesh_normal,
            rest_basis_inv=rest_basis_inv,
        )
    if dim == 2:
        indices, weights, residual_local, tx, ty, rest_frame = _bind_flex_2d(
            grid, v_world, rest_flex
        )
        return FlexVisualBinding(
            flex_id,
            mesh_id,
            geom_id,
            2,
            indices,
            weights,
            residual_local,
            rest_mesh_vert,
            rest_mesh_normal,
            tx=tx,
            ty=ty,
            rest_frame=rest_frame,
        )
    indices, weights, residual_local, rest_frame = _bind_flex_1d(grid, v_world, rest_flex)
    return FlexVisualBinding(
        flex_id,
        mesh_id,
        geom_id,
        1,
        indices,
        weights,
        residual_local,
        rest_mesh_vert,
        rest_mesh_normal,
        rest_frame=rest_frame,
    )


def deform_flex_vertices(binding: FlexVisualBinding, curr_flex: np.ndarray) -> np.ndarray:
    """Map current flexcomp world vertex coordinates onto bound visual mesh world vertices."""
    corners = curr_flex[binding.indices]
    base = np.einsum("ij,ijk->ik", binding.weights, corners)
    if binding.dim == 3 and binding.rest_basis_inv is not None:
        curr_edges = _cell_edges_3d(corners)
        rot = _polar_rotation_so3(curr_edges @ binding.rest_basis_inv)
        return base + np.einsum("nij,nj->ni", rot, binding.rest_residual)
    if (
        binding.dim == 2
        and binding.tx is not None
        and binding.ty is not None
        and binding.rest_frame is not None
    ):
        curr_frame = _quad_tangent_frames(
            corners, binding.tx, binding.ty, fallback=binding.rest_frame
        )
        return base + np.einsum("nij,nj->ni", curr_frame, binding.rest_residual)
    if binding.dim == 1 and binding.rest_frame is not None:
        seg = corners[:, 1] - corners[:, 0]
        seg_norm = np.linalg.norm(seg, axis=1, keepdims=True)
        e_x_0 = binding.rest_frame[:, :, 0]
        e_y_0 = binding.rest_frame[:, :, 1]
        e_x_curr = np.where(seg_norm > 1e-12, seg / np.maximum(seg_norm, 1e-12), e_x_0)
        rot = _minimal_rotation_between(e_x_0, e_x_curr, e_y_0)
        curr_frame = rot @ binding.rest_frame
        return base + np.einsum("nij,nj->ni", curr_frame, binding.rest_residual)
    return base + binding.rest_residual


def recompute_mesh_normals(model: Any, mesh_id: int) -> None:
    """Recompute smooth vertex normals in `model.mesh_normal` after mesh vertex deformation."""
    f_adr, f_num = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
    n_adr, n_num = int(model.mesh_normaladr[mesh_id]), int(model.mesh_normalnum[mesh_id])
    if f_num <= 0 or n_num <= 0:
        return
    v_adr, v_num = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    verts = np.asarray(model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float64)
    faces = np.asarray(model.mesh_face[f_adr : f_adr + f_num], dtype=int)
    fn_idx = np.asarray(model.mesh_facenormal[f_adr : f_adr + f_num], dtype=int)
    face_normals = np.cross(
        verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]
    )
    acc = np.zeros((n_num, 3), dtype=np.float64)
    for col in range(3):
        np.add.at(acc, fn_idx[:, col], face_normals)
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    unit = np.where(norms > 1e-12, acc / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))
    model.mesh_normal[n_adr : n_adr + n_num] = unit.astype(np.float32)


class FlexVisualSyncer:
    """Manages flex-to-visual-mesh deformation updates and rest-state restoration."""

    def __init__(
        self,
        model: Any,
        data: Any,
        ir: FactorizedSceneIR,
        continuum_grid: Callable[[PartSpec], tuple[int, tuple[int, int, int]]],
    ) -> None:
        self._model = model
        self._data = data
        self._bindings: list[FlexVisualBinding] = []
        for entity in ir.entities:
            if entity.is_kinematic_carrier:
                continue
            for part in entity.parts:
                if part.constitutive == ConstitutiveKind.RIGID or part.mesh_path is None:
                    continue
                dim, counts = continuum_grid(part)
                binding = build_flex_visual_binding(model, data, part, dim=dim, counts=counts)
                if binding is not None:
                    self._bindings.append(binding)

    @property
    def bindings(self) -> tuple[FlexVisualBinding, ...]:
        return tuple(self._bindings)

    def sync(self, renderer: Any | None = None) -> None:
        if not self._bindings:
            return
        _mj.mj_kinematics(self._model, self._data)
        for binding in self._bindings:
            f_adr = int(self._model.flex_vertadr[binding.flex_id])
            f_num = int(self._model.flex_vertnum[binding.flex_id])
            curr_flex = np.asarray(
                self._data.flexvert_xpos[f_adr : f_adr + f_num], dtype=np.float64
            )
            v_world = deform_flex_vertices(binding, curr_flex)
            geom_xpos = np.asarray(self._data.geom_xpos[binding.geom_id], dtype=np.float64)
            geom_xmat = np.asarray(self._data.geom_xmat[binding.geom_id], dtype=np.float64).reshape(
                3, 3
            )
            v_local = ((v_world - geom_xpos) @ geom_xmat).astype(np.float32)
            m_adr = int(self._model.mesh_vertadr[binding.mesh_id])
            m_num = int(self._model.mesh_vertnum[binding.mesh_id])
            self._model.mesh_vert[m_adr : m_adr + m_num] = v_local
            recompute_mesh_normals(self._model, binding.mesh_id)
            if renderer is not None and hasattr(renderer, "_mjr_context"):
                _mj.mjr_uploadMesh(self._model, renderer._mjr_context, binding.mesh_id)

    def restore(self) -> None:
        for binding in self._bindings:
            m_adr = int(self._model.mesh_vertadr[binding.mesh_id])
            m_num = int(self._model.mesh_vertnum[binding.mesh_id])
            n_adr = int(self._model.mesh_normaladr[binding.mesh_id])
            n_num = int(self._model.mesh_normalnum[binding.mesh_id])
            self._model.mesh_vert[m_adr : m_adr + m_num] = binding.rest_mesh_vert
            self._model.mesh_normal[n_adr : n_adr + n_num] = binding.rest_mesh_normal
