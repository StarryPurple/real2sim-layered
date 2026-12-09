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
    z_offset: np.ndarray | None = None
    rest_normal: np.ndarray | None = None


def _bind_flex_3d(
    grid: np.ndarray, v_world: np.ndarray, rest_flex: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    interp = np.einsum("ij,ijk->ik", weights, rest_flex[indices])
    return indices, weights, v_world - interp


def _bind_flex_2d(
    grid: np.ndarray, v_world: np.ndarray, rest_flex: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    z_off = u[:, 2]
    indices = np.column_stack(
        (ix * ny + iy, (ix + 1) * ny + iy, ix * ny + (iy + 1), (ix + 1) * ny + (iy + 1))
    )
    weights = np.column_stack(((1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty))
    interp = np.einsum("ij,ijk->ik", weights, rest_flex[indices]) + z_off[:, None] * en[None, :]
    return indices, weights, v_world - interp, tx, ty, z_off, en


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
        indices, weights, residual = _bind_flex_3d(grid, v_world, rest_flex)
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
        )
    if dim == 2:
        indices, weights, residual, tx, ty, z_off, en = _bind_flex_2d(grid, v_world, rest_flex)
        return FlexVisualBinding(
            flex_id,
            mesh_id,
            geom_id,
            2,
            indices,
            weights,
            residual,
            rest_mesh_vert,
            rest_mesh_normal,
            tx=tx,
            ty=ty,
            z_offset=z_off,
            rest_normal=en,
        )
    origin = grid[0, 0, 0]
    ex = (grid[-1, 0, 0] - origin) / (nx - 1)
    ux = ((v_world - origin) @ ex) / max(float(np.dot(ex, ex)), 1e-12)
    ix = np.clip(np.floor(ux).astype(int), 0, nx - 2)
    tx = np.clip(ux - ix, -0.5, 1.5)
    indices = np.column_stack((ix, ix + 1))
    weights = np.column_stack((1.0 - tx, tx))
    residual = v_world - np.einsum("ij,ijk->ik", weights, rest_flex[indices])
    return FlexVisualBinding(
        flex_id, mesh_id, geom_id, 1, indices, weights, residual, rest_mesh_vert, rest_mesh_normal
    )


def deform_flex_vertices(binding: FlexVisualBinding, curr_flex: np.ndarray) -> np.ndarray:
    """Map current flexcomp world vertex coordinates onto bound visual mesh world vertices."""
    if (
        binding.dim == 2
        and binding.tx is not None
        and binding.ty is not None
        and binding.z_offset is not None
        and binding.rest_normal is not None
    ):
        corners = curr_flex[binding.indices]
        base = np.einsum("ij,ijk->ik", binding.weights, corners)
        du = (1.0 - binding.ty)[:, None] * (corners[:, 1] - corners[:, 0]) + binding.ty[:, None] * (
            corners[:, 3] - corners[:, 2]
        )
        dv = (1.0 - binding.tx)[:, None] * (corners[:, 2] - corners[:, 0]) + binding.tx[:, None] * (
            corners[:, 3] - corners[:, 1]
        )
        normals = np.cross(du, dv)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        unit_n = np.where(norms > 1e-12, normals / np.maximum(norms, 1e-12), binding.rest_normal)
        return base + binding.z_offset[:, None] * unit_n + binding.rest_residual
    return (
        np.einsum("ij,ijk->ik", binding.weights, curr_flex[binding.indices]) + binding.rest_residual
    )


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
