"""Budget, cache, opening-preservation, and mass-weighting tests for bounded cavity carving."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
import pytest
import trimesh

from real2sim_layered.schemas import CavityApproxPolicy, HollowShellSpec
from real2sim_layered.sim.cavity import (
    carve_container_mesh_walls,
    carve_container_mesh_walls_bounded,
    cavity_cache_size,
    clear_cavity_cache,
)


def _make_high_poly_hollow_tapered_cup(
    open_face: Literal["-z", "+z"],
    *,
    sections: int = 115,
    wall_steps: int = 40,
    radial_steps: int = 4,
    r_base_out: float = 0.045,
    r_open_out: float = 0.070,
    height: float = 0.12,
    thickness: float = 0.008,
) -> trimesh.Trimesh:
    """Build a watertight ~20k-face tapered hollow cup with an explicit open face."""
    z_bot = -0.5 * height
    z_top = 0.5 * height
    z_inner_bot = z_bot + thickness
    r_base_in = r_base_out - thickness
    r_open_in = r_open_out - thickness

    def _lerp(p0: tuple[float, float], p1: tuple[float, float], n: int) -> np.ndarray:
        t = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)[1:]
        return np.column_stack((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))

    profile = np.vstack(
        (
            np.array([[0.0, z_bot]], dtype=np.float64),
            _lerp((0.0, z_bot), (r_base_out, z_bot), radial_steps),
            _lerp((r_base_out, z_bot), (r_open_out, z_top), wall_steps),
            _lerp((r_open_out, z_top), (r_open_in, z_top), 2),
            _lerp((r_open_in, z_top), (r_base_in, z_inner_bot), wall_steps),
            _lerp((r_base_in, z_inner_bot), (0.0, z_inner_bot), radial_steps),
        )
    )
    mesh = trimesh.creation.revolve(profile, sections=sections)
    if open_face == "-z":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1.0, 0.0, 0.0]))
    return mesh


def _point_inside_convex_hull(hull: trimesh.Trimesh, point: np.ndarray, tol: float = 1e-6) -> bool:
    normals = np.asarray(hull.face_normals, dtype=np.float64)
    origins = np.asarray(hull.triangles[:, 0, :], dtype=np.float64)
    interior = np.asarray(hull.vertices, dtype=np.float64).mean(axis=0)
    outward_dots = np.einsum("ij,ij->i", origins - interior[None, :], normals)
    normals = np.where(outward_dots[:, None] < 0.0, -normals, normals)
    offsets = np.einsum("ij,ij->i", origins, normals)
    signed = normals @ point - offsets
    return bool(np.max(signed) <= tol)


@pytest.fixture(autouse=True)
def _reset_cavity_cache() -> None:
    clear_cavity_cache()


@pytest.mark.parametrize("open_face", ["-z", "+z"])
def test_high_poly_tapered_cup_bounded_fast_open_cached_and_balanced(
    open_face: Literal["-z", "+z"],
) -> None:
    cup = _make_high_poly_hollow_tapered_cup(open_face)
    assert 18_000 <= len(cup.faces) <= 25_000
    assert cup.is_watertight

    spec = HollowShellSpec(
        container_part_id="cup",
        occupant_entity_id="ball",
        outer_half_extents_m=(0.075, 0.075, 0.065),
        wall_thickness_m=0.008,
        open_face=open_face,
    )
    policy = CavityApproxPolicy()

    t0 = time.perf_counter()
    first = carve_container_mesh_walls_bounded(cup, spec, policy=policy)
    first_s = time.perf_counter() - t0

    assert first_s < 1.0, f"First high-poly carve took {first_s:.3f}s (budget < 1.0s)"
    assert first.report.within_budget is True
    assert first.report.opening_preserved is True
    assert first.report.failure_reason == ""
    assert 4 <= first.report.primitive_count <= 48
    assert len(first.walls) == first.report.primitive_count
    assert all(w.is_convex and w.is_volume and w.volume > 1e-12 for w in first.walls)
    assert cavity_cache_size() == 1

    # Second call with identical mesh hits immutable LRU cache with zero extra entries.
    t1 = time.perf_counter()
    second = carve_container_mesh_walls_bounded(cup, spec, policy=policy)
    second_s = time.perf_counter() - t1

    assert second is first
    assert cavity_cache_size() == 1
    assert second_s < first_s

    # Cavity interior center and multiple points along the opening axis must remain strictly free.
    lower, upper = np.asarray(cup.bounds, dtype=np.float64)
    cx, cy, cz = 0.5 * (lower + upper)
    z_min, z_max = float(lower[2]), float(upper[2])
    height = z_max - z_min
    if open_face == "-z":
        axis_samples = [
            np.array([cx, cy, z_min - 0.01]),
            np.array([cx, cy, z_min + 0.05 * height]),
            np.array([cx, cy, z_min + 0.10 * height]),
            np.array([cx, cy, z_min + 0.25 * height]),
            np.array([cx, cy, cz]),
            np.array([cx + 0.015, cy, cz]),
            np.array([cx, cy - 0.015, z_min + 0.15 * height]),
        ]
        base_probe = np.array([cx, cy, z_max - 0.004])
    else:
        axis_samples = [
            np.array([cx, cy, z_max + 0.01]),
            np.array([cx, cy, z_max - 0.05 * height]),
            np.array([cx, cy, z_max - 0.10 * height]),
            np.array([cx, cy, z_max - 0.25 * height]),
            np.array([cx, cy, cz]),
            np.array([cx + 0.015, cy, cz]),
            np.array([cx, cy - 0.015, z_max - 0.15 * height]),
        ]
        base_probe = np.array([cx, cy, z_min + 0.004])

    for sample in axis_samples:
        assert all(not _point_inside_convex_hull(wall, sample) for wall in first.walls)
    # Closed base opposite open_face must be covered by a cap wall.
    assert any(_point_inside_convex_hull(wall, base_probe) for wall in first.walls)

    # Volume-weighted mass fractions must be non-negative, sum to 1.0, and preserve axis symmetry.
    assert len(first.mass_fractions) == len(first.walls)
    assert all(mf > 0.0 for mf in first.mass_fractions)
    assert sum(first.mass_fractions) == pytest.approx(1.0, abs=1e-9)
    weighted_com = sum(
        (
            mf * np.asarray(w.center_mass, dtype=np.float64)
            for mf, w in zip(first.mass_fractions, first.walls, strict=True)
        ),
        np.zeros(3, dtype=np.float64),
    )
    assert abs(float(weighted_com[0]) - float(cx)) < 2e-3
    assert abs(float(weighted_com[1]) - float(cy)) < 2e-3


def test_budget_auto_reduction_caps_primitives_strictly() -> None:
    cup = _make_high_poly_hollow_tapered_cup("-z", sections=64, wall_steps=16)
    spec = HollowShellSpec(
        container_part_id="cup_tight",
        outer_half_extents_m=(0.075, 0.075, 0.065),
        wall_thickness_m=0.008,
        open_face="-z",
    )
    tight_policy = CavityApproxPolicy(
        max_wall_primitives=12,
        radial_sectors=32,
        height_bands=4,
    )
    result = carve_container_mesh_walls_bounded(cup, spec, policy=tight_policy)
    assert result.report.within_budget is True
    assert result.report.opening_preserved is True
    assert 4 <= result.report.primitive_count <= 12
    assert len(result.walls) == result.report.primitive_count


@pytest.mark.parametrize("open_face", ["-z", "+z"])
def test_low_poly_box_and_four_sided_cylinder_stay_open_and_non_empty(
    open_face: Literal["-z", "+z"],
) -> None:
    box = trimesh.creation.box(extents=(0.10, 0.10, 0.12))
    cyl4 = trimesh.creation.cylinder(radius=0.05, height=0.12, sections=4)
    spec = HollowShellSpec(
        container_part_id="low_poly",
        outer_half_extents_m=(0.055, 0.055, 0.065),
        wall_thickness_m=0.008,
        open_face=open_face,
    )
    for mesh in (box, cyl4):
        result = carve_container_mesh_walls_bounded(mesh, spec)
        assert result.report.within_budget is True
        assert result.report.opening_preserved is True
        assert 4 <= result.report.primitive_count <= 48
        assert sum(result.mass_fractions) == pytest.approx(1.0, abs=1e-9)
        center = np.zeros(3, dtype=np.float64)
        assert all(not _point_inside_convex_hull(wall, center) for wall in result.walls)
        legacy = carve_container_mesh_walls(mesh, spec)
        assert len(legacy) == len(result.walls)


def test_lru_cache_eviction_at_max_cache_entries() -> None:
    policy = CavityApproxPolicy(max_cache_entries=2)
    spec = HollowShellSpec(
        container_part_id="lru_cup",
        outer_half_extents_m=(0.08, 0.08, 0.08),
        wall_thickness_m=0.008,
        open_face="-z",
    )
    mesh_a = trimesh.creation.box(extents=(0.08, 0.08, 0.10))
    mesh_b = trimesh.creation.box(extents=(0.09, 0.09, 0.10))
    mesh_c = trimesh.creation.box(extents=(0.10, 0.10, 0.10))

    res_a1 = carve_container_mesh_walls_bounded(mesh_a, spec, policy=policy)
    assert cavity_cache_size() == 1
    res_b1 = carve_container_mesh_walls_bounded(mesh_b, spec, policy=policy)
    assert cavity_cache_size() == 2

    # Touch A so B becomes the least-recently-used entry.
    res_a2 = carve_container_mesh_walls_bounded(mesh_a, spec, policy=policy)
    assert res_a2 is res_a1
    assert cavity_cache_size() == 2

    # Inserting C must evict B and keep size capped at 2.
    _ = carve_container_mesh_walls_bounded(mesh_c, spec, policy=policy)
    assert cavity_cache_size() == 2

    # A is still cached (identity hit), whereas B must be recomputed (new instance).
    res_a3 = carve_container_mesh_walls_bounded(mesh_a, spec, policy=policy)
    assert res_a3 is res_a1
    res_b2 = carve_container_mesh_walls_bounded(mesh_b, spec, policy=policy)
    assert res_b2 is not res_b1
    assert cavity_cache_size() == 2


def test_empty_and_nan_meshes_fail_closed_with_reason() -> None:
    spec = HollowShellSpec(
        container_part_id="bad_cup",
        outer_half_extents_m=(0.06, 0.06, 0.06),
        wall_thickness_m=0.008,
        open_face="-z",
    )
    empty_res = carve_container_mesh_walls_bounded(trimesh.Trimesh(), spec)
    assert empty_res.walls == ()
    assert empty_res.mass_fractions == ()
    assert empty_res.report.primitive_count == 0
    assert empty_res.report.within_budget is False
    assert empty_res.report.opening_preserved is False
    assert empty_res.report.failure_reason != ""
    assert carve_container_mesh_walls(trimesh.Trimesh(), spec) == []

    nan_mesh = trimesh.creation.box(extents=(0.08, 0.08, 0.08))
    nan_mesh.vertices[0, 0] = np.nan
    nan_res = carve_container_mesh_walls_bounded(nan_mesh, spec)
    assert nan_res.walls == ()
    assert nan_res.mass_fractions == ()
    assert nan_res.report.primitive_count == 0
    assert nan_res.report.within_budget is False
    assert nan_res.report.opening_preserved is False
    assert nan_res.report.failure_reason != ""
    assert carve_container_mesh_walls(nan_mesh, spec) == []
