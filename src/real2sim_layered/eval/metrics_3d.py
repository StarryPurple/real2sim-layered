"""Direct 3D geometry evaluation metrics against MVOIK-4D GT point clouds."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np
from scipy.spatial import KDTree

from real2sim_layered.schemas import Geometry3DMetrics

_PLY_SCALAR_DTYPE: dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def _clean_xyz(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) point cloud array, got {arr.shape}")
    mask = np.isfinite(arr).all(axis=1)
    return np.ascontiguousarray(arr[mask], dtype=np.float64)


def _deterministic_subsample(pts: np.ndarray, max_points: int) -> np.ndarray:
    if len(pts) <= max_points:
        return pts
    indices = np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
    return np.ascontiguousarray(pts[indices], dtype=np.float64)


def _parse_ply_vertex_property(tokens: list[str], raw_line: str) -> tuple[str, str]:
    if len(tokens) >= 3 and tokens[1] == "list":
        raise ValueError("List properties inside PLY vertex element are not supported")
    if len(tokens) < 3 or tokens[1] not in _PLY_SCALAR_DTYPE:
        raise ValueError(f"Unsupported PLY vertex property: {raw_line!r}")
    return tokens[1], tokens[2]


def _read_ply_header_lines(stream: BinaryIO) -> list[str]:
    first_line = stream.readline().decode("ascii", errors="strict").strip()
    if first_line != "ply":
        raise ValueError(f"Invalid PLY magic header: {first_line!r}")
    lines: list[str] = []
    while True:
        raw_line = stream.readline()
        if not raw_line:
            raise ValueError("Unexpected EOF while reading PLY header")
        line = raw_line.decode("ascii", errors="strict").strip()
        if line == "end_header":
            return lines
        if line and not line.startswith("comment"):
            lines.append(line)


def _parse_ply_header(stream: BinaryIO) -> tuple[str, int, list[tuple[str, str]]]:
    fmt = ""
    vertex_count = -1
    vertex_props: list[tuple[str, str]] = []
    current_element: str | None = None
    seen_elements: list[str] = []

    for line in _read_ply_header_lines(stream):
        tokens = line.split()
        keyword = tokens[0]
        if keyword == "format" and len(tokens) >= 2:
            fmt = tokens[1]
        elif keyword == "element" and len(tokens) >= 3:
            current_element = tokens[1]
            seen_elements.append(current_element)
            if current_element == "vertex":
                vertex_count = int(tokens[2])
        elif keyword == "property" and current_element == "vertex":
            vertex_props.append(_parse_ply_vertex_property(tokens, line))

    if fmt not in {"ascii", "binary_little_endian", "binary_big_endian"}:
        raise ValueError(f"Unsupported PLY format: {fmt!r}")
    if vertex_count < 0:
        raise ValueError("PLY header missing 'element vertex'")
    if seen_elements and seen_elements[0] != "vertex":
        raise ValueError(f"Expected 'vertex' as first PLY element, got {seen_elements[0]!r}")
    return fmt, vertex_count, vertex_props


def _read_ply_ascii_xyz(stream: BinaryIO, vertex_count: int, prop_names: list[str]) -> np.ndarray:
    ix, iy, iz = prop_names.index("x"), prop_names.index("y"), prop_names.index("z")
    max_col = max(ix, iy, iz)
    coords = np.empty((vertex_count, 3), dtype=np.float64)
    for row_idx in range(vertex_count):
        raw_line = stream.readline()
        if not raw_line:
            raise ValueError(f"Unexpected EOF reading ASCII PLY vertex {row_idx}/{vertex_count}")
        parts = raw_line.decode("ascii", errors="strict").split()
        if len(parts) <= max_col:
            raise ValueError(f"Malformed ASCII PLY vertex line {row_idx}: {parts!r}")
        coords[row_idx, 0] = float(parts[ix])
        coords[row_idx, 1] = float(parts[iy])
        coords[row_idx, 2] = float(parts[iz])
    return coords


def _read_ply_binary_xyz(
    stream: BinaryIO,
    vertex_count: int,
    vertex_props: list[tuple[str, str]],
    *,
    endian: str,
) -> np.ndarray:
    dtype = np.dtype(
        [(name, f"{endian}{_PLY_SCALAR_DTYPE[ptype]}") for ptype, name in vertex_props]
    )
    byte_count = vertex_count * dtype.itemsize
    raw_bytes = stream.read(byte_count)
    if len(raw_bytes) < byte_count:
        raise ValueError(
            f"Truncated binary PLY payload: expected {byte_count} bytes, got {len(raw_bytes)}"
        )
    structured = np.frombuffer(raw_bytes, dtype=dtype, count=vertex_count)
    return np.column_stack(
        (
            structured["x"].astype(np.float64, copy=False),
            structured["y"].astype(np.float64, copy=False),
            structured["z"].astype(np.float64, copy=False),
        )
    )


def load_ply_xyz(ply_path: Path, *, max_points: int = 4096) -> np.ndarray:
    """Load vertex (x, y, z) coordinates from binary or ASCII PLY with deterministic subsampling."""
    if max_points < 1:
        raise ValueError(f"max_points must be >= 1, got {max_points}")
    with ply_path.open("rb") as stream:
        fmt, vertex_count, vertex_props = _parse_ply_header(stream)
        prop_names = [name for _, name in vertex_props]
        if not {"x", "y", "z"}.issubset(prop_names):
            raise ValueError(f"PLY vertex element missing x/y/z properties: {prop_names}")
        if vertex_count == 0:
            return np.empty((0, 3), dtype=np.float64)
        if fmt == "ascii":
            coords = _read_ply_ascii_xyz(stream, vertex_count, prop_names)
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            coords = _read_ply_binary_xyz(stream, vertex_count, vertex_props, endian=endian)
    return _deterministic_subsample(_clean_xyz(coords), max_points)


def apply_sim3(
    pts: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Apply similarity transform p' = scale * (R @ p) + t to an (N, 3) point cloud."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) point cloud array, got {arr.shape}")
    rot = np.asarray(rotation, dtype=np.float64)
    trans = np.asarray(translation, dtype=np.float64).reshape(3)
    return float(scale) * (arr @ rot.T) + trans


def _principal_frame(centered: np.ndarray) -> np.ndarray:
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt.T.copy()
    if float(np.linalg.det(basis)) < 0.0:
        basis[:, 2] *= -1.0
    return basis


def _proper_cube_rotations() -> list[np.ndarray]:
    rotations: list[np.ndarray] = []
    for perm in itertools.permutations((0, 1, 2)):
        base = np.zeros((3, 3), dtype=np.float64)
        for row_idx, col_idx in enumerate(perm):
            base[row_idx, col_idx] = 1.0
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            mat = base * np.asarray(signs, dtype=np.float64)[:, None]
            if float(np.linalg.det(mat)) > 0.5:
                rotations.append(mat)
    return rotations


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    var_src = float(np.mean(np.sum(src_c * src_c, axis=1)))
    if var_src <= 1e-12:
        return 1.0, np.eye(3, dtype=np.float64), mu_dst - mu_src
    cov = (dst_c.T @ src_c) / float(len(src))
    u_mat, singular_vals, vt_mat = np.linalg.svd(cov)
    sign_vec = np.ones(3, dtype=np.float64)
    if float(np.linalg.det(u_mat) * np.linalg.det(vt_mat)) < 0.0:
        sign_vec[2] = -1.0
    rot = u_mat @ np.diag(sign_vec) @ vt_mat
    scale = float(np.sum(singular_vals * sign_vec) / var_src)
    scale = max(scale, 1e-6)
    trans = mu_dst - scale * (rot @ mu_src)
    return scale, rot, trans


def _symmetric_chamfer_raw(pred_pts: np.ndarray, gt_pts: np.ndarray, gt_tree: KDTree) -> float:
    d_p2g, _ = gt_tree.query(pred_pts)
    d_g2p, _ = KDTree(pred_pts).query(gt_pts)
    return float(0.5 * (np.mean(d_p2g) + np.mean(d_g2p)))


def _run_symmetric_icp(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    gt_tree: KDTree,
    init: tuple[float, np.ndarray, np.ndarray],
    *,
    max_iters: int = 25,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    scale, rot, trans = init
    best_scale, best_rot, best_trans = scale, rot, trans
    aligned = apply_sim3(pred_pts, scale, rot, trans)
    best_err = _symmetric_chamfer_raw(aligned, gt_pts, gt_tree)

    for _ in range(max_iters):
        d_p2g, idx_p2g = gt_tree.query(aligned)
        d_g2p, idx_g2p = KDTree(aligned).query(gt_pts)
        src_pairs = np.vstack((pred_pts, pred_pts[idx_g2p]))
        dst_pairs = np.vstack((gt_pts[idx_p2g], gt_pts))
        pair_dists = np.concatenate((np.asarray(d_p2g), np.asarray(d_g2p)))
        med = float(np.median(pair_dists))
        if med > 1e-9 and len(pair_dists) > 20:
            inlier = pair_dists <= max(3.0 * med, 1e-6)
            if int(inlier.sum()) >= max(6, len(pair_dists) // 2):
                src_pairs = src_pairs[inlier]
                dst_pairs = dst_pairs[inlier]

        next_scale, next_rot, next_trans = _umeyama_sim3(src_pairs, dst_pairs)
        next_aligned = apply_sim3(pred_pts, next_scale, next_rot, next_trans)
        next_err = _symmetric_chamfer_raw(next_aligned, gt_pts, gt_tree)

        prev_best = best_err
        if next_err < best_err:
            best_err = next_err
            best_scale, best_rot, best_trans = next_scale, next_rot, next_trans
        scale, rot, trans, aligned = next_scale, next_rot, next_trans, next_aligned
        if prev_best <= 1e-12 or abs(prev_best - next_err) / max(prev_best, 1e-12) < 1e-6:
            break

    return best_err, best_scale, best_rot, best_trans


def fit_frame0_sim3(
    pred_pts0: np.ndarray,
    gt_pts0: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit proper Sim(3) (scale, R, t) with det(R)=+1 strictly on frame 0 via PCA + Umeyama ICP."""
    pred_clean = _clean_xyz(pred_pts0)
    gt_clean = _clean_xyz(gt_pts0)
    if len(pred_clean) == 0 or len(gt_clean) == 0:
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    mu_p = pred_clean.mean(axis=0)
    mu_q = gt_clean.mean(axis=0)
    if len(pred_clean) < 3 or len(gt_clean) < 3:
        return 1.0, np.eye(3, dtype=np.float64), mu_q - mu_p

    pred_icp = _deterministic_subsample(pred_clean, 1024)
    gt_icp = _deterministic_subsample(gt_clean, 1024)
    pred_coarse = _deterministic_subsample(pred_icp, 256)
    gt_coarse = _deterministic_subsample(gt_icp, 256)

    pc = pred_icp - pred_icp.mean(axis=0)
    qc = gt_icp - gt_icp.mean(axis=0)
    rms_p = float(np.sqrt(np.mean(np.sum(pc * pc, axis=1))))
    rms_q = float(np.sqrt(np.mean(np.sum(qc * qc, axis=1))))
    if rms_p <= 1e-12 or rms_q <= 1e-12:
        return 1.0, np.eye(3, dtype=np.float64), mu_q - mu_p
    init_scale = rms_q / rms_p

    up = _principal_frame(pc)
    uq = _principal_frame(qc)
    candidate_rots = [uq @ cube @ up.T for cube in _proper_cube_rotations()]
    candidate_rots.append(np.eye(3, dtype=np.float64))

    coarse_tree = KDTree(gt_coarse)
    mu_p_icp = pred_icp.mean(axis=0)
    mu_q_icp = gt_icp.mean(axis=0)
    scored_rots: list[tuple[float, np.ndarray]] = []
    for rot in candidate_rots:
        trans = mu_q_icp - init_scale * (rot @ mu_p_icp)
        err = _symmetric_chamfer_raw(
            apply_sim3(pred_coarse, init_scale, rot, trans), gt_coarse, coarse_tree
        )
        scored_rots.append((err, rot))
    scored_rots.sort(key=lambda item: item[0])

    top_rots: list[np.ndarray] = []
    for _, rot in scored_rots:
        if all(float(np.linalg.norm(rot - chosen)) > 1e-3 for chosen in top_rots):
            top_rots.append(rot)
            if len(top_rots) >= 4:
                break

    icp_tree = KDTree(gt_icp)
    best_result: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for rot in top_rots:
        trans = mu_q_icp - init_scale * (rot @ mu_p_icp)
        res = _run_symmetric_icp(pred_icp, gt_icp, icp_tree, (init_scale, rot, trans))
        if best_result is None or res[0] < best_result[0]:
            best_result = res

    assert best_result is not None
    _, final_scale, final_rot, final_trans = best_result
    return float(final_scale), final_rot, final_trans


def compute_chamfer_and_fscore(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    *,
    scene_diag: float,
) -> tuple[float, float, float]:
    """Compute (chamfer_l2_norm, fscore_5pct, fscore_10pct) normalized by scene_diag."""
    if not np.isfinite(scene_diag) or scene_diag <= 0.0:
        raise ValueError(f"scene_diag must be finite and positive, got {scene_diag}")
    pred_clean = _clean_xyz(pred_pts)
    gt_clean = _clean_xyz(gt_pts)
    if len(pred_clean) == 0 and len(gt_clean) == 0:
        return 0.0, 1.0, 1.0
    if len(pred_clean) == 0 or len(gt_clean) == 0:
        return 1.0, 0.0, 0.0

    d_p2g, _ = KDTree(gt_clean).query(pred_clean)
    d_g2p, _ = KDTree(pred_clean).query(gt_clean)
    d_p2g_arr = np.asarray(d_p2g, dtype=np.float64)
    d_g2p_arr = np.asarray(d_g2p, dtype=np.float64)

    chamfer_l2_norm = max(0.0, float(0.5 * (np.mean(d_p2g_arr) + np.mean(d_g2p_arr)) / scene_diag))

    def _fscore(threshold: float) -> float:
        precision = float(np.mean(d_p2g_arr <= threshold))
        recall = float(np.mean(d_g2p_arr <= threshold))
        if precision + recall <= 0.0:
            return 0.0
        return float(np.clip((2.0 * precision * recall) / (precision + recall), 0.0, 1.0))

    return chamfer_l2_norm, _fscore(0.05 * scene_diag), _fscore(0.10 * scene_diag)


def _compute_scene_diag(gt_frame0: np.ndarray) -> float:
    """Derive normalization scale strictly from frame 0 ONLY (fixed 1.0 fallback if degenerate)."""
    if len(gt_frame0) >= 2:
        diag0 = float(np.linalg.norm(gt_frame0.max(axis=0) - gt_frame0.min(axis=0)))
        if diag0 > 1e-6:
            return diag0
    return 1.0


def evaluate_3d_sequence(
    pred_frames_xyz: Sequence[np.ndarray],
    gt_ply_or_xyz: Sequence[Path | np.ndarray],
    *,
    frame0_sim3: tuple[float, np.ndarray, np.ndarray] | None = None,
    scene_diag: float | None = None,
    start_frame_idx: int = 0,
) -> Geometry3DMetrics:
    """Evaluate a 3D rollout sequence with Sim(3) fit strictly on frame 0 and frozen over t>=1."""
    if not pred_frames_xyz or len(pred_frames_xyz) != len(gt_ply_or_xyz):
        raise ValueError(
            "Expected equal nonempty 3D frame sequences, "
            f"got pred={len(pred_frames_xyz)} vs gt={len(gt_ply_or_xyz)}"
        )

    pred_frames = [_clean_xyz(pts) for pts in pred_frames_xyz]
    gt_frames = [
        load_ply_xyz(item) if isinstance(item, Path) else _clean_xyz(item) for item in gt_ply_or_xyz
    ]
    resolved_diag = (
        float(scene_diag)
        if scene_diag is not None and scene_diag > 1e-6
        else _compute_scene_diag(gt_frames[0])
    )
    tail_only = frame0_sim3 is not None or start_frame_idx > 0
    scale, rot, trans = (
        fit_frame0_sim3(pred_frames[0], gt_frames[0]) if frame0_sim3 is None else frame0_sim3
    )

    chamfers: list[float] = []
    f5s: list[float] = []
    f10s: list[float] = []
    drifts: list[float] = []

    for local_idx, (pred_pts, gt_pts) in enumerate(zip(pred_frames, gt_frames, strict=True)):
        abs_frame_idx = start_frame_idx + local_idx
        aligned = apply_sim3(pred_pts, scale, rot, trans)
        ch, f5, f10 = compute_chamfer_and_fscore(aligned, gt_pts, scene_diag=resolved_diag)
        chamfers.append(ch)
        f5s.append(f5)
        f10s.append(f10)
        if (tail_only or abs_frame_idx >= 1) and len(aligned) > 0 and len(gt_pts) > 0:
            drift = float(
                np.linalg.norm(aligned.mean(axis=0) - gt_pts.mean(axis=0)) / resolved_diag
            )
            drifts.append(max(0.0, drift))

    return Geometry3DMetrics(
        chamfer_l2_norm=float(np.mean(chamfers)),
        fscore_5pct=float(np.mean(f5s)),
        fscore_10pct=float(np.mean(f10s)),
        dynamic_centroid_drift_norm=float(np.mean(drifts)) if drifts else 0.0,
        frame0_align_chamfer=0.0 if tail_only else float(chamfers[0]),
        num_frames=len(pred_frames),
    )
