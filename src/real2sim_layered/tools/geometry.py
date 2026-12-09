"""Depth/camera estimators, 3D asset lifters, and multi-granularity part decomposers."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import re
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from trimesh.visual.texture import TextureVisuals

from real2sim_layered.schemas import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    LiftedAssetBundle,
    LiftedAssetRecord,
    MultiGranularityPartGraph,
    MvoikCase,
    PartGeometryNode,
    SlotCapabilitySpec,
)
from real2sim_layered.schemas.models import Vec3
from real2sim_layered.tools.mvoik4d import anonymize_case_token
from real2sim_layered.tools.trackers import _component_crop, _regions


def _vertex_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    visual = mesh.visual
    if visual is None:
        return np.tile([115, 140, 166, 255], (len(mesh.vertices), 1))
    if isinstance(visual, TextureVisuals):
        visual = visual.to_color()
    return np.asarray(visual.vertex_colors)


def _asset_digest(mesh: trimesh.Trimesh, crop: np.ndarray | None, options: tuple) -> str:
    digest = hashlib.sha256(repr(options).encode())
    for array in (mesh.vertices, mesh.faces, _vertex_colors(mesh), crop):
        if array is not None:
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _cached_asset(path: Path, fingerprint: str) -> LiftedAssetRecord | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    if payload["fingerprint"] != fingerprint:
        return None
    record = LiftedAssetRecord.model_validate(payload["asset"])
    paths = [record.mesh_path, record.texture_path, *record.collision_mesh_paths]
    return record if all(path is not None and path.is_file() for path in paths) else None


def _normalized_mesh(mesh: trimesh.Trimesh, size: Vec3, align: bool) -> trimesh.Trimesh:
    result = mesh.copy()
    if result.is_empty or not np.isfinite(result.vertices).all():
        raise ValueError("Mesh must contain finite vertices and faces")
    if align:
        result.vertices = np.asarray(result.vertices)[:, [0, 2, 1]] * [1, -1, 1]
    result.fix_normals(multibody=True)
    if result.volume < 0:
        result.invert()
    extents = np.asarray(result.extents)
    if np.any(extents <= 0) or not np.isfinite(size).all() or min(size) <= 0:
        raise ValueError("Mesh extents and target size must be positive and finite")
    result.apply_translation(-np.asarray(result.bounds).mean(axis=0))
    result.apply_scale(float(np.min(np.asarray(size) / extents)))
    return result


def _photo_texture(mesh: trimesh.Trimesh, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if crop.ndim != 3 or crop.shape[2] != 4:
        raise ValueError("Photo texture requires an RGBA crop")
    rgba = np.asarray(crop)
    if np.issubdtype(rgba.dtype, np.floating):
        rgba = np.clip(rgba * 255, 0, 255).astype(np.uint8)
    mask = rgba[..., 3] >= 128
    if not mask.any():
        raise ValueError("Photo texture requires visible foreground")
    eroded = np.asarray(
        binary_erosion(mask, iterations=max(2, round(min(mask.shape) * 0.02))), dtype=bool
    )
    if not eroded.any():
        distances = np.asarray(distance_transform_edt(mask))
        eroded = distances == distances.max()
    nearest = np.asarray(
        distance_transform_edt(~eroded, return_distances=False, return_indices=True), dtype=int
    )
    texture = rgba[..., :3][tuple(nearest)].astype(np.uint8)
    rows, columns = np.where(mask)
    uv = (mesh.vertices[:, [0, 2]] - mesh.bounds[0, [0, 2]]) / mesh.extents[[0, 2]]
    uv[:, 0] = (columns.min() + uv[:, 0] * np.ptp(columns)) / max(1, mask.shape[1] - 1)
    uv[:, 1] = 1 - (rows.max() - uv[:, 1] * np.ptp(rows)) / max(1, mask.shape[0] - 1)
    return texture, uv


def _vertex_texture(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh.vertices)
    radius = np.maximum(np.linalg.norm(vertices, axis=1), 1e-12)
    uv = np.column_stack(
        (
            np.arctan2(vertices[:, 1], vertices[:, 0]) / (2 * np.pi) + 0.5,
            np.arcsin(np.clip(vertices[:, 2] / radius, -1, 1)) / np.pi + 0.5,
        )
    )
    colors = _vertex_colors(mesh)[:, :3]
    horizontal, vertical = np.meshgrid(np.linspace(0, 1, 256), np.linspace(1, 0, 128))
    tiled_uv = np.concatenate((uv - np.array([1, 0]), uv, uv + np.array([1, 0])))
    _, indices = KDTree(tiled_uv).query(np.column_stack((horizontal.ravel(), vertical.ravel())))
    return colors[indices % len(colors)].reshape(128, 256, 3), uv


def _write_visual(mesh: trimesh.Trimesh, uv: np.ndarray, path: Path) -> None:
    with path.open("w") as stream:
        for vertex in mesh.vertices:
            stream.write("v " + " ".join(map(str, vertex)) + "\n")
        for coordinate in uv:
            stream.write("vt " + " ".join(map(str, coordinate)) + "\n")
        for face in mesh.faces:
            stream.write("f " + " ".join(f"{index + 1}/{index + 1}" for index in face) + "\n")


def _collision_hulls(mesh: trimesh.Trimesh, threshold: float, limit: int) -> list[trimesh.Trimesh]:
    try:
        import coacd
    except ImportError:
        warnings.warn("CoACD unavailable: using a single convex hull", RuntimeWarning, stacklevel=2)
        return [mesh.convex_hull]
    decomposed = coacd.run_coacd(
        coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold, max_convex_hull=limit
    )
    if not decomposed:
        raise RuntimeError("CoACD returned no collision hulls")
    return [
        trimesh.Trimesh(vertices=vertices, faces=faces).convex_hull
        for vertices, faces in decomposed
    ]


def _extract_existing_texture(
    mesh: trimesh.Trimesh,
) -> tuple[np.ndarray, np.ndarray] | None:
    visual = mesh.visual
    if not isinstance(visual, TextureVisuals):
        return None
    uv = getattr(visual, "uv", None)
    material = getattr(visual, "material", None)
    image = getattr(material, "image", None) if material is not None else None
    if image is None and material is not None:
        image = getattr(material, "baseColorTexture", None)
    if uv is None or image is None:
        return None
    uv_arr = np.asarray(uv, dtype=np.float32)
    if uv_arr.shape != (len(mesh.vertices), 2) or not np.isfinite(uv_arr).all():
        return None
    tex = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return tex, uv_arr


def _raster_xz_mask(
    points: np.ndarray, lo: np.ndarray, hi: np.ndarray, grid: int = 40
) -> np.ndarray:
    span = np.maximum(hi - lo, 1e-4)
    u = np.clip(((points[:, 0] - lo[0]) / span[0] * (grid - 1)).astype(int), 0, grid - 1)
    v = np.clip(((points[:, 2] - lo[2]) / span[2] * (grid - 1)).astype(int), 0, grid - 1)
    canvas = np.zeros((grid, grid), dtype=bool)
    canvas[v, u] = True
    return canvas


def align_mesh_orientation_to_pointcloud(
    mesh: trimesh.Trimesh, obs_points_world: np.ndarray
) -> trimesh.Trimesh:
    """Align mesh rotation in MuJoCo z-up coords to observed front-facing MoGe-2 point cloud."""
    if len(obs_points_world) < 16 or mesh.is_empty:
        return mesh
    centered_obs = obs_points_world - np.median(obs_points_world, axis=0, keepdims=True)
    obs_lo = np.percentile(centered_obs, 3.0, axis=0)
    obs_hi = np.percentile(centered_obs, 97.0, axis=0)
    obs_span = np.maximum(obs_hi - obs_lo, 0.02)
    obs_mask = _raster_xz_mask(centered_obs, obs_lo, obs_hi)

    sampled = trimesh.sample.sample_surface(mesh, 1500, seed=0)[0]
    sample_v = np.asarray(sampled, dtype=np.float64)
    sample_v = sample_v - sample_v.mean(axis=0, keepdims=True)

    best_score = float("inf")
    best_rot = np.eye(3, dtype=np.float64)
    for yaw_deg in range(0, 360, 15):
        for pitch_deg in (-15, 0, 15):
            rot = Rotation.from_euler("zx", [yaw_deg, pitch_deg], degrees=True).as_matrix()
            rv = sample_v @ rot.T
            rv_lo = rv.min(axis=0)
            rv_hi = rv.max(axis=0)
            rv_span = np.maximum(rv_hi - rv_lo, 1e-4)
            scale = float(np.median(obs_span[[0, 2]] / rv_span[[0, 2]]))
            rv_scaled = rv * scale
            # Front-facing hemisphere along camera viewing direction (+Y_w from -Y_w camera).
            y_cut = float(np.percentile(rv_scaled[:, 1], 55.0))
            front = rv_scaled[rv_scaled[:, 1] <= y_cut]
            if len(front) < 16:
                continue
            dists, _ = KDTree(front).query(centered_obs)
            chamfer = float(np.mean(dists)) / max(0.03, float(np.max(obs_span)))
            pred_mask = _raster_xz_mask(front, obs_lo, obs_hi)
            inter = float(np.logical_and(obs_mask, pred_mask).sum())
            union = float(np.logical_or(obs_mask, pred_mask).sum())
            iou_loss = 1.0 - (inter / max(1.0, union))
            score = chamfer + 0.65 * iou_loss
            if score < best_score:
                best_score = score
                best_rot = rot

    aligned = mesh.copy()
    aligned.vertices = np.asarray(aligned.vertices, dtype=np.float64) @ best_rot.T
    return aligned


def _load_mask_bool(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    with Image.open(path) as img:
        return np.asarray(img.convert("L")) >= 128


def _mesh_vertices_subsampled(mesh_path: Path, max_verts: int = 4096) -> np.ndarray | None:
    if not mesh_path.is_file():
        return None
    loaded = trimesh.load(str(mesh_path), process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            return None
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
        return None
    if len(mesh.faces) > 0:
        sampled = np.asarray(
            trimesh.sample.sample_surface(mesh, max_verts, seed=0)[0], dtype=np.float64
        )
        return sampled
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 4:
        return None
    if len(verts) > max_verts:
        verts = verts[:: max(1, len(verts) // max_verts)][:max_verts]
    return verts


def seat_touching_meshes_in_depth(
    tracks: InstanceTrackBundle,
    depth: CameraDepthBundle,
    assets: LiftedAssetBundle,
    *,
    seat_margin_m: float = 0.004,
    max_gap_m: float = 0.12,
) -> CameraDepthBundle:
    """Close residual 3D mesh-to-mesh surface gaps for pixel-adjacent touching pairs at frame 0."""
    if not tracks.frame_indices or len(tracks.instance_ids) < 2:
        return depth
    idx0 = tracks.frame_indices[0]
    masks0: dict[str, np.ndarray] = {}
    areas0: dict[str, int] = {}
    verts_local: dict[str, np.ndarray] = {}
    for eid in tracks.instance_ids:
        if eid not in depth.positions_3d_by_instance or not depth.positions_3d_by_instance[eid]:
            continue
        record = assets.assets.get(eid)
        if record is None or record.mesh_path is None:
            continue
        mpath = tracks.mask_paths_by_instance.get(eid, {}).get(idx0)
        mask = _load_mask_bool(mpath) if mpath is not None else None
        if mask is None or (area := int(mask.sum())) < 25:
            continue
        verts = _mesh_vertices_subsampled(record.mesh_path)
        if verts is None:
            continue
        masks0[eid] = mask
        areas0[eid] = area
        verts_local[eid] = verts

    if len(masks0) < 2:
        return depth
    updated_positions = {eid: list(traj) for eid, traj in depth.positions_3d_by_instance.items()}
    ordered = sorted(masks0, key=lambda eid: areas0[eid], reverse=True)
    seated: set[str] = set()
    for i, anchor in enumerate(ordered):
        # Use strict 2-pixel adjacency so only genuinely touching SAM2 masks are seated.
        dilated_a = np.asarray(binary_dilation(masks0[anchor], iterations=2), dtype=bool)
        pos_a = np.asarray(updated_positions[anchor][0][1], dtype=np.float64)
        tree_a = KDTree(verts_local[anchor] + pos_a)
        for other in ordered[i + 1 :]:
            if other in seated or not (dilated_a & masks0[other]).any():
                continue
            pos_b = np.asarray(updated_positions[other][0][1], dtype=np.float64)
            v_b = verts_local[other] + pos_b
            dists, idxs = tree_a.query(v_b)
            dists_arr = np.asarray(dists, dtype=np.float64)
            idxs_arr = np.asarray(idxs, dtype=np.int64)
            best_b = int(np.argmin(dists_arr))
            d_min = float(dists_arr[best_b])
            if 0.0005 < d_min <= max_gap_m:
                p_a = verts_local[anchor][int(idxs_arr[best_b])] + pos_a
                p_b = v_b[best_b]
                v_gap = p_a - p_b
                shift = v_gap * ((d_min + seat_margin_m) / d_min)
                updated_positions[other] = [
                    (
                        fidx,
                        (
                            float(p[0] + shift[0]),
                            float(p[1] + shift[1]),
                            max(0.008, float(p[2] + shift[2])),
                        ),
                    )
                    for fidx, p in updated_positions[other]
                ]
            seated.add(other)
    return depth.model_copy(update={"positions_3d_by_instance": updated_positions})


def decompose_and_export_mesh(
    raw_mesh: trimesh.Trimesh,
    target_size_m: Vec3,
    out_dir: Path,
    asset_id: str,
    *,
    align_yup_to_zup: bool = False,
    source_rgba_crop: np.ndarray | None = None,
    coacd_threshold: float = 0.08,
    max_convex_hulls: int = 6,
) -> LiftedAssetRecord:
    """Export centered metric visual geometry, photo/painted UVs and convex collision assets."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", asset_id):
        raise ValueError("asset_id must be a nonempty filesystem-safe identifier")
    if max_convex_hulls < 1 or not np.isfinite(coacd_threshold) or coacd_threshold <= 0:
        raise ValueError("CoACD threshold and hull limit must be positive")
    options = (target_size_m, align_yup_to_zup, coacd_threshold, max_convex_hulls)
    fingerprint = _asset_digest(raw_mesh, source_rgba_crop, options)
    out_dir = out_dir.resolve()
    meta_path = out_dir / f"{asset_id}_meta.json"
    cached = _cached_asset(meta_path, fingerprint)
    if cached is not None:
        return cached
    mesh = _normalized_mesh(raw_mesh, target_size_m, align_yup_to_zup)
    existing_tex = _extract_existing_texture(mesh)
    if existing_tex is not None:
        texture, uv = existing_tex
    elif source_rgba_crop is not None:
        texture, uv = _photo_texture(mesh, source_rgba_crop)
    else:
        texture, uv = _vertex_texture(mesh)
    hulls = _collision_hulls(mesh, coacd_threshold, max_convex_hulls)
    out_dir.mkdir(parents=True, exist_ok=True)
    texture_path = out_dir / f"{asset_id}_texture.png"
    mesh_path = out_dir / f"{asset_id}_visual.obj"
    Image.fromarray(texture).save(texture_path)
    _write_visual(mesh, uv, mesh_path)
    hull_paths = []
    for index, hull in enumerate(hulls):
        path = out_dir / f"{asset_id}_hull_{index}.obj"
        hull.export(str(path))
        hull_paths.append(path)
    color = texture.reshape(-1, 3).mean(axis=0) / 255
    record = LiftedAssetRecord(
        entity_id=asset_id,
        mesh_path=mesh_path,
        texture_path=texture_path,
        collision_mesh_paths=hull_paths,
        size_m=cast(Vec3, tuple(map(float, mesh.extents))),
        mean_rgba=(float(color[0]), float(color[1]), float(color[2]), 1.0),
    )
    meta_path.write_text(
        json.dumps({"fingerprint": fingerprint, "asset": record.model_dump(mode="json")})
    )
    return record


# ---------------------------------------------------------------------------
# Depth & Camera Estimators
# ---------------------------------------------------------------------------


@dataclass
class CanonicalFloorDepthEstimator:
    """Deterministic canonical floor/camera estimator for offline CPU smoke tests."""

    floor_z_m: float = 0.0

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="canonical_floor",
            slot="depth_camera",
            metric_scale=True,
        )

    def estimate(self, case: MvoikCase, *, cutoff_frame: int | None = None) -> CameraDepthBundle:
        _ = (case, cutoff_frame)
        return CameraDepthBundle(
            estimator_id=self.capability.plugin_id,
            metric_scale=True,
            floor_z_m=self.floor_z_m,
            camera=CameraSpec(name="input", position=(0.0, -1.2, 0.55)),
        )


@dataclass
class MoGeMetricDepthEstimator:
    """Capability-declared metric depth & intrinsics estimator (MoGe / Depth Anything)."""

    checkpoint_path: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="moge_metric",
            slot="depth_camera",
            metric_scale=True,
        )

    def estimate(self, case: MvoikCase, *, cutoff_frame: int | None = None) -> CameraDepthBundle:
        _ = (case, cutoff_frame)
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            raise RuntimeError("MoGe metric depth estimator requires a bound checkpoint path.")
        raise NotImplementedError("GPU MoGe inference executes on the cluster worker node.")


# ---------------------------------------------------------------------------
# 3D Asset Lifters (Generic Slot: Procedural / Hunyuan3D-2 / SAM 3D Objects)
# ---------------------------------------------------------------------------


@dataclass
class ProceduralProxyLifter:
    """Lightweight offline primitive proxy lifter with canonical placement."""

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="procedural_proxy",
            slot="asset_lifter",
            provides_scene_pose=False,
            provides_parts=False,
            handles_occlusion=False,
        )

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle:
        _ = case
        floor_z = depth.floor_z_m if depth is not None else 0.0
        ids = tracks.instance_ids or ["entity_0"]
        assets: dict[str, LiftedAssetRecord] = {}
        for idx, entity_id in enumerate(ids):
            x_off = (idx - 0.5 * (len(ids) - 1)) * 0.14
            assets[entity_id] = LiftedAssetRecord(
                entity_id=entity_id,
                primitive_fallback="box",
                size_m=(0.05, 0.05, 0.05),
                scene_position=(x_off, 0.0, floor_z + 0.06),
            )
        return LiftedAssetBundle(
            lifter_id=self.capability.plugin_id,
            provides_scene_pose=False,
            provides_parts=False,
            assets=assets,
        )


def _remap_dino_state(state: dict[str, Any], prefix: str) -> None:
    replacements = {
        ".attention.attention.query.": ".attention.q_proj.",
        ".attention.attention.key.": ".attention.k_proj.",
        ".attention.attention.value.": ".attention.v_proj.",
        ".attention.output.dense.": ".attention.o_proj.",
        ".mlp.weights_out.": ".mlp.down_proj.",
    }
    for key in list(state):
        if not key.startswith(prefix):
            continue
        if ".mlp.weights_in." in key:
            gate, up = state.pop(key).chunk(2, dim=0)
            state[key.replace(".mlp.weights_in.", ".mlp.gate_proj.")] = gate
            state[key.replace(".mlp.weights_in.", ".mlp.up_proj.")] = up
            continue
        for old, new in replacements.items():
            if old in key:
                state[key.replace(old, new)] = state.pop(key)
                break


class _UnavailableMeshFilter:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError(
            "Optional pymeshlab filters are unavailable; use trimesh/CoACD processing"
        )


def _rgba_only_remove(image: Image.Image, **_kwargs: Any) -> Image.Image:
    if image.mode != "RGBA" or image.getchannel("A").getextrema()[0] == 255:
        raise ValueError("Background removal requires a pre-segmented RGBA input")
    return image


@contextmanager
def _hunyuan_import_shims() -> Iterator[None]:
    from transformers import Dinov2Model

    model_class = cast(Any, Dinov2Model)
    original = model_class._load_from_state_dict
    diff_cls: Any = None
    orig_from_pretrained: Any = None
    if importlib.util.find_spec("diffusers") is not None:
        diff_cls = cast(Any, importlib.import_module("diffusers").DiffusionPipeline)
        orig_from_pretrained = diff_cls.from_pretrained.__func__

    def load(model: Any, state: dict[str, Any], prefix: str, *args: Any, **kwargs: Any) -> Any:
        if any(".attention.q_proj." in name for name in model.state_dict()):
            _remap_dino_state(state, prefix)
        return original(model, state, prefix, *args, **kwargs)

    def trust_local_custom(cls: Any, *args: Any, **kwargs: Any) -> Any:
        if "custom_pipeline" in kwargs:
            kwargs.setdefault("trust_remote_code", True)
        return orig_from_pretrained(cls, *args, **kwargs)

    replacements = {
        "pymeshlab": {"MeshSet": _UnavailableMeshFilter, "Mesh": _UnavailableMeshFilter},
        "rembg": {"remove": _rgba_only_remove, "new_session": _UnavailableMeshFilter},
    }
    installed = []
    model_class._load_from_state_dict = load
    if diff_cls is not None:
        diff_cls.from_pretrained = classmethod(trust_local_custom)
    try:
        for name, attributes in replacements.items():
            if name not in sys.modules:
                module = ModuleType(name)
                module.__dict__.update(attributes)
                sys.modules[name] = module
                installed.append(name)
        yield
    finally:
        model_class._load_from_state_dict = original
        if diff_cls is not None and orig_from_pretrained is not None:
            diff_cls.from_pretrained = classmethod(orig_from_pretrained)
        for name in installed:
            del sys.modules[name]


def _entity_crop(case: MvoikCase, tracks: InstanceTrackBundle, entity_id: str) -> np.ndarray:
    path = tracks.cropped_rgba_paths.get(entity_id)
    if path is None and not case.input_frames:
        raise ValueError("Lifting requires an RGBA crop or an input frame")
    with Image.open(path if path is not None else case.input_frames[0]) as image:
        rgba = image.convert("RGBA")
        bounds = rgba.getchannel("A").getbbox()
        if bounds is None:
            raise ValueError(f"No visible foreground for {entity_id}")
        if path is None and (
            len(tracks.instance_ids) > 1 or tracks.centroids_px_by_instance.get(entity_id)
        ):
            return _isolated_crop(np.array(rgba), tracks, entity_id)
        if path is None:
            rgba = rgba.crop(bounds)
        return np.array(rgba)


def _isolated_crop(rgba: np.ndarray, tracks: InstanceTrackBundle, entity_id: str) -> np.ndarray:
    _, labels, _, centers = _regions(rgba)
    centroids = tracks.centroids_px_by_instance.get(entity_id)
    if not labels or not centroids:
        raise ValueError(
            f"Multi-instance lifting requires a crop or initial centroid for {entity_id}"
        )
    distances = np.linalg.norm(centers[labels] - np.asarray(centroids[0]), axis=1)
    return _component_crop(rgba, labels[int(np.argmin(distances))])


def _lift_position(
    case: MvoikCase, tracks: InstanceTrackBundle, entity_id: str, floor_z: float, size: Vec3
) -> Vec3:
    centers = tracks.centroids_px_by_instance.get(entity_id)
    if centers:
        horizontal, vertical = centers[0]
        return (
            (horizontal / case.width - 0.5) * 0.6,
            0.0,
            floor_z + size[2] / 2 + (1 - vertical / case.height) * 0.3,
        )
    index = tracks.instance_ids.index(entity_id) if entity_id in tracks.instance_ids else 0
    return ((index - (len(tracks.instance_ids) - 1) / 2) * 0.14, 0.0, floor_z + size[2] / 2 + 0.02)


def _prepare_rgba_square_pil(rgba_crop: np.ndarray, foreground_ratio: float = 0.85) -> Image.Image:
    """Pad a segmented RGBA crop onto a transparent square canvas for Hunyuan3D-2mini."""
    h, w, _ = rgba_crop.shape
    side = max(64, round(max(h, w) / max(0.2, foreground_ratio)))
    canvas = np.zeros((side, side, 4), dtype=np.uint8)
    oy = (side - h) // 2
    ox = (side - w) // 2
    canvas[oy : oy + h, ox : ox + w] = rgba_crop
    return Image.fromarray(canvas, mode="RGBA")


@dataclass
class Hunyuan3DLifter:
    """3D mesh + optional 360-deg texture lifter supporting mini-turbo and full Hunyuan3D-2."""

    repo_dir: Path | None = None
    out_dir: Path | None = None
    device: str | None = None
    model_variant: str = "mini"
    enable_paint: bool = False
    octree_resolution: int = 160
    num_inference_steps: int = 5
    _pipeline: Any = field(default=None, init=False, repr=False)
    _paint_pipeline: Any = field(default=None, init=False, repr=False)

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        import torch
        from huggingface_hub import snapshot_download

        if self.repo_dir is None:
            raise RuntimeError("Hunyuan3D requires a source checkout")
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.model_variant == "full":
            repo_id = "tencent/Hunyuan3D-2"
            dit_sub = "hunyuan3d-dit-v2-0"
            vae_sub = "hunyuan3d-vae-v2-0"
            allow_patterns = [
                "config.json",
                f"{dit_sub}/*",
                f"{vae_sub}/*",
            ]
        else:
            repo_id = "tencent/Hunyuan3D-2mini"
            dit_sub = "hunyuan3d-dit-v2-mini-turbo"
            vae_sub = "hunyuan3d-vae-v2-mini-turbo"
            allow_patterns = [
                "config.json",
                f"{dit_sub}/*.yaml",
                f"{dit_sub}/*.safetensors",
                f"{vae_sub}/*.yaml",
                f"{vae_sub}/*.safetensors",
            ]
        try:
            checkpoint = snapshot_download(
                repo_id,
                allow_patterns=allow_patterns,
                local_files_only=True,
            )
        except Exception:
            checkpoint = snapshot_download(
                repo_id,
                allow_patterns=allow_patterns,
            )
        checkout = str(self.repo_dir.resolve())
        sys.path.insert(0, checkout)
        try:
            with _hunyuan_import_shims():
                pipeline_class = importlib.import_module(
                    "hy3dgen.shapegen"
                ).Hunyuan3DDiTFlowMatchingPipeline
                pipeline = pipeline_class.from_pretrained(
                    checkpoint,
                    subfolder=dit_sub,
                    use_safetensors=True,
                    device=device,
                    dtype=torch.float32 if device == "cpu" else torch.float16,
                )
                pipeline.vae = type(pipeline.vae).from_pretrained(
                    checkpoint,
                    subfolder=vae_sub,
                    use_safetensors=True,
                    device=device,
                    dtype=torch.float32 if device == "cpu" else torch.float16,
                )
                if hasattr(pipeline, "enable_flashvdm") and self.model_variant != "full":
                    pipeline.enable_flashvdm()
                self._pipeline = pipeline
        finally:
            sys.path.remove(checkout)
        return self._pipeline

    def _try_paint_mesh(self, raw_mesh: trimesh.Trimesh, crop_pil: Image.Image) -> trimesh.Trimesh:
        if not self.enable_paint or self.repo_dir is None:
            return raw_mesh
        if importlib.util.find_spec("custom_rasterizer") is None:
            return raw_mesh
        checkout = str(self.repo_dir.resolve())
        sys.path.insert(0, checkout)
        try:
            with _hunyuan_import_shims():
                if self._paint_pipeline is None:
                    paint_cls = importlib.import_module("hy3dgen.texgen").Hunyuan3DPaintPipeline
                    self._paint_pipeline = paint_cls.from_pretrained("tencent/Hunyuan3D-2")
                painted = self._paint_pipeline(raw_mesh, image=crop_pil)
                if isinstance(painted, trimesh.Trimesh):
                    return painted
        except Exception as exc:
            warnings.warn(
                f"Hunyuan3D paint skipped ({exc}); falling back to photo UV texture",
                RuntimeWarning,
                stacklevel=2,
            )
        finally:
            if checkout in sys.path:
                sys.path.remove(checkout)
        return raw_mesh

    def _lift_crop(
        self,
        crop: np.ndarray,
        directory: Path,
        entity_id: str,
        *,
        target_size_m: Vec3 = (0.12, 0.12, 0.12),
        obs_points_world: np.ndarray | None = None,
    ) -> LiftedAssetRecord:
        obs_sig = (
            hashlib.sha256(np.ascontiguousarray(obs_points_world).tobytes()).hexdigest()[:16]
            if obs_points_world is not None and len(obs_points_world) > 0
            else None
        )
        signature = hashlib.sha256(
            crop.tobytes()
            + repr(
                (
                    crop.shape,
                    self.model_variant,
                    self.enable_paint,
                    self.octree_resolution,
                    self.num_inference_steps,
                    target_size_m,
                    obs_sig,
                )
            ).encode()
        ).hexdigest()
        meta_path = directory / f"{entity_id}_meta.json"
        if meta_path.is_file():
            payload = json.loads(meta_path.read_text())
            if payload.get("lifting_fingerprint") == signature:
                cached = _cached_asset(meta_path, payload["fingerprint"])
                if cached is not None:
                    return cached
        pipeline = self._load_pipeline()
        meshes: list[Any] = []
        last_error: RuntimeError | None = None
        used_pil = _prepare_rgba_square_pil(crop, foreground_ratio=0.85)
        for ratio, octree_res in (
            (0.85, self.octree_resolution),
            (0.70, min(128, self.octree_resolution)),
        ):
            used_pil = _prepare_rgba_square_pil(crop, foreground_ratio=ratio)
            try:
                meshes = pipeline(
                    image=used_pil,
                    num_inference_steps=self.num_inference_steps,
                    octree_resolution=octree_res,
                    output_type="trimesh",
                )
            except RuntimeError as exc:
                last_error = exc
                continue
            if meshes and isinstance(meshes[0], trimesh.Trimesh):
                break
        if not meshes or not isinstance(meshes[0], trimesh.Trimesh):
            raw_mesh = trimesh.creation.box(extents=(0.08, 0.08, 0.08))
            if last_error is None:
                raise RuntimeError("Hunyuan3D did not return a triangle mesh")
        else:
            raw_mesh = meshes[0]
            if len(raw_mesh.faces) > 12000:
                try:
                    raw_mesh = raw_mesh.simplify_quadric_decimation(face_count=8000)
                except Exception as exc:
                    warnings.warn(f"Mesh decimation skipped ({exc})", RuntimeWarning, stacklevel=2)
            raw_mesh = self._try_paint_mesh(raw_mesh, used_pil)
        align_y2z = True
        if obs_points_world is not None and len(obs_points_world) >= 16:
            raw_mesh = _normalized_mesh(raw_mesh, target_size_m, True)
            raw_mesh = align_mesh_orientation_to_pointcloud(raw_mesh, obs_points_world)
            align_y2z = False
        asset = decompose_and_export_mesh(
            raw_mesh,
            target_size_m,
            directory,
            entity_id,
            align_yup_to_zup=align_y2z,
            source_rgba_crop=crop,
        )
        payload = json.loads(meta_path.read_text())
        payload["lifting_fingerprint"] = signature
        meta_path.write_text(json.dumps(payload))
        return asset

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="hunyuan3d_2_full" if self.model_variant == "full" else "hunyuan3d_2",
            slot="asset_lifter",
            provides_scene_pose=self.model_variant == "full",
            provides_parts=False,
            handles_occlusion=False,
        )

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle:
        if depth is None:
            raise ValueError(
                "hunyuan3d_2 requires a CameraDepthBundle for 3D pose/scale alignment."
            )
        if self.repo_dir is None or not self.repo_dir.exists():
            raise RuntimeError("hunyuan3d_2 requires a bound HUNYUAN3D_DIR checkout.")
        if self.octree_resolution < 1 or self.num_inference_steps < 1:
            raise ValueError("Hunyuan3D resolution and inference steps must be positive")
        directory = (self.out_dir or Path("outputs/lifted_assets")) / anonymize_case_token(
            case.case_id
        )
        assets = {}
        has_metric_poses = bool(depth.positions_3d_by_instance)
        for entity_id in tracks.instance_ids or ["entity_0"]:
            crop = _entity_crop(case, tracks, entity_id)
            target_size = depth.sizes_3d_by_instance.get(entity_id, (0.12, 0.12, 0.12))
            pc_path = depth.pointcloud_paths_by_instance.get(entity_id)
            obs_pts = np.load(pc_path) if pc_path is not None and pc_path.is_file() else None
            asset = self._lift_crop(
                crop,
                directory,
                entity_id,
                target_size_m=target_size,
                obs_points_world=obs_pts,
            )
            traj = depth.positions_3d_by_instance.get(entity_id)
            scene_pos = (
                traj[0][1]
                if traj
                else _lift_position(case, tracks, entity_id, depth.floor_z_m, asset.size_m)
            )
            assets[entity_id] = asset.model_copy(
                update={
                    "scene_position": scene_pos,
                    "scene_quat_wxyz": (1.0, 0.0, 0.0, 0.0),
                }
            )
        return LiftedAssetBundle(
            lifter_id=self.capability.plugin_id,
            provides_scene_pose=has_metric_poses,
            assets=assets,
        )


@dataclass
class Sam3DObjectsLifter:
    """Scene-contextual 3D lifter (provides_scene_pose=True; skips heuristic pose aligner)."""

    checkpoint_dir: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="sam3d_objects",
            slot="asset_lifter",
            provides_scene_pose=True,
            provides_parts=False,
            handles_occlusion=True,
        )

    def lift(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle | None = None,
    ) -> LiftedAssetBundle:
        _ = (case, tracks, depth)
        if self.checkpoint_dir is None or not self.checkpoint_dir.exists():
            raise RuntimeError(
                "sam3d_objects requires a bound SAM 3D Objects checkpoint directory."
            )
        raise NotImplementedError("GPU SAM 3D Objects lifting executes on the cluster worker node.")


# ---------------------------------------------------------------------------
# Multi-Granularity Part Decomposers (Passthrough / PartField)
# ---------------------------------------------------------------------------


@dataclass
class PassthroughPartDecomposer:
    """Maps each lifted entity (or pre-segmented parts) directly into a PartGraph."""

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="passthrough",
            slot="part_decomposer",
            provides_parts=True,
        )

    def decompose(self, assets: LiftedAssetBundle) -> MultiGranularityPartGraph:
        parts_by_entity: dict[str, list[PartGeometryNode]] = {}
        adjacency: list[tuple[str, str]] = []
        for entity_id, rec in assets.assets.items():
            if rec.pre_segmented_part_paths:
                nodes = [
                    PartGeometryNode(
                        part_id=f"{entity_id}_{name}",
                        entity_id=entity_id,
                        label=name,
                        mesh_path=mesh_path,
                        texture_path=rec.texture_path,
                        collision_mesh_paths=rec.collision_mesh_paths,
                        mean_rgba=rec.mean_rgba,
                        primitive=rec.primitive_fallback,
                        size_m=rec.size_m,
                    )
                    for name, mesh_path in sorted(rec.pre_segmented_part_paths.items())
                ]
                parts_by_entity[entity_id] = nodes
                adjacency.extend((nodes[0].part_id, node.part_id) for node in nodes[1:])
            else:
                parts_by_entity[entity_id] = [
                    PartGeometryNode(
                        part_id=f"{entity_id}_body",
                        entity_id=entity_id,
                        label=entity_id,
                        mesh_path=rec.mesh_path,
                        texture_path=rec.texture_path,
                        collision_mesh_paths=rec.collision_mesh_paths,
                        mean_rgba=rec.mean_rgba,
                        primitive=rec.primitive_fallback,
                        size_m=rec.size_m,
                    )
                ]
        return MultiGranularityPartGraph(
            decomposer_id=self.capability.plugin_id,
            parts_by_entity=parts_by_entity,
            internal_adjacency=adjacency,
        )


@dataclass
class PartFieldDecomposer:
    """Feedforward 3D feature-field multi-granularity decomposer (NVIDIA PartField)."""

    checkpoint_path: Path | None = None

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="partfield",
            slot="part_decomposer",
            provides_parts=True,
        )

    def decompose(self, assets: LiftedAssetBundle) -> MultiGranularityPartGraph:
        _ = assets
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            raise RuntimeError("partfield requires a bound PartField checkpoint path.")
        raise NotImplementedError(
            "GPU PartField decomposition executes on the cluster worker node."
        )
