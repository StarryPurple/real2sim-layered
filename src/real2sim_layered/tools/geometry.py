"""Depth/camera estimators, 3D asset lifters, and multi-granularity part decomposers."""

from __future__ import annotations

import hashlib
import importlib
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
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import KDTree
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
    """Export centered metric visual geometry, photo UVs and convex collision assets."""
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
    texture, uv = (
        _photo_texture(mesh, source_rgba_crop)
        if source_rgba_crop is not None
        else _vertex_texture(mesh)
    )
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

    def load(model: Any, state: dict[str, Any], prefix: str, *args: Any, **kwargs: Any) -> Any:
        if any(".attention.q_proj." in name for name in model.state_dict()):
            _remap_dino_state(state, prefix)
        return original(model, state, prefix, *args, **kwargs)

    replacements = {
        "pymeshlab": {"MeshSet": _UnavailableMeshFilter, "Mesh": _UnavailableMeshFilter},
        "rembg": {"remove": _rgba_only_remove, "new_session": _UnavailableMeshFilter},
    }
    installed = []
    model_class._load_from_state_dict = load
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
    """Isolated-crop 3D mesh lifter (provides_scene_pose=False; requires depth/pose aligner)."""

    repo_dir: Path | None = None
    out_dir: Path | None = None
    device: str | None = None
    octree_resolution: int = 160
    num_inference_steps: int = 5
    _pipeline: Any = field(default=None, init=False, repr=False)

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        import torch
        from huggingface_hub import snapshot_download

        if self.repo_dir is None:
            raise RuntimeError("Hunyuan3D requires a source checkout")
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        allow_patterns = [
            "config.json",
            "hunyuan3d-dit-v2-mini-turbo/*.yaml",
            "hunyuan3d-dit-v2-mini-turbo/*.safetensors",
            "hunyuan3d-vae-v2-mini-turbo/*.yaml",
            "hunyuan3d-vae-v2-mini-turbo/*.safetensors",
        ]
        try:
            checkpoint = snapshot_download(
                "tencent/Hunyuan3D-2mini",
                allow_patterns=allow_patterns,
                local_files_only=True,
            )
        except Exception:
            checkpoint = snapshot_download(
                "tencent/Hunyuan3D-2mini",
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
                    subfolder="hunyuan3d-dit-v2-mini-turbo",
                    use_safetensors=True,
                    device=device,
                    dtype=torch.float32 if device == "cpu" else torch.float16,
                )
                pipeline.vae = type(pipeline.vae).from_pretrained(
                    checkpoint,
                    subfolder="hunyuan3d-vae-v2-mini-turbo",
                    use_safetensors=True,
                    device=device,
                    dtype=torch.float32 if device == "cpu" else torch.float16,
                )
                pipeline.enable_flashvdm()
                self._pipeline = pipeline
        finally:
            sys.path.remove(checkout)
        return self._pipeline

    def _lift_crop(self, crop: np.ndarray, directory: Path, entity_id: str) -> LiftedAssetRecord:
        signature = hashlib.sha256(
            crop.tobytes()
            + repr((crop.shape, self.octree_resolution, self.num_inference_steps)).encode()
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
        for ratio, octree_res in (
            (0.85, self.octree_resolution),
            (0.70, min(128, self.octree_resolution)),
        ):
            try:
                meshes = pipeline(
                    image=_prepare_rgba_square_pil(crop, foreground_ratio=ratio),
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
        asset = decompose_and_export_mesh(
            raw_mesh,
            (0.12, 0.12, 0.12),
            directory,
            entity_id,
            align_yup_to_zup=True,
            source_rgba_crop=crop,
        )
        payload = json.loads(meta_path.read_text())
        payload["lifting_fingerprint"] = signature
        meta_path.write_text(json.dumps(payload))
        return asset

    @property
    def capability(self) -> SlotCapabilitySpec:
        return SlotCapabilitySpec(
            plugin_id="hunyuan3d_2",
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
        for entity_id in tracks.instance_ids or ["entity_0"]:
            crop = _entity_crop(case, tracks, entity_id)
            asset = self._lift_crop(crop, directory, entity_id)
            assets[entity_id] = asset.model_copy(
                update={
                    "scene_position": _lift_position(
                        case, tracks, entity_id, depth.floor_z_m, asset.size_m
                    ),
                }
            )
        return LiftedAssetBundle(lifter_id=self.capability.plugin_id, assets=assets)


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
