"""CPU pose fitting of canonical assets using calibrated, strictly on-ray translation.

Optional NPY maps contain metric camera-forward depth and world-frame unit normals.
Silhouette-only estimates cannot disambiguate symmetric geometry or hidden surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.models import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    LiftedAssetBundle,
    LiftedAssetRecord,
    MvoikCase,
    QuatWxyz,
    Vec3,
)
from real2sim_layered.schemas.pipeline import SlotCapabilitySpec

_IDENTITY: QuatWxyz = (1.0, 0.0, 0.0, 0.0)
_GRID = 96


class IdentityPoseTracker:
    capability = SlotCapabilitySpec(
        plugin_id="identity", slot="pose_tracker", provides_6dof_pose=False, handles_occlusion=False
    )

    def track_poses(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle,
        assets: LiftedAssetBundle,
        *,
        cutoff_frame: int | None = None,
    ) -> CameraDepthBundle:
        del case, tracks, assets, cutoff_frame
        orientations = dict(depth.orientations_3d_by_instance)
        confidences = dict(depth.pose_confidence_by_instance)
        for entity_id, positions in depth.positions_3d_by_instance.items():
            if entity_id not in orientations:
                orientations[entity_id] = [(frame, _IDENTITY) for frame, _ in positions]
                confidences[entity_id] = [(frame, 0.0) for frame, _ in positions]
        return depth.model_copy(
            update={
                "orientations_3d_by_instance": orientations,
                "pose_confidence_by_instance": confidences,
            }
        )


@dataclass(frozen=True)
class _Surface:
    points: np.ndarray
    normals: np.ndarray


def _load_surface(asset: LiftedAssetRecord | None) -> _Surface | None:
    if asset is None or asset.mesh_path is None or not asset.mesh_path.is_file():
        return None
    mesh = trimesh.load(asset.mesh_path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        return None
    areas = np.asarray(mesh.area_faces, dtype=float)
    if not np.all(np.isfinite(mesh.vertices)) or areas.sum() <= 0:
        return None
    count = 1200
    indices = np.arange(count, dtype=float) + 0.5
    face_ids = np.searchsorted(np.cumsum(areas) / areas.sum(), indices / count)
    root = np.sqrt(np.mod(indices * 0.7548776662466927, 1.0))
    fraction = np.mod(indices * 0.5698402909980532, 1.0)
    barycentric = np.column_stack((1 - root, root * (1 - fraction), root * fraction))
    points = np.einsum("ij,ijk->ik", barycentric, np.asarray(mesh.triangles)[face_ids])
    return _Surface(points, np.asarray(mesh.face_normals)[face_ids])


@dataclass(frozen=True)
class _Projection:
    origin: np.ndarray
    basis: np.ndarray
    focal: float
    shape: tuple[int, int]

    @classmethod
    def from_camera(cls, camera: CameraSpec) -> _Projection:
        origin = np.asarray(camera.position, dtype=float)
        forward = np.asarray(camera.target) - origin
        if np.linalg.norm(forward) < 1e-9:
            raise ValueError("camera position and target must differ")
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, camera.up)
        if np.linalg.norm(right) < 1e-9:
            raise ValueError("camera up must not be parallel to viewing direction")
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        scale = _GRID / max(camera.width, camera.height)
        shape = (max(1, round(camera.height * scale)), max(1, round(camera.width * scale)))
        return cls(
            origin,
            np.stack((right, -up, forward)),
            shape[0] / (2 * np.tan(np.deg2rad(camera.fov_deg) / 2)),
            shape,
        )

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        local = (points - self.origin) @ self.basis.T
        pixels = local[:, :2] * self.focal / np.maximum(local[:, 2:], 1e-8)
        pixels += np.array([self.shape[1], self.shape[0]]) / 2
        return pixels, local[:, 2]


def _load_map(path: Path | None, shape: tuple[int, int]) -> np.ndarray | None:
    if path is None or not path.is_file():
        return None
    values = np.load(path, allow_pickle=False)
    return cv2.resize(
        np.asarray(values, dtype=np.float32), shape[::-1], interpolation=cv2.INTER_NEAREST
    )


@dataclass(frozen=True)
class _Observation:
    mask: np.ndarray
    pixels: np.ndarray
    distance: np.ndarray
    depth: np.ndarray | None
    normals: np.ndarray | None
    visibility: float


def _observation(
    entity_id: str,
    frame: int,
    tracks: InstanceTrackBundle,
    depth: CameraDepthBundle,
    projection: _Projection,
) -> _Observation:
    path = tracks.mask_paths_by_instance.get(entity_id, {}).get(frame)
    image = (
        cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path is not None and path.is_file() else None
    )
    mask = np.zeros(projection.shape, dtype=np.uint8)
    if image is not None:
        mask = (
            cv2.resize(image, projection.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        ).astype(np.uint8)
    pixels = np.column_stack(np.nonzero(mask))[:, ::-1].astype(float)
    pixels = pixels[:: max(1, len(pixels) // 400)]
    visibility = 1.0
    frame_indices = tracks.frame_indices or list(range(tracks.cutoff_frame))
    values = tracks.visibility_by_instance.get(entity_id, [])
    if frame in frame_indices and frame_indices.index(frame) < len(values):
        visibility = float(np.clip(values[frame_indices.index(frame)], 0, 1))
    return _Observation(
        mask,
        pixels,
        cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5),
        _load_map(depth.depth_map_paths_by_frame.get(frame), projection.shape),
        _load_map(depth.normal_map_paths_by_frame.get(frame), projection.shape),
        visibility if len(pixels) else 0.0,
    )


@dataclass(frozen=True)
class _Fit:
    surface: _Surface
    projection: _Projection
    observation: _Observation
    center: np.ndarray

    def position(self, multiplier: float) -> np.ndarray:
        return self.projection.origin + multiplier * (self.center - self.projection.origin)

    def loss(self, rotation: Rotation, multiplier: float) -> float:
        points = rotation.apply(self.surface.points) + self.position(multiplier)
        pixels, depths = self.projection.project(points)
        height, width = self.projection.shape
        valid = (
            (depths > 1e-6)
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width - 1)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height - 1)
        )
        if valid.sum() < 10:
            return 10.0
        visible_pixels = pixels[valid]
        outside = cv2.remap(
            self.observation.distance,
            visible_pixels[:, 0].astype(np.float32),
            visible_pixels[:, 1].astype(np.float32),
            cv2.INTER_LINEAR,
        ).ravel()
        nearest = KDTree(visible_pixels).query(self.observation.pixels)[0]
        chamfer = (np.mean(outside**2) + np.mean(nearest**2)) / 100
        indices = np.rint(visible_pixels).astype(int)
        raster = np.zeros((height, width), dtype=np.uint8)
        raster[indices[:, 1], indices[:, 0]] = 1
        raster = cv2.morphologyEx(raster, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        intersection = np.count_nonzero(raster & self.observation.mask)
        union = np.count_nonzero(raster | self.observation.mask)
        silhouette = 1 - intersection / max(1, union)
        auxiliary = self._surface_loss(rotation, indices, depths[valid], valid)
        cam_fwd = self.projection.basis[2]
        prior = Rotation.from_euler("z", float(np.arctan2(-cam_fwd[0], cam_fwd[1])))
        upright_tilt = 1.0 - float(rotation.apply((0.0, 0.0, 1.0))[2])
        prior_dev = float((prior.inv() * rotation).magnitude())
        prior_reg = 0.22 * upright_tilt + 0.05 * prior_dev
        return float(chamfer + 0.25 * silhouette + auxiliary + prior_reg + 2 * (1 - np.mean(valid)))

    def _surface_loss(
        self, rotation: Rotation, indices: np.ndarray, depths: np.ndarray, valid: np.ndarray
    ) -> float:
        flat = indices[:, 1] * self.projection.shape[1] + indices[:, 0]
        order = np.argsort(depths, kind="stable")
        _, first = np.unique(flat[order], return_index=True)
        front = order[first]
        cols, rows = indices[front].T
        mask = self.observation.mask[rows, cols] > 0
        total = 0.0
        if self.observation.depth is not None:
            observed = self.observation.depth[rows, cols]
            usable = mask & np.isfinite(observed) & (observed > 0)
            if np.any(usable):
                scale = max(float(np.linalg.norm(np.ptp(self.surface.points, axis=0))), 1e-6)
                total += (
                    float(np.median(np.abs(depths[front][usable] - observed[usable]))) / scale * 3
                )
        if self.observation.normals is not None:
            observed = self.observation.normals[rows, cols]
            norms = np.linalg.norm(observed, axis=1)
            usable = mask & np.isfinite(observed).all(axis=1) & (norms > 1e-6)
            if np.any(usable):
                predicted = rotation.apply(self.surface.normals)[valid][front]
                cosine = np.sum(predicted[usable] * observed[usable], axis=1) / norms[usable]
                total += float(np.mean(1 - np.clip(cosine, -1, 1))) * 0.5
        return total

    def refine(self, initial: Rotation, angular_bound: float) -> tuple[Rotation, float, float]:
        def objective(parameters: np.ndarray) -> float:
            return self.loss(Rotation.from_rotvec(parameters[:3]) * initial, float(parameters[3]))

        result = minimize(
            objective,
            np.array([0.0, 0.0, 0.0, 1.0]),
            method="Powell",
            bounds=[(-angular_bound, angular_bound)] * 3 + [(0.8, 1.25)],
            options={"maxiter": 18, "xtol": 1e-3, "ftol": 1e-4},
        )
        initial_loss = objective(np.array([0.0, 0.0, 0.0, 1.0]))
        if result.fun >= initial_loss:
            return initial, 1.0, initial_loss
        return Rotation.from_rotvec(result.x[:3]) * initial, float(result.x[3]), float(result.fun)


def _coarse_rotations() -> Rotation:
    indices = np.arange(72, dtype=float) + 0.5
    fraction = indices / 72
    angle_a = 2 * np.pi * np.mod(indices * 0.618033988749895, 1)
    angle_b = 2 * np.pi * np.mod(indices * 0.414213562373095, 1)
    quats = np.column_stack(
        (
            np.sqrt(1 - fraction) * np.sin(angle_a),
            np.sqrt(1 - fraction) * np.cos(angle_a),
            np.sqrt(fraction) * np.sin(angle_b),
            np.sqrt(fraction) * np.cos(angle_b),
        )
    )
    return Rotation.concatenate([Rotation.create_group("O"), Rotation.from_quat(quats)])


def _smooth(rotations: list[Rotation], confidence: list[float]) -> list[QuatWxyz]:
    output: list[QuatWxyz] = []
    previous = np.array(_IDENTITY)
    for index, initial in enumerate(rotations):
        mean = initial
        neighbors = list(range(max(0, index - 1), min(len(rotations), index + 2)))
        weights = np.asarray(
            [confidence[neighbor] * (2 if neighbor == index else 1) for neighbor in neighbors]
        )
        if 0 < index < len(rotations) - 1 and weights.sum() > 0:
            weights /= weights.sum()
            for _ in range(8):
                delta = sum(
                    (
                        weight * (mean.inv() * rotations[neighbor]).as_rotvec()
                        for weight, neighbor in zip(weights, neighbors, strict=True)
                    ),
                    start=np.zeros(3),
                )
                mean = mean * Rotation.from_rotvec(delta)
                if np.linalg.norm(delta) < 1e-8:
                    break
        quat = mean.as_quat(scalar_first=True)
        if np.dot(previous, quat) < 0:
            quat = -quat
        output.append((float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])))
        previous = quat
    return output


def _bridge_occlusion(
    rotations: list[Rotation], confidence: list[float], frames: list[int]
) -> None:
    reliable = [index for index, value in enumerate(confidence) if value > 0]
    if not reliable:
        return
    for index, value in enumerate(confidence):
        if value > 0:
            continue
        insertion = int(np.searchsorted(reliable, index))
        left = reliable[max(0, insertion - 1)]
        right = reliable[min(len(reliable) - 1, insertion)]
        fraction = (
            (frames[index] - frames[left]) / (frames[right] - frames[left])
            if left != right
            else 0.0
        )
        delta = (rotations[left].inv() * rotations[right]).as_rotvec()
        rotations[index] = rotations[left] * Rotation.from_rotvec(fraction * delta)


def _track_instance(
    samples: list[tuple[int, Vec3]],
    entity_id: str,
    tracks: InstanceTrackBundle,
    depth: CameraDepthBundle,
    asset: LiftedAssetRecord | None,
    projection: _Projection,
) -> tuple[list[tuple[int, Vec3]], list[tuple[int, QuatWxyz]], list[tuple[int, float]]]:
    frames = [frame for frame, _ in samples]
    centers = np.asarray([position for _, position in samples], dtype=float)
    rays = centers - projection.origin
    lengths = np.linalg.norm(rays, axis=1)
    offset = float(asset.front_surface_offset_m) if asset else 0.0
    centers = projection.origin + rays * ((lengths + offset) / np.maximum(lengths, 1e-6))[:, None]
    rotations = [Rotation.identity() for _ in frames]
    confidence = [0.0 for _ in frames]
    surface = _load_surface(asset)
    if surface is not None:
        observations = [
            _observation(entity_id, frame, tracks, depth, projection) for frame in frames
        ]
        best = tracks.best_frame_by_instance.get(entity_id)
        anchor = (
            frames.index(best)
            if best in frames and observations[frames.index(best)].visibility >= 0.25
            else int(np.argmax([item.visibility * len(item.pixels) for item in observations]))
        )
        cam_fwd = projection.basis[2]
        prior = Rotation.from_euler("z", float(np.arctan2(-cam_fwd[0], cam_fwd[1])))
        rotations = [prior for _ in frames]
        traversal = [anchor, *range(anchor + 1, len(frames)), *range(anchor - 1, -1, -1)]
        for index in traversal:
            neighbor = index - 1 if index > anchor else index + 1
            initial = rotations[neighbor] if index != anchor else prior
            rotations[index] = initial
            observation = observations[index]
            if observation.visibility < 0.25:
                continue
            fit = _Fit(surface, projection, observation, centers[index])
            if index == anchor:
                coarse = Rotation.concatenate([prior, _coarse_rotations()])
                losses = [fit.loss(rotation, 1.0) for rotation in coarse]
                candidates = [
                    fit.refine(coarse[int(candidate)], 0.9) for candidate in np.argsort(losses)[:2]
                ]
                rotation, multiplier, loss = min(candidates, key=lambda value: value[2])
            else:
                rotation, multiplier, loss = fit.refine(initial, 0.45)
            rotations[index] = rotation
            centers[index] = fit.position(multiplier)
            confidence[index] = float(observation.visibility * np.exp(-2 * loss))
    _bridge_occlusion(rotations, confidence, frames)
    quats = _smooth(rotations, confidence)
    positions = [
        (frame, (float(center[0]), float(center[1]), float(center[2])))
        for frame, center in zip(frames, centers, strict=True)
    ]
    return (
        positions,
        list(zip(frames, quats, strict=True)),
        list(zip(frames, confidence, strict=True)),
    )


class NativeSo3PoseTracker:
    capability = SlotCapabilitySpec(
        plugin_id="native_so3", slot="pose_tracker", provides_6dof_pose=True, handles_occlusion=True
    )

    def track_poses(
        self,
        case: MvoikCase,
        tracks: InstanceTrackBundle,
        depth: CameraDepthBundle,
        assets: LiftedAssetBundle,
        *,
        cutoff_frame: int | None = None,
    ) -> CameraDepthBundle:
        limit = min(
            case.num_frames,
            tracks.cutoff_frame,
            cutoff_frame if cutoff_frame is not None else case.num_frames,
        )
        projection = _Projection.from_camera(depth.camera)
        positions = dict(depth.positions_3d_by_instance)
        orientations = dict(depth.orientations_3d_by_instance)
        confidences = dict(depth.pose_confidence_by_instance)
        for entity_id, samples in positions.items():
            visible = sorted((frame, position) for frame, position in samples if frame < limit)
            if not visible:
                continue
            fitted, quats, scores = _track_instance(
                visible, entity_id, tracks, depth, assets.assets.get(entity_id), projection
            )
            positions[entity_id] = fitted + [
                (frame, position) for frame, position in samples if frame >= limit
            ]
            orientations[entity_id] = quats + [
                (frame, quat) for frame, quat in orientations.get(entity_id, []) if frame >= limit
            ]
            confidences[entity_id] = scores + [
                (frame, score) for frame, score in confidences.get(entity_id, []) if frame >= limit
            ]
        return depth.model_copy(
            update={
                "positions_3d_by_instance": positions,
                "orientations_3d_by_instance": orientations,
                "pose_confidence_by_instance": confidences,
            }
        )
