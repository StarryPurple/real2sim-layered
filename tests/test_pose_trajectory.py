"""Deterministic pose recovery and world-frame geodesic trajectory contracts."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import EntitySpec, PartSpec
from real2sim_layered.schemas.models import (
    CameraDepthBundle,
    CameraSpec,
    InstanceTrackBundle,
    KeyframePose,
    LiftedAssetBundle,
    LiftedAssetRecord,
    MvoikCase,
    PhysicalRegime,
    QuatWxyz,
    Vec3,
)
from real2sim_layered.schemas.pipeline import PoseTrackerProtocol
from real2sim_layered.sim.trajectory import (
    EntityPoseTrajectory,
    compute_despiked_angular_velocity,
    evaluate_entity_twist,
    interpolate_entity_pose,
    interpolate_keyframes,
)
from real2sim_layered.tools.pose_6dof import IdentityPoseTracker, NativeSo3PoseTracker


def _quat(rotation: Rotation) -> QuatWxyz:
    values = rotation.as_quat(scalar_first=True)
    return float(values[0]), float(values[1]), float(values[2]), float(values[3])


def _case(tmp_path: Path, frames: int) -> MvoikCase:
    return MvoikCase(
        case_id="synthetic",
        regime=PhysicalRegime.RIGID,
        input_dir=tmp_path,
        eval_gt_dir=tmp_path,
        input_frames=[],
        eval_views={},
        num_frames=frames,
        width=192,
        height=160,
        fps=20,
    )


def _mesh() -> trimesh.Trimesh:
    horizontal = trimesh.creation.box(extents=(1.3, 0.35, 0.35))
    vertical = trimesh.creation.box(extents=(0.35, 0.8, 0.35))
    vertical.apply_translation((-0.475, 0.575, 0))
    nub = trimesh.creation.box(extents=(0.3, 0.3, 0.45))
    nub.apply_translation((0.28, 0, 0.35))
    mesh = trimesh.util.concatenate([horizontal, vertical, nub])
    assert isinstance(mesh, trimesh.Trimesh)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    return mesh


def _render(
    mesh: trimesh.Trimesh, rotation: Rotation, position: Vec3, camera: CameraSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent perspective triangle rasterizer with metric front-depth buffering."""
    forward = np.asarray(camera.target) - np.asarray(camera.position)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, camera.up)
    right /= np.linalg.norm(right)
    basis = np.stack((right, -np.cross(right, forward), forward))
    world = rotation.apply(np.asarray(mesh.vertices)) + position
    local = (world - camera.position) @ basis.T
    focal = camera.height / (2 * np.tan(np.deg2rad(camera.fov_deg) / 2))
    pixels = local[:, :2] / local[:, 2:] * focal + (camera.width / 2, camera.height / 2)
    depth_map = np.full((camera.height, camera.width), np.inf)
    normals = np.zeros((camera.height, camera.width, 3))
    for face, normal in zip(mesh.faces, rotation.apply(np.array(mesh.face_normals)), strict=True):
        triangle = pixels[face]
        lower = np.maximum(np.floor(triangle.min(axis=0)).astype(int), 0)
        upper = np.minimum(
            np.ceil(triangle.max(axis=0)).astype(int), (camera.width - 1, camera.height - 1)
        )
        cols, rows = np.meshgrid(
            np.arange(lower[0], upper[0] + 1), np.arange(lower[1], upper[1] + 1)
        )
        matrix = np.vstack((triangle.T, np.ones(3)))
        if abs(np.linalg.det(matrix)) < 1e-8:
            continue
        bary = np.linalg.solve(matrix, np.stack((cols.ravel(), rows.ravel(), np.ones(cols.size))))
        inside = np.all(bary >= -1e-8, axis=0)
        distance = 1 / (bary.T @ (1 / local[face, 2]))
        visible = inside & (distance < depth_map[rows.ravel(), cols.ravel()])
        depth_map[rows.ravel()[visible], cols.ravel()[visible]] = distance[visible]
        normals[rows.ravel()[visible], cols.ravel()[visible]] = normal
    mask = np.isfinite(depth_map)
    depth_map[~mask] = 0
    return mask.astype(np.uint8) * 255, depth_map.astype(np.float32), normals.astype(np.float32)


def _scene(
    tmp_path: Path, angles: list[float], occluded: int | None = None
) -> tuple[MvoikCase, InstanceTrackBundle, CameraDepthBundle, LiftedAssetBundle, list[Rotation]]:
    mesh = _mesh()
    mesh_path = tmp_path / "canonical.ply"
    mesh.export(mesh_path)
    camera = CameraSpec(name="input", position=(0, -4, 2), target=(0, 0, 0), width=192, height=160)
    position: Vec3 = (0.12, 0.05, 0.08)
    rotations = [Rotation.from_euler("xyz", [25, 0, angle], degrees=True) for angle in angles]
    mask_paths: dict[int, Path] = {}
    depth_paths: dict[int, Path] = {}
    normal_paths: dict[int, Path] = {}
    for frame, rotation in enumerate(rotations):
        mask, depth_map, normals = _render(mesh, rotation, position, camera)
        if frame == occluded:
            mask[:] = 0
        mask_paths[frame] = tmp_path / f"mask_{frame}.png"
        depth_paths[frame] = tmp_path / f"depth_{frame}.npy"
        normal_paths[frame] = tmp_path / f"normal_{frame}.npy"
        assert cv2.imwrite(str(mask_paths[frame]), mask)
        np.save(depth_paths[frame], depth_map)
        np.save(normal_paths[frame], normals)
    tracks = InstanceTrackBundle(
        cutoff_frame=len(angles),
        frame_indices=list(range(len(angles))),
        instance_ids=["object"],
        mask_paths_by_instance={"object": mask_paths},
        best_frame_by_instance={"object": len(angles) // 2},
        visibility_by_instance={
            "object": [0.1 if frame == occluded else 1 for frame in range(len(angles))]
        },
    )
    depth = CameraDepthBundle(
        estimator_id="synthetic",
        camera=camera,
        positions_3d_by_instance={"object": [(frame, position) for frame in range(len(angles))]},
        depth_map_paths_by_frame=depth_paths,
        normal_map_paths_by_frame=normal_paths,
    )
    assets = LiftedAssetBundle(
        lifter_id="synthetic",
        assets={"object": LiftedAssetRecord(entity_id="object", mesh_path=mesh_path)},
    )
    return _case(tmp_path, len(angles)), tracks, depth, assets, rotations


def test_native_registration_and_ray_consistency(tmp_path: Path) -> None:
    case, tracks, depth, assets, expected = _scene(tmp_path, [45])
    plugin: PoseTrackerProtocol = NativeSo3PoseTracker()
    result = plugin.track_poses(case, tracks, depth, assets)
    actual = Rotation.from_quat(
        result.orientations_3d_by_instance["object"][0][1], scalar_first=True
    )
    error = np.rad2deg((actual * expected[0].inv()).magnitude())
    assert error < 15, error
    origin = np.asarray(depth.camera.position)
    before = np.asarray(depth.positions_3d_by_instance["object"][0][1]) - origin
    after = np.asarray(result.positions_3d_by_instance["object"][0][1]) - origin
    assert np.linalg.norm(np.cross(before, after)) < 1e-6
    assert plugin.capability.provides_6dof_pose


def test_native_bidirectional_tracking_and_occlusion(tmp_path: Path) -> None:
    case, tracks, depth, assets, expected = _scene(tmp_path, [35, 40, 45, 50, 55], occluded=1)
    result = NativeSo3PoseTracker().track_poses(case, tracks, depth, assets)
    quats = np.asarray([quat for _, quat in result.orientations_3d_by_instance["object"]])
    actual = Rotation.from_quat(quats, scalar_first=True)
    errors = np.rad2deg((actual * Rotation.concatenate(expected).inv()).magnitude())
    assert np.max(errors) < 15, errors
    assert np.all(np.sum(quats[:-1] * quats[1:], axis=1) >= 0)
    assert np.allclose(np.linalg.norm(quats, axis=1), 1)
    confidence = dict(result.pose_confidence_by_instance["object"])
    assert confidence[1] <= 0.25
    assert min(confidence[0], confidence[2], confidence[3], confidence[4]) > confidence[1]
    assert np.rad2deg((actual[-1] * actual[0].inv()).magnitude()) > 10
    origin = np.asarray(depth.camera.position)
    for (_, before), (_, after) in zip(
        depth.positions_3d_by_instance["object"],
        result.positions_3d_by_instance["object"],
        strict=True,
    ):
        assert (
            np.linalg.norm(np.cross(np.asarray(before) - origin, np.asarray(after) - origin)) < 1e-6
        )


def test_front_offset_and_missing_mesh(tmp_path: Path) -> None:
    depth = CameraDepthBundle(
        estimator_id="synthetic", positions_3d_by_instance={"object": [(0, (0.2, 0.3, -0.2))]}
    )
    assets = LiftedAssetBundle(
        lifter_id="test",
        assets={
            "object": LiftedAssetRecord(
                entity_id="object", front_surface_offset_m=0.15, mesh_path=tmp_path / "missing.ply"
            )
        },
    )
    result = NativeSo3PoseTracker().track_poses(
        _case(tmp_path, 1), InstanceTrackBundle(cutoff_frame=1), depth, assets
    )
    origin = np.asarray(depth.camera.position)
    before = np.asarray(depth.positions_3d_by_instance["object"][0][1]) - origin
    after = np.asarray(result.positions_3d_by_instance["object"][0][1]) - origin
    assert np.linalg.norm(after) - np.linalg.norm(before) == pytest.approx(0.15)
    assert np.linalg.norm(np.cross(after, before)) < 1e-12
    assert result.orientations_3d_by_instance["object"] == [(0, (1, 0, 0, 0))]
    assert result.pose_confidence_by_instance["object"] == [(0, 0)]


def test_identity_protocol_preserves_input(tmp_path: Path) -> None:
    depth = CameraDepthBundle(
        estimator_id="test",
        positions_3d_by_instance={"new": [(0, (1, 2, 3))], "old": [(0, (0, 0, 0))]},
        orientations_3d_by_instance={"old": [(0, _quat(Rotation.from_rotvec([0.1, 0.2, 0.3])))]},
        pose_confidence_by_instance={"old": [(0, 0.8)]},
    )
    frozen = depth.model_dump_json()
    plugin: PoseTrackerProtocol = IdentityPoseTracker()
    result = plugin.track_poses(
        _case(tmp_path, 1),
        InstanceTrackBundle(cutoff_frame=1),
        depth,
        LiftedAssetBundle(lifter_id="test"),
    )
    assert depth.model_dump_json() == frozen
    assert result.positions_3d_by_instance == depth.positions_3d_by_instance
    assert result.orientations_3d_by_instance["old"] == depth.orientations_3d_by_instance["old"]
    assert result.pose_confidence_by_instance["old"] == [(0, 0.8)]
    assert result.orientations_3d_by_instance["new"] == [(0, (1, 0, 0, 0))]
    assert result.pose_confidence_by_instance["new"] == [(0, 0)]
    assert not plugin.capability.provides_6dof_pose


@pytest.mark.parametrize("count", [2, 3, 5])
@pytest.mark.parametrize("degrees", [90, 180])
def test_geodesic_midpoints_keyframes_and_antipodes(count: int, degrees: float) -> None:
    keys = [
        KeyframePose(
            frame_idx=index * 10,
            position=(index, 2 * index, 0),
            quat_wxyz=_quat(Rotation.from_euler("z", index * degrees / (count - 1), degrees=True)),
        )
        for index in range(count)
    ]
    keys[1] = keys[1].model_copy(update={"quat_wxyz": tuple(-value for value in keys[1].quat_wxyz)})
    for key in keys:
        pose = interpolate_keyframes(keys, key.frame_idx)
        assert pose is not None
        assert np.allclose(pose[0], key.position, atol=1e-12)
        assert (
            pose[1] * Rotation.from_quat(key.quat_wxyz, scalar_first=True).inv()
        ).magnitude() < 1e-6
    for fraction in [0.25, 0.5, 0.75]:
        pose = interpolate_keyframes(keys, fraction * keys[-1].frame_idx)
        assert pose is not None
        assert (
            pose[1] * Rotation.from_euler("z", fraction * degrees, degrees=True).inv()
        ).magnitude() < 1e-8


def test_twist_nonuniform_frames_and_world_axes() -> None:
    omega = np.asarray([0.2, -0.3, 0.7])
    velocity = np.asarray([0.1, 0.4, -0.2])
    initial = Rotation.from_euler("xyz", [20, -30, 10], degrees=True)
    fps = 20.0
    keys = tuple(
        KeyframePose(
            frame_idx=frame,
            position=tuple(velocity * frame / fps),
            quat_wxyz=_quat(Rotation.from_rotvec(omega * frame / fps) * initial),
        )
        for frame in [0, 4, 17, 30]
    )
    entity = EntitySpec(
        entity_id="test",
        label="test",
        parts=[PartSpec(part_id="part", label="part")],
        keyframes=list(keys),
    )
    trajectory = EntityPoseTrajectory.from_entity(entity)
    for frame in [0, 1, 4, 12, 17, 29, 30]:
        twist = trajectory.evaluate_twist(frame, fps)
        direct = evaluate_entity_twist(entity, frame, fps)
        assert twist is not None
        assert direct is not None
        assert np.allclose(twist[0], velocity, atol=1e-8)
        assert np.allclose(twist[1], omega, atol=1e-3)
        assert np.allclose(twist, direct)
    assert interpolate_entity_pose(entity, 4) is not None
    outside = trajectory.evaluate_twist(-1, fps)
    assert outside is not None
    assert np.allclose(outside, 0)


def test_c1_rotation_and_monotone_position() -> None:
    keys = tuple(
        KeyframePose(
            frame_idx=frame,
            position=(position, 0, 0),
            quat_wxyz=_quat(Rotation.from_rotvec(rotvec)),
        )
        for frame, position, rotvec in [
            (0, 0, [0, 0, 0]),
            (3, 1, [0.2, 0.3, 0]),
            (11, 1, [-0.1, 0.5, 0.3]),
            (20, 2, [0.4, 0.7, 0.5]),
        ]
    )
    trajectory = EntityPoseTrajectory("test", keys)
    for frame in [3, 11]:
        left = trajectory.evaluate_twist(frame - 1e-3, 20)
        right = trajectory.evaluate_twist(frame + 1e-3, 20)
        assert left is not None
        assert right is not None
        assert np.linalg.norm(left[1] - right[1]) < 0.01
    positions = []
    for frame in np.linspace(0, 20, 101):
        pose = trajectory.evaluate(float(frame))
        assert pose is not None
        positions.append(pose[0][0])
    assert np.min(np.diff(positions)) >= -1e-12


def test_despiked_world_angular_velocity() -> None:
    omega = np.array([0.3, -0.1, 0.5])
    times = [0.0, 0.1, 0.22, 0.3, 0.45, 0.52, 0.6, 0.8, 1.0]
    initial = Rotation.from_euler("xyz", [30, 20, 10], degrees=True)
    quats = [_quat(Rotation.from_rotvec(omega * stamp) * initial) for stamp in times]
    quats[4] = _quat(Rotation.from_euler("xyz", [150, 20, -90], degrees=True))
    assert np.allclose(compute_despiked_angular_velocity(quats, times), omega, atol=1e-10)
    assert compute_despiked_angular_velocity([], []) == (0, 0, 0)
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_despiked_angular_velocity(quats[:2], [0, 0])
    with pytest.raises(ValueError, match="matching lengths"):
        compute_despiked_angular_velocity(quats, [])


def test_empty_singleton_and_duplicate_frames() -> None:
    assert interpolate_keyframes([], 0) is None
    assert EntityPoseTrajectory("empty", ()).evaluate_twist(0, 20) is None
    entity = EntitySpec(
        entity_id="test",
        label="test",
        parts=[PartSpec(part_id="part", label="part")],
        keyframes=[
            KeyframePose(frame_idx=1, position=(0, 0, 0)),
            KeyframePose(frame_idx=1, position=(1, 2, 3)),
        ],
    )
    trajectory = EntityPoseTrajectory.from_entity(entity)
    pose = trajectory.evaluate(100)
    assert pose is not None
    assert np.allclose(pose[0], [1, 2, 3])
    twist = trajectory.evaluate_twist(1, 20)
    assert twist is not None
    assert np.allclose(twist, 0)
    with pytest.raises(ValueError, match="fps"):
        trajectory.evaluate_twist(1, 0)


def test_native_occluded_best_frame_and_optional_maps(tmp_path: Path) -> None:
    case, tracks, depth, assets, expected = _scene(tmp_path, [40, 45, 50], occluded=1)
    result = NativeSo3PoseTracker().track_poses(case, tracks, depth, assets)
    actual = Rotation.from_quat(
        [quat for _, quat in result.orientations_3d_by_instance["object"]], scalar_first=True
    )
    assert np.max(np.rad2deg((actual * Rotation.concatenate(expected).inv()).magnitude())) < 15
    assert dict(result.pose_confidence_by_instance["object"])[1] == 0
    depth = depth.model_copy(
        update={"depth_map_paths_by_frame": {}, "normal_map_paths_by_frame": {}}
    )
    result = NativeSo3PoseTracker().track_poses(case, tracks, depth, assets)
    assert all(np.isfinite(quat).all() for _, quat in result.orientations_3d_by_instance["object"])
    assert dict(result.pose_confidence_by_instance["object"])[1] == 0


def test_native_cutoff_isolates_tail_and_preserves_input(tmp_path: Path) -> None:
    case, tracks, depth, assets, _ = _scene(tmp_path, [35, 40, 45])
    original = depth.model_dump_json()
    plugin = NativeSo3PoseTracker()
    result = plugin.track_poses(case, tracks, depth, assets, cutoff_frame=2)
    assert depth.model_dump_json() == original
    corrupt = tmp_path / "corrupt.npy"
    corrupt.write_bytes(b"not a numpy map")
    poisoned = depth.model_copy(
        update={
            "depth_map_paths_by_frame": {**depth.depth_map_paths_by_frame, 2: corrupt},
            "normal_map_paths_by_frame": {**depth.normal_map_paths_by_frame, 2: corrupt},
            "positions_3d_by_instance": {
                "object": [*depth.positions_3d_by_instance["object"][:2], (2, (100, -200, 300))]
            },
        }
    )
    second = plugin.track_poses(case, tracks, poisoned, assets, cutoff_frame=2)
    assert (
        second.positions_3d_by_instance["object"][:2]
        == result.positions_3d_by_instance["object"][:2]
    )
    assert second.orientations_3d_by_instance == result.orientations_3d_by_instance
    assert second.pose_confidence_by_instance == result.pose_confidence_by_instance
    assert second.positions_3d_by_instance["object"][2] == (2, (100, -200, 300))


def test_two_keyframe_world_twist() -> None:
    initial = Rotation.from_euler("x", 40, degrees=True)
    omega = np.array([0.2, 0.4, -0.3])
    trajectory = EntityPoseTrajectory(
        "test",
        (
            KeyframePose(frame_idx=5, position=(0, 1, 2), quat_wxyz=_quat(initial)),
            KeyframePose(
                frame_idx=25,
                position=(1, 3, 5),
                quat_wxyz=_quat(Rotation.from_rotvec(omega) * initial),
            ),
        ),
    )
    for frame in [5, 7, 15, 25]:
        twist = trajectory.evaluate_twist(frame, 20)
        assert twist is not None
        assert np.allclose(twist[0], [1, 2, 3], atol=1e-10)
        assert np.allclose(twist[1], omega, atol=1e-8)


def test_c1_large_nonuniform_rotation_controls() -> None:
    keys = tuple(
        KeyframePose(
            frame_idx=frame,
            position=(0, 0, 0),
            quat_wxyz=_quat(Rotation.from_euler("z", angle, degrees=True)),
        )
        for frame, angle in [(0, 0), (1, 100), (100, 110)]
    )
    trajectory = EntityPoseTrajectory("irregular", keys)
    left = trajectory.evaluate_twist(0.999, 1)
    right = trajectory.evaluate_twist(1.001, 1)
    assert left is not None
    assert right is not None
    assert np.linalg.norm(left[1] - right[1]) < 1e-3
