"""Continuous SE(3) entity pose interpolation shared across simulation backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from real2sim_layered.schemas.ir import EntitySpec
from real2sim_layered.schemas.models import KeyframePose, QuatWxyz, Vec3


@dataclass(frozen=True)
class EntityPoseTrajectory:
    """Sorted, deduplicated keyframe trajectory for one scene entity."""

    entity_id: str
    keyframes: tuple[KeyframePose, ...]

    @classmethod
    def from_entity(cls, entity: EntitySpec) -> EntityPoseTrajectory:
        by_frame = {key.frame_idx: key for key in entity.keyframes}
        ordered = tuple(by_frame[idx] for idx in sorted(by_frame))
        return cls(entity_id=entity.entity_id, keyframes=ordered)

    def evaluate(self, frame_f: float) -> tuple[np.ndarray, Rotation] | None:
        return interpolate_keyframes(self.keyframes, frame_f)

    def evaluate_twist(self, frame_f: float, fps: float) -> tuple[np.ndarray, np.ndarray] | None:
        """World-frame velocity; endpoint derivatives are taken from inside the trajectory."""
        if not np.isfinite(fps) or fps <= 0 or not np.isfinite(frame_f):
            raise ValueError("fps must be positive and frame_f finite")
        if not self.keyframes:
            return None
        first, last = self.keyframes[0].frame_idx, self.keyframes[-1].frame_idx
        if len(self.keyframes) == 1 or frame_f < first or frame_f > last:
            return np.zeros(3), np.zeros(3)
        before = max(first, frame_f - 1e-4)
        after = min(last, frame_f + 1e-4)
        pose_before = self.evaluate(before)
        pose_after = self.evaluate(after)
        assert pose_before is not None
        assert pose_after is not None
        angular = (pose_after[1] * pose_before[1].inv()).as_rotvec() * fps / (after - before)
        frames = np.asarray([key.frame_idx for key in self.keyframes], dtype=float)
        positions = np.asarray([key.position for key in self.keyframes], dtype=float)
        if len(self.keyframes) >= 3:
            linear = PchipInterpolator(frames, positions, axis=0).derivative()(frame_f) * fps
        else:
            linear = (positions[1] - positions[0]) * fps / (last - first)
        return np.asarray(linear), angular


def _tangent(rotations: Rotation, frames: np.ndarray, index: int) -> np.ndarray:
    if index == 0:
        return (rotations[0].inv() * rotations[1]).as_rotvec() / (frames[1] - frames[0])
    if index == len(frames) - 1:
        return -(rotations[index].inv() * rotations[index - 1]).as_rotvec() / (
            frames[index] - frames[index - 1]
        )
    previous_span = frames[index] - frames[index - 1]
    next_span = frames[index + 1] - frames[index]
    previous = -(rotations[index].inv() * rotations[index - 1]).as_rotvec() / previous_span
    following = (rotations[index].inv() * rotations[index + 1]).as_rotvec() / next_span
    return (next_span * previous + previous_span * following) / (previous_span + next_span)


def _hermite(rotations: Rotation, frames: np.ndarray, index: int, alpha: float) -> Rotation:
    """Cubic Lie-algebra Hermite with shared body angular tangents at knots.

    The inverse right Jacobian converts the ending body tangent into a log-coordinate
    derivative. Unlike shortest-arc control-quaternion blending, it does not wrap
    large controls when keyframe intervals differ substantially.
    """
    left, right = rotations[index], rotations[index + 1]
    span = frames[index + 1] - frames[index]
    delta = (left.inv() * right).as_rotvec()
    start = span * _tangent(rotations, frames, index)
    end = span * _tangent(rotations, frames, index + 1)
    angle = float(np.linalg.norm(delta))
    coefficient = (1 - 0.5 * angle / np.tan(angle / 2)) / angle**2 if angle > 1e-5 else 1 / 12
    end = end + 0.5 * np.cross(delta, end) + coefficient * np.cross(delta, np.cross(delta, end))
    logarithm = (
        (alpha**3 - 2 * alpha**2 + alpha) * start
        + (-2 * alpha**3 + 3 * alpha**2) * delta
        + (alpha**3 - alpha**2) * end
    )
    return left * Rotation.from_rotvec(logarithm)


def interpolate_keyframes(
    ordered: tuple[KeyframePose, ...] | list[KeyframePose], frame_f: float
) -> tuple[np.ndarray, Rotation] | None:
    """Evaluate position and orientation at continuous frame index `frame_f`."""
    if not ordered:
        return None
    if len(ordered) == 1 or frame_f <= ordered[0].frame_idx:
        k0 = ordered[0]
        return np.asarray(k0.position, dtype=float), Rotation.from_quat(
            k0.quat_wxyz, scalar_first=True
        )
    if frame_f >= ordered[-1].frame_idx:
        k1 = ordered[-1]
        return np.asarray(k1.position, dtype=float), Rotation.from_quat(
            k1.quat_wxyz, scalar_first=True
        )
    frames = np.asarray([key.frame_idx for key in ordered], dtype=float)
    positions = np.asarray([key.position for key in ordered], dtype=float)
    rotations = Rotation.from_quat([key.quat_wxyz for key in ordered], scalar_first=True)
    index = int(np.searchsorted(frames, frame_f, side="right")) - 1
    alpha = (frame_f - frames[index]) / (frames[index + 1] - frames[index])
    if len(ordered) == 2:
        return (1 - alpha) * positions[0] + alpha * positions[1], Slerp(frames, rotations)(frame_f)
    position = np.asarray(PchipInterpolator(frames, positions, axis=0)(frame_f), dtype=float)
    return position, _hermite(rotations, frames, index, float(alpha))


def interpolate_entity_pose(
    entity: EntitySpec, frame_f: float
) -> tuple[np.ndarray, Rotation] | None:
    """Evaluate entity world pose (position, Rotation) at continuous frame index `frame_f`."""
    return EntityPoseTrajectory.from_entity(entity).evaluate(frame_f)


def evaluate_entity_twist(
    entity: EntitySpec, frame_f: float, fps: float
) -> tuple[np.ndarray, np.ndarray] | None:
    return EntityPoseTrajectory.from_entity(entity).evaluate_twist(frame_f, fps)


def compute_despiked_angular_velocity(quats_wxyz: list[QuatWxyz], timestamps: list[float]) -> Vec3:
    """Median world-frame geodesic velocity; fewer than two samples imply rest."""
    if len(quats_wxyz) != len(timestamps):
        raise ValueError("quaternions and timestamps must have matching lengths")
    times = np.asarray(timestamps, dtype=float)
    intervals = np.diff(times)
    if not np.all(np.isfinite(times)) or np.any(intervals <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    if len(times) < 2:
        return (0.0, 0.0, 0.0)
    rotations = Rotation.from_quat(quats_wxyz, scalar_first=True)
    velocities = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / intervals[:, None]
    median = np.median(velocities, axis=0)
    return float(median[0]), float(median[1]), float(median[2])
