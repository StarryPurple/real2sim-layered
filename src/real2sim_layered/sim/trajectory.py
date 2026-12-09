"""Continuous SE(3) entity pose interpolation shared across simulation backends."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from real2sim_layered.schemas.ir import EntitySpec
from real2sim_layered.schemas.models import KeyframePose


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
    pos: np.ndarray | None = None
    if len(ordered) >= 3:
        xs = np.asarray([float(key.frame_idx) for key in ordered], dtype=float)
        ys = np.asarray([key.position for key in ordered], dtype=float)
        pos = np.asarray(PchipInterpolator(xs, ys, axis=0)(frame_f), dtype=float)
    for left, right in pairwise(ordered):
        if left.frame_idx <= frame_f <= right.frame_idx:
            span = max(1e-9, float(right.frame_idx - left.frame_idx))
            alpha = (frame_f - left.frame_idx) / span
            if pos is None:
                pos = (1.0 - alpha) * np.asarray(left.position, dtype=float) + alpha * np.asarray(
                    right.position, dtype=float
                )
            q_left = np.asarray(left.quat_wxyz, dtype=float)
            q_right = np.asarray(right.quat_wxyz, dtype=float)
            if float(np.dot(q_left, q_right)) < 0.0:
                q_right = -q_right
            q_mix = (1.0 - alpha) * q_left + alpha * q_right
            norm = float(np.linalg.norm(q_mix))
            q_unit = q_mix / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])
            return pos, Rotation.from_quat(q_unit, scalar_first=True)
    return None


def interpolate_entity_pose(
    entity: EntitySpec, frame_f: float
) -> tuple[np.ndarray, Rotation] | None:
    """Evaluate entity world pose (position, Rotation) at continuous frame index `frame_f`."""
    return EntityPoseTrajectory.from_entity(entity).evaluate(frame_f)
