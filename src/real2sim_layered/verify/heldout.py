"""Contiguous temporal block cross-validation and moving-block bootstrap for Delta_phys."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def compute_blocked_delta_phys(
    frame_indices: Sequence[int],
    residual_kin: Sequence[float],
    residual_phys: Sequence[float],
    *,
    block_size: int = 2,
    n_boot: int = 200,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute held-out advantage delta = loss_kin - loss_phys and its 95% lower CI bound.

    Frames are sorted chronologically and resampled via a moving-block bootstrap of
    contiguous temporal blocks of length ``min(block_size, len(frame_indices))``.
    """
    n = len(frame_indices)
    if len(residual_kin) != n or len(residual_phys) != n:
        raise ValueError("frame_indices, residual_kin, and residual_phys must have equal length")
    if block_size < 1:
        raise ValueError("block_size must be at least 1")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if n == 0:
        return (0.0, 0.0)

    frames = np.asarray(frame_indices, dtype=np.int64)
    order = np.argsort(frames, kind="mergesort")
    kin = np.asarray(residual_kin, dtype=np.float64)[order]
    phys = np.asarray(residual_phys, dtype=np.float64)[order]
    deltas = kin - phys
    if not np.all(np.isfinite(deltas)):
        raise ValueError("residual_kin and residual_phys must be finite")

    mean_delta = float(np.mean(deltas))
    if n == 1:
        return (mean_delta, mean_delta)

    eff_block = min(block_size, n)
    blocks = np.lib.stride_tricks.sliding_window_view(deltas, eff_block)
    n_blocks = blocks.shape[0]
    draws_per_rep = math.ceil(n / eff_block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_blocks, size=(n_boot, draws_per_rep))
    sampled = blocks[starts].reshape(n_boot, draws_per_rep * eff_block)[:, :n]
    boot_means = np.mean(sampled, axis=1)
    lower_ci_95 = min(mean_delta, float(np.quantile(boot_means, 0.025)))
    return (mean_delta, lower_ci_95)
