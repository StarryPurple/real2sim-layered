"""Property tests for calibrated-ray handover consistency and monotonic recheck."""

from __future__ import annotations

import numpy as np

from real2sim_layered.agent.handover import bridge_handover_window
from real2sim_layered.schemas import HandoverWindow, ObservabilityKind


def test_calibrated_ray_invariant_and_multi_entity_anchors() -> None:
    window = HandoverWindow(
        window_id="w_multi",
        entity_ids=["e0", "e1"],
        start_frame=4,
        end_frame=8,
        observability=ObservabilityKind.FULLY_VISIBLE,
    )
    cam = (0.0, -1.2, 0.8)
    anchors = {"e0": (0.2, 0.0, 0.15), "e1": (-0.35, 0.1, 0.25)}
    states = bridge_handover_window(
        window,
        camera_pos=cam,
        anchor_pos=anchors,
        pre_release_positions=[(0.0, 0.0, 0.15), (0.1, 0.0, 0.15), (0.2, 0.0, 0.15)],
        timestamps=[0.0, 0.05, 0.10],
        score_fn=lambda _pos: (0.8, 0.9, True),
    )
    assert len(states) == 4
    by_eid: dict[str, list[tuple[float, float, float]]] = {"e0": [], "e1": []}
    for st in states:
        by_eid[st.entity_id].append(st.position_m)
        c = np.asarray(cam, dtype=float)
        a = np.asarray(anchors[st.entity_id], dtype=float)
        p = np.asarray(st.position_m, dtype=float)
        ray = a - c
        ray_hat = ray / np.linalg.norm(ray)
        cross_err = float(np.linalg.norm(np.cross(p - c, ray_hat)))
        assert cross_err < 1e-9
    # Distinct entities must NOT copy e0's anchor positions.
    assert not np.allclose(by_eid["e0"][0], by_eid["e1"][0])


def test_uncalibrated_handover_retains_anchor_depth() -> None:
    window = HandoverWindow(
        window_id="w_uncal",
        entity_ids=["e0"],
        start_frame=2,
        end_frame=5,
        observability=ObservabilityKind.CONTACT_OCCLUDED,
    )
    anchor = (0.12, -0.05, 0.18)
    states = bridge_handover_window(
        window,
        camera_pos=anchor,
        anchor_pos=anchor,
        pre_release_positions=[anchor, anchor],
        timestamps=[0.0, 0.04],
        score_fn=lambda _pos: (0.5, 0.7, True),
    )
    assert len(states) == 2
    for st in states:
        assert np.allclose(st.position_m, anchor, atol=1e-12)
