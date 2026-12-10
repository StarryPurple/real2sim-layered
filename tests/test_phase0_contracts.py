"""Phase 0 contract freeze tests: engine-agnostic schemas, protocol methods, and module split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from real2sim_layered.schemas import (
    IR_SCHEMA_VERSION,
    RUNTIME_CONTRACT_VERSION,
    AdvanceResult,
    AttachmentRegionSpec,
    BackendArtifact,
    ConstitutiveKind,
    DistanceQuery,
    DistanceStatus,
    EntitySpec,
    EvaluationBundle,
    EvaluationReport,
    FactorizedSceneIR,
    Geometry3DMetrics,
    InterfaceKind,
    KeyframePose,
    MechanicalDomainKind,
    MechanicalDomainSpec,
    ObservationScope,
    PartSpec,
    PhysicalRegime,
    PhysicsSessionProtocol,
    PipelineProfile,
    ReasonerProfile,
    RenderPassBundle,
    SceneEventKind,
    SceneEventSpec,
    TimeInterval,
    axes_taxonomy_digest,
)
from real2sim_layered.sim.backends import MuJoCoBackend
from real2sim_layered.sim.trajectory import EntityPoseTrajectory, interpolate_entity_pose


def _rigid_entity(entity_id: str, pos: tuple[float, float, float]) -> EntitySpec:
    return EntitySpec(
        entity_id=entity_id,
        label=entity_id,
        parts=[
            PartSpec(
                part_id=f"{entity_id}_part",
                label=entity_id,
                constitutive=ConstitutiveKind.RIGID,
                interface=InterfaceKind.CONVEX_HULL,
                size_m=(0.1, 0.1, 0.1),
                mechanical_domain=MechanicalDomainSpec(
                    domain_kind=MechanicalDomainKind.SOLID,
                    thickness_m=0.01,
                    young_modulus_pa=1.0e5,
                    poisson_ratio=0.3,
                ),
                attachments=[
                    AttachmentRegionSpec(
                        anchor_local_m=(0.0, 0.0, -0.05),
                        radius_m=0.02,
                        target_part_id=f"{entity_id}_part",
                    )
                ],
            )
        ],
        keyframes=[
            KeyframePose(frame_idx=0, position=pos, quat_wxyz=(1.0, 0.0, 0.0, 0.0)),
            KeyframePose(
                frame_idx=10,
                position=(pos[0] + 0.2, pos[1], pos[2]),
                quat_wxyz=(0.70710678, 0.0, 0.0, 0.70710678),
            ),
        ],
    )


def test_schema_versions_and_taxonomy_digest_preserved() -> None:
    assert IR_SCHEMA_VERSION == 1
    assert RUNTIME_CONTRACT_VERSION == 2
    assert len(axes_taxonomy_digest()) == 64


def test_engine_agnostic_schema_models_roundtrip(tmp_path: Path) -> None:
    scope = ObservationScope(
        case_token="tok_0005",
        visible_frame_paths=[tmp_path / "00000.png"],
        visible_frame_count=10,
        fps=30.0,
        prefix_sha256="a" * 64,
        width=640,
        height=480,
    )
    eval_bundle = EvaluationBundle(
        case_id="0005_brick_fall_2",
        regime=PhysicalRegime.RIGID,
        gt_ply_frames=[tmp_path / "00000.ply"],
    )
    geom_metrics = Geometry3DMetrics(
        chamfer_l2_norm=0.04,
        fscore_5pct=0.82,
        fscore_10pct=0.96,
        num_frames=12,
    )
    report = EvaluationReport(
        case_id="0005_brick_fall_2",
        regime=PhysicalRegime.RIGID,
        method_tag="layered",
        backend_id="mujoco",
        eval_camera_mode="frame0_aligned",
        eval_frame0_align_iou=0.71,
        eval_dynamic_iou=0.58,
        input_view_ssim=0.88,
        input_view_lpips=0.12,
        recon_masked_ssim=0.83,
        recon_masked_lpips=0.17,
        geometry_3d=geom_metrics,
    )
    ir = FactorizedSceneIR(
        case_token="tok_0005",
        num_frames=12,
        entities=[_rigid_entity("brick", (0.0, 0.0, 0.1))],
        events=[
            SceneEventSpec(
                event_id="evt_release",
                kind=SceneEventKind.GRASP_RELEASE,
                time_s=0.4,
                entity_ids=["brick"],
                evidence_frame=4,
            )
        ],
    )
    profile = PipelineProfile(
        profile_name="test",
        mask_tracker="sam2",
        asset_lifter="sam3d",
        part_decomposer="identity",
        reasoner=ReasonerProfile(plugin_id="vlm"),
        physics_backend="mujoco",
        visual_renderer="mujoco_offscreen",
    )
    passes = RenderPassBundle(
        foreground_rgba={"input": [np.zeros((4, 4, 4), dtype=np.float32)]},
        shadow_transmittance={"input": [np.ones((4, 4), dtype=np.float32)]},
    )
    interval = TimeInterval(start_s=0.0, end_s=0.5)

    assert scope.visible_frame_count == 10
    assert eval_bundle.gt_ply_frames == [tmp_path / "00000.ply"]
    assert report.geometry_3d is not None
    assert report.geometry_3d.fscore_10pct == pytest.approx(0.96)
    assert profile.pose_tracker == "identity"
    assert len(ir.events) == 1
    assert passes.shadow_transmittance["input"][0].shape == (4, 4)
    assert interval.end_s == pytest.approx(0.5)
    assert FactorizedSceneIR.model_validate_json(ir.model_dump_json()) == ir


def test_extracted_trajectory_interpolation() -> None:
    entity = _rigid_entity("cube", (0.0, 0.0, 0.2))
    traj = EntityPoseTrajectory.from_entity(entity)
    pose = traj.evaluate(5.0)
    direct = interpolate_entity_pose(entity, 5.0)
    assert pose is not None
    assert direct is not None
    assert np.allclose(pose[0], np.array([0.1, 0.0, 0.2]))
    assert np.allclose(pose[0], direct[0])


def test_mujoco_session_phase0_protocol_methods() -> None:
    backend = MuJoCoBackend()
    ir = FactorizedSceneIR(
        case_token="phase0_probe",
        num_frames=12,
        fps=10.0,
        entities=[
            _rigid_entity("box_a", (0.0, 0.0, 0.2)),
            _rigid_entity("box_b", (0.3, 0.0, 0.2)),
        ],
    )
    session: PhysicsSessionProtocol = backend.compile(ir)
    assert session.time_s == pytest.approx(0.0)

    adv: AdvanceResult = session.advance_to(0.02)
    assert adv.steps_taken == 10
    assert adv.stable
    assert session.time_s == pytest.approx(0.02, abs=1e-6)

    exact = session.probe_distance(DistanceQuery(part_a="box_a_part", part_b="box_b_part"))
    assert exact.status == DistanceStatus.EXACT
    assert exact.distance_m is not None
    assert exact.distance_m == pytest.approx(0.2, abs=1e-2)

    missing = session.probe_distance(DistanceQuery(part_a="box_a_part", part_b="missing_part"))
    assert missing.status == DistanceStatus.UNSUPPORTED
    assert missing.distance_m is None

    artifacts = session.export_artifacts()
    assert len(artifacts) == 1
    assert isinstance(artifacts[0], BackendArtifact)
    assert artifacts[0].name == "scene.mjcf.xml"
    assert "<mujoco" in artifacts[0].content


def test_wave0_contracts_backwards_compatible_defaults_and_cavity_key() -> None:
    import trimesh

    from real2sim_layered.schemas import (
        CameraDepthBundle,
        CandidateTrackEvidence,
        CavityApproxPolicy,
        CommittedRecheckResult,
        EntityLocalDiagnostics,
        HollowShellSpec,
        InstanceProvenance,
        InstanceTrackBundle,
        LiftedAssetRecord,
        PhysicsDiagnostics,
        StageCacheManifest,
        SupportEvidence,
        SupportState,
    )
    from real2sim_layered.sim.cavity import (
        carve_container_mesh_walls_bounded,
        cavity_cache_key,
    )

    # Legacy v2 manifests without new optional fields must parse with safe UNKNOWN defaults.
    tracks = InstanceTrackBundle.model_validate({"cutoff_frame": 10, "instance_ids": ["entity_0"]})
    assert tracks.provenance_by_instance == {}
    assert tracks.unconfirmed_candidates == []

    depth = CameraDepthBundle.model_validate({"estimator_id": "moge2_metric"})
    assert depth.support_evidence_by_instance == {}

    asset = LiftedAssetRecord.model_validate({"entity_id": "entity_0"})
    assert asset.raw_mesh_path is None
    assert asset.raw_generation_sha256 is None

    ent = _rigid_entity("entity_0", (0.0, 0.0, 0.2))
    assert ent.support_state == SupportState.UNKNOWN

    local_diag = EntityLocalDiagnostics()
    assert local_diag.pos_err_norm is None
    assert local_diag.observed_samples == 0
    assert local_diag.support_state == SupportState.UNKNOWN

    diag = PhysicsDiagnostics.model_validate(
        {"backend_id": "mujoco", "num_steps": 5, "stable": True}
    )
    assert diag.execution_stage == "candidate_rollout"
    assert diag.fatal_error is False
    assert diag.per_entity_diagnostics == {}

    cand = CandidateTrackEvidence(
        candidate_id="cand_0",
        provenance=InstanceProvenance.RESIDUAL_CANDIDATE,
        confirmed=False,
    )
    assert not cand.confirmed

    sup = SupportEvidence(state=SupportState.OBSERVED, source="tabletop_plane", confidence=0.9)
    assert sup.state == SupportState.OBSERVED

    stage_manifest = StageCacheManifest(
        stage="raw_generation",
        input_digest="abc123",
        algo_version="hy3d2_v1",
        upstream_digests={"tracks": "t0"},
        artifacts={"entity_0": "entity_0_raw.glb"},
    )
    assert stage_manifest.stage == "raw_generation"

    recheck = CommittedRecheckResult(
        ir=FactorizedSceneIR(case_token="t", num_frames=4, fps=10.0, entities=[ent]),
        committed_modes={},
    )
    assert recheck.consistent

    box = trimesh.creation.box(extents=(0.10, 0.10, 0.12))
    spec = HollowShellSpec(
        container_part_id="cup",
        outer_half_extents_m=(0.055, 0.055, 0.065),
        wall_thickness_m=0.008,
        open_face="-z",
    )
    policy = CavityApproxPolicy()
    k1 = cavity_cache_key(box, spec, policy)
    k2 = cavity_cache_key(box, spec, policy)
    assert k1 == k2
    carved = carve_container_mesh_walls_bounded(box, spec, policy=policy)
    assert carved.report.cache_key == k1
    assert len(carved.walls) == len(carved.mass_fractions)
    if carved.mass_fractions:
        assert sum(carved.mass_fractions) == pytest.approx(1.0, abs=1e-6)
