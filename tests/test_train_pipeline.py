"""Real CPU PyTorch and MuJoCo tests for SimTrans, VLM RFT, and Flow Matching Expert."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import torch

from real2sim_layered import train_cli
from real2sim_layered.schemas import (
    HandoverPredictor,
    HandoverWindow,
    InteractionGraph,
    InteractionInterval,
    LayeredMode,
    LineageKind,
    ObjectEntity,
    ObjectRoutingDecision,
    PhysicalRegime,
    PhysicsRouterOutput,
    StiffnessTier,
)
from real2sim_layered.train import (
    EVENT_TEMPLATES,
    FlowExpertConfig,
    FlowHandoverPredictor,
    FlowMatchingPhysicsExpert,
    build_flow_condition,
    build_vlm_sft_record,
    compute_grpo_advantages,
    compute_validity_gated_rft_reward,
    generate_simtrans_dataset,
    load_flow_checkpoint,
    load_simtrans_manifest,
    save_flow_checkpoint,
    train_flow_expert_steps,
)


def _make_router_output(
    *,
    mode: LayeredMode = LayeredMode.L3_RIGID,
    regime: PhysicalRegime = PhysicalRegime.RIGID,
    handover_windows: list[HandoverWindow] | None = None,
) -> PhysicsRouterOutput:
    ikg = InteractionGraph(
        case_id="clip_000001",
        summary="Synthetic test clip.",
        dominant_regime=regime,
        objects=[ObjectEntity(object_id="obj_a", label="object a")],
        intervals=[
            InteractionInterval(
                start_frame=0,
                end_frame=12,
                subject_id="carrier",
                object_id="obj_a",
                action="releases",
                regime=regime,
            )
        ],
    )
    return PhysicsRouterOutput(
        case_token="clip_000001",
        dominant_regime=regime,
        ikg=ikg,
        object_decisions=[
            ObjectRoutingDecision(
                object_id="obj_a",
                lineage=LineageKind.OOD_ABSTAIN
                if mode == LayeredMode.L0_OOD
                else LineageKind.RIGID_FREE,
                mode=mode,
                stiffness_tier=StiffnessTier.STIFF,
            )
        ],
        handover_windows=handover_windows or [],
    )


def test_generate_simtrans_dataset_disjoint_splits_and_manifest(tmp_path: Path) -> None:
    samples = generate_simtrans_dataset(
        num_samples=24,
        out_dir=tmp_path / "noisy",
        seed=7,
        cue_noise_std=0.05,
    )
    clean = generate_simtrans_dataset(
        num_samples=24,
        out_dir=tmp_path / "clean",
        seed=7,
        cue_noise_std=0.0,
    )

    manifest_path = tmp_path / "noisy" / "manifest.jsonl"
    assert manifest_path.is_file()
    reloaded = load_simtrans_manifest(manifest_path)
    assert len(reloaded) == 24
    assert len(samples) == 24

    templates_seen = {s.event_template for s in samples}
    assert templates_seen == set(EVENT_TEMPLATES)

    train_samples = [s for s in samples if s.split == "train"]
    val_samples = [s for s in samples if s.split == "val"]
    assert train_samples
    assert val_samples
    assert any(s.is_ood_negative for s in samples)

    train_keys = {(s.asset_family, s.event_template, s.controller_seed) for s in train_samples}
    val_keys = {(s.asset_family, s.event_template, s.controller_seed) for s in val_samples}
    assert train_keys.isdisjoint(val_keys)
    assert {s.asset_family for s in train_samples}.isdisjoint({s.asset_family for s in val_samples})

    # Inference-quality noise should perturb cues relative to zero-noise generation.
    assert any(
        s.cues.mean_flow_mag != c.cues.mean_flow_mag for s, c in zip(samples, clean, strict=True)
    )

    for s in samples:
        assert all(math.isfinite(v) for v in s.target_handover_pos)
        assert all(math.isfinite(v) for v in s.target_handover_vel)
        assert s.target_young_modulus > 0.0
        assert s.target_damping_ratio > 0.0


def test_vlm_sft_record_is_strictly_discrete(tmp_path: Path) -> None:
    samples = generate_simtrans_dataset(num_samples=6, out_dir=tmp_path, seed=11)
    forbidden_keys = {
        "target_handover_pos",
        "target_handover_vel",
        "target_young_modulus",
        "target_damping_ratio",
    }
    for sample in samples:
        record = build_vlm_sft_record(sample)
        assert record["sample_id"] == sample.sample_id
        roles = [m["role"] for m in record["messages"]]
        assert roles == ["system", "user", "assistant"]
        assistant_obj = json.loads(record["messages"][2]["content"])
        assert forbidden_keys.isdisjoint(assistant_obj.keys())
        assert assistant_obj["is_ood_negative"] is sample.is_ood_negative
        assert "object_decisions" in assistant_obj
        for dec in assistant_obj["object_decisions"]:
            assert dec["mode"] in {m.value for m in LayeredMode}
            assert dec["stiffness_tier"] in {t.value for t in StiffnessTier}


def test_validity_gated_rft_reward_rejects_hacks_and_rewards_valid() -> None:
    rigid_pred = _make_router_output(mode=LayeredMode.L3_RIGID, regime=PhysicalRegime.RIGID)
    ood_pred = _make_router_output(mode=LayeredMode.L0_OOD, regime=PhysicalRegime.MULTIPHYSICS_OOD)

    # 1. Missing split child -> hard reject -1.0
    r_missing, info_missing = compute_validity_gated_rft_reward(
        rigid_pred,
        ground_truth_child_ids=["apple_left", "apple_right"],
        predicted_child_ids=["apple_left"],
        recon_iou=0.95,
        max_pen_norm=0.0,
        vel_jump_mps=0.0,
        solver_warnings=0,
    )
    assert r_missing == -1.0
    assert info_missing["valid"] is False
    assert any("missing_split_children" in r for r in info_missing["rejection_reasons"])

    # 2. Forced L1_CARRY through release -> hard reject -1.0
    r_carry, info_carry = compute_validity_gated_rft_reward(
        rigid_pred,
        ground_truth_child_ids=["brick"],
        predicted_child_ids=["brick"],
        recon_iou=0.95,
        max_pen_norm=0.0,
        vel_jump_mps=0.0,
        solver_warnings=0,
        forced_carry_through_release=True,
    )
    assert r_carry == -1.0
    assert "forced_carry_through_release" in info_carry["rejection_reasons"]

    # 3. Forbidden contact mute -> hard reject -1.0
    r_mute, info_mute = compute_validity_gated_rft_reward(
        rigid_pred,
        ground_truth_child_ids=["brick"],
        predicted_child_ids=["brick"],
        recon_iou=0.95,
        max_pen_norm=0.0,
        vel_jump_mps=0.0,
        solver_warnings=0,
        forbidden_contact_mute=True,
    )
    assert r_mute == -1.0
    assert "forbidden_contact_mute" in info_mute["rejection_reasons"]

    # 4. Solver warnings -> hard reject -1.0
    r_warn, info_warn = compute_validity_gated_rft_reward(
        rigid_pred,
        ground_truth_child_ids=["brick"],
        predicted_child_ids=["brick"],
        recon_iou=0.95,
        max_pen_norm=0.0,
        vel_jump_mps=0.0,
        solver_warnings=2,
    )
    assert r_warn == -1.0
    assert any("solver_warnings" in r for r in info_warn["rejection_reasons"])

    # 5. Abusing L0_OOD abstention on non-OOD scene -> hard reject -1.0
    r_false_ood, info_false_ood = compute_validity_gated_rft_reward(
        ood_pred,
        ground_truth_child_ids=["brick"],
        predicted_child_ids=["brick"],
        recon_iou=0.90,
        max_pen_norm=0.0,
        vel_jump_mps=0.0,
        solver_warnings=0,
        is_ood_truth=False,
    )
    assert r_false_ood == -1.0
    assert "false_ood_abstention" in info_false_ood["rejection_reasons"]

    # 6. Valid high-IoU low-penetration beats poor rollout
    r_good, info_good = compute_validity_gated_rft_reward(
        rigid_pred,
        ground_truth_child_ids=["brick"],
        predicted_child_ids=["brick"],
        recon_iou=0.92,
        max_pen_norm=0.02,
        vel_jump_mps=0.2,
        solver_warnings=0,
    )
    r_poor, info_poor = compute_validity_gated_rft_reward(
        rigid_pred,
        ground_truth_child_ids=["brick"],
        predicted_child_ids=["brick"],
        recon_iou=0.35,
        max_pen_norm=0.50,
        vel_jump_mps=3.0,
        solver_warnings=0,
    )
    assert info_good["valid"] is True
    assert info_poor["valid"] is True
    assert r_good > r_poor
    assert -0.95 <= r_poor <= 1.0
    assert 0.8 <= r_good <= 1.0

    # 7. Exact OOD recognition on true OOD scene gets high positive reward
    r_true_ood, info_true_ood = compute_validity_gated_rft_reward(
        ood_pred,
        ground_truth_child_ids=["ood_medium"],
        predicted_child_ids=["ood_medium"],
        recon_iou=0.0,
        max_pen_norm=0.0,
        vel_jump_mps=0.0,
        solver_warnings=0,
        is_ood_truth=True,
    )
    assert info_true_ood["valid"] is True
    assert r_true_ood > 0.9


def test_compute_grpo_advantages_normalizes_and_handles_ties() -> None:
    adv = compute_grpo_advantages([0.2, 0.5, 0.8, 1.0])
    assert isinstance(adv, list)
    assert adv.tied_group is False
    assert abs(float(np.mean(adv))) < 1e-6
    assert abs(float(np.std(adv)) - 1.0) < 1e-6

    tied = compute_grpo_advantages([0.4, 0.4, 0.4])
    assert tied == [0.0, 0.0, 0.0]
    assert tied.tied_group is True

    empty = compute_grpo_advantages([])
    assert empty == []
    assert empty.tied_group is True


def test_flow_expert_training_and_handover_predictor(tmp_path: Path) -> None:
    samples = generate_simtrans_dataset(num_samples=18, out_dir=tmp_path, seed=19)

    # Default config forward shape check
    default_cfg = FlowExpertConfig()
    default_model = FlowMatchingPhysicsExpert(default_cfg)
    cond0 = build_flow_condition(
        cues=samples[0].cues,
        mode=LayeredMode.L3_RIGID,
        stiffness_tier=StiffnessTier.STIFF,
        prior_pos=samples[0].target_handover_pos,
        prior_vel=samples[0].target_handover_vel,
        cue_dim=default_cfg.cue_dim,
    )
    x_t = torch.randn(1, default_cfg.state_dim)
    t = torch.tensor([0.5], dtype=torch.float32)
    v_out = default_model(x_t, t, cond0)
    assert v_out.shape == (1, default_cfg.state_dim)
    assert torch.isfinite(v_out).all()

    # Fast CPU training loop with router token corruption
    small_cfg = FlowExpertConfig(hidden_dim=64, num_layers=2)
    trained_model, losses = train_flow_expert_steps(
        samples,
        small_cfg,
        steps=30,
        lr=2e-3,
        token_corrupt_prob=0.15,
        batch_size=8,
        seed=5,
    )
    assert len(losses) == 30
    assert all(math.isfinite(val) for val in losses)
    assert float(np.mean(losses[-5:])) < float(np.mean(losses[:5]))

    # HandoverPredictor protocol compatibility + positive (E, zeta)
    predictor: HandoverPredictor = FlowHandoverPredictor(trained_model, num_steps=8, seed=3)
    window = HandoverWindow(
        window_id="w_test",
        object_ids=["brick", "occupant_ball"],
        carrier_id="carrier_hand",
        start_frame=6,
        end_frame=10,
        source_mode=LayeredMode.L1_CARRY,
        target_mode=LayeredMode.L3_RIGID,
    )
    proposals = predictor.predict(
        window=window,
        cues=samples[0].cues,
        prior_pos=samples[0].target_handover_pos,
        prior_vel=samples[0].target_handover_vel,
        stiffness_tier=StiffnessTier.MEDIUM,
    )
    assert len(proposals) == 2
    for prop in proposals:
        assert prop.source == "flow_expert"
        assert prop.feasible is True
        assert prop.young_modulus is not None
        assert prop.young_modulus > 0.0
        assert prop.damping_ratio is not None
        assert prop.damping_ratio > 0.0
        assert all(math.isfinite(v) for v in prop.position_m)
        assert all(math.isfinite(v) for v in prop.linear_vel_mps)
        quat_norm = math.sqrt(sum(c * c for c in prop.quat_wxyz))
        assert abs(quat_norm - 1.0) < 1e-4


def test_train_cli_end_to_end(tmp_path: Path) -> None:
    sim_dir = tmp_path / "simtrans"
    sft_path = tmp_path / "vlm_sft.jsonl"
    ckpt_path = tmp_path / "flow_expert.pt"

    train_cli.main(
        [
            "gen-simtrans",
            "--num-samples",
            "12",
            "--out-dir",
            str(sim_dir),
            "--seed",
            "3",
        ]
    )
    manifest = sim_dir / "manifest.jsonl"
    assert manifest.is_file()

    train_cli.main(
        [
            "build-sft",
            "--manifest",
            str(manifest),
            "--out",
            str(sft_path),
            "--split",
            "all",
        ]
    )
    assert sft_path.is_file()
    sft_lines = [line for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(sft_lines) == 12

    train_cli.main(
        [
            "train-flow",
            "--manifest",
            str(manifest),
            "--out-checkpoint",
            str(ckpt_path),
            "--steps",
            "5",
            "--hidden-dim",
            "32",
            "--num-layers",
            "2",
        ]
    )
    assert ckpt_path.is_file()
    ckpt = torch.load(ckpt_path, weights_only=True)
    assert len(ckpt["loss_history"]) == 5


def test_train_package_isolation() -> None:
    """Ensure train/ and train_cli.py never import eval or tools.mvoik4d."""
    root = Path(__file__).resolve().parents[1] / "src" / "real2sim_layered"
    targets = [*sorted((root / "train").glob("*.py")), root / "train_cli.py"]
    forbidden_prefixes = (
        "real2sim_layered.eval",
        "real2sim_layered.tools",
        "real2sim_layered.agent",
    )
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"Forbidden import {alias.name} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"Forbidden import {node.module} in {path}"
                )


def test_flow_checkpoint_round_trip(tmp_path: Path) -> None:
    config = FlowExpertConfig(hidden_dim=32, num_layers=2)
    model = FlowMatchingPhysicsExpert(config).eval()
    state = torch.randn(3, config.state_dim)
    time = torch.rand(3)
    cues = torch.randn(3, config.cue_dim)
    path = tmp_path / "weights" / "flow.pt"
    save_flow_checkpoint(model, config, path)
    restored, restored_config = load_flow_checkpoint(path)
    assert restored_config == config
    assert not restored.training
    torch.testing.assert_close(
        restored(state, time, cues), model(state, time, cues), rtol=0, atol=0
    )


def test_simtrans_workers_preserve_manifest(tmp_path: Path) -> None:
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    expected = generate_simtrans_dataset(12, serial, seed=8)
    assert generate_simtrans_dataset(12, parallel, seed=8, num_workers=2) == expected
    assert (parallel / "manifest.jsonl").read_bytes() == (serial / "manifest.jsonl").read_bytes()
