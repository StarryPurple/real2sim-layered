"""CPU integration coverage for layered inference, simulation, scoring, and training."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from real2sim_layered import cli
from real2sim_layered.agent import LayeredRolloutResult, run_layered_hybrid_rollout
from real2sim_layered.eval import assemble_dual_track_report, format_dual_track_markdown
from real2sim_layered.schemas import (
    DualTrackEvalReport,
    DynamicCueSummary,
    HandoverWindow,
    InteractionGraph,
    InteractionInterval,
    LayeredMode,
    LineageKind,
    MvoikCase,
    ObjectEntity,
    ObjectRoutingDecision,
    PhysicalRegime,
    PhysicsRouterOutput,
)
from real2sim_layered.sim import (
    build_archetype_plan,
    compile_unified_topology_mjcf,
    evaluate_unified_rollout,
)
from real2sim_layered.sim._mujoco import load_mjcf_model, new_mj_data
from real2sim_layered.tools import extract_case_dynamic_cues, load_case, load_rgba_frame
from real2sim_layered.train import (
    FlowExpertConfig,
    FlowHandoverPredictor,
    FlowMatchingPhysicsExpert,
    generate_simtrans_dataset,
    train_flow_expert_steps,
)


def _write_case(root: Path) -> MvoikCase:
    case_id = "0004_brick_fall_1"
    directory = root / "with_gt" / "input" / case_id
    directory.mkdir(parents=True)
    for frame in range(9):
        image = Image.new("RGBA", (64, 48))
        draw = ImageDraw.Draw(image)
        draw.rectangle((15, 6 + frame, 35, 24 + frame), fill=(220, 90, 20, 255))
        image.save(directory / f"{frame:03}.png")
    return load_case(root, case_id)


class _BrickReleaseRouter:
    def route(
        self, case: MvoikCase, cues: DynamicCueSummary, *, max_frames: int = 8
    ) -> PhysicsRouterOutput:
        assert 4 < cues.cutoff_frame <= case.num_frames
        assert max_frames > 0
        return PhysicsRouterOutput(
            case_token="clip_0004",
            dominant_regime=PhysicalRegime.RIGID,
            ikg=InteractionGraph(
                case_id="clip_0004",
                summary="Synthetic brick release.",
                dominant_regime=PhysicalRegime.RIGID,
                objects=[ObjectEntity(object_id="brick", label="brick")],
                intervals=[
                    InteractionInterval(
                        start_frame=0,
                        end_frame=4,
                        subject_id="carrier",
                        object_id="brick",
                        action="releases",
                        regime=PhysicalRegime.RIGID,
                    )
                ],
            ),
            object_decisions=[
                ObjectRoutingDecision(
                    object_id="brick", lineage=LineageKind.RIGID_FREE, mode=LayeredMode.L3_RIGID
                )
            ],
            handover_windows=[
                HandoverWindow(
                    window_id="release", object_ids=["brick"], start_frame=3, end_frame=4
                )
            ],
        )


def test_cpu_flow_expert_supplies_a_rollout_handover(tmp_path: Path) -> None:
    samples = generate_simtrans_dataset(num_samples=6, out_dir=tmp_path / "simtrans", seed=7)
    assert len(samples) == 6
    model, losses = train_flow_expert_steps(
        samples, FlowExpertConfig(hidden_dim=32, num_layers=2), steps=5, seed=5
    )
    assert isinstance(model, FlowMatchingPhysicsExpert)
    assert next(model.parameters()).device.type == "cpu"
    assert len(losses) == 5
    assert all(math.isfinite(loss) for loss in losses)

    case = _write_case(tmp_path)
    fixture = build_archetype_plan("brick_fall")
    result = run_layered_hybrid_rollout(
        case,
        _BrickReleaseRouter(),
        cues=extract_case_dynamic_cues(case),
        base_objects=fixture.objects,
        predictor=FlowHandoverPredictor(model, num_steps=4, seed=4),
    )
    assert result.diagnostics is not None
    assert result.diagnostics.stable
    assert result.handover_proposals["release"][0].source == "flow_expert"


def test_six_archetypes_produce_dual_track_reports(tmp_path: Path) -> None:
    fixtures = [
        ("brick_fall", PhysicalRegime.RIGID, LayeredMode.L3_RIGID),
        ("cup_containment", PhysicalRegime.OCCLUDED_KINEMATIC, LayeredMode.L3_RIGID),
        ("cut_apple", PhysicalRegime.TOPOLOGICAL_SPLIT, LayeredMode.L3_RIGID),
        ("bag_detach", PhysicalRegime.RIGID, LayeredMode.L3_RIGID),
        ("press_ball", PhysicalRegime.DEFORMABLE, LayeredMode.L3_FLEX),
        ("syringe_ood", PhysicalRegime.MULTIPHYSICS_OOD, LayeredMode.L0_OOD),
    ]
    case = _write_case(tmp_path)
    reports: list[DualTrackEvalReport] = []
    for archetype, regime, mode in fixtures:
        plan = build_archetype_plan(archetype)
        model = load_mjcf_model(compile_unified_topology_mjcf(plan))
        data = new_mj_data(model)
        release_schedule = {
            constraint.release_frame: constraint.constraint_id
            for constraint in plan.constraints
            if constraint.release_frame is not None
        }
        if plan.abstained_ood:
            assert model.nbody == 1
            physics = None
        else:
            physics = evaluate_unified_rollout(
                model, data, num_steps=80, release_schedule=release_schedule
            )
            assert physics.stable, (archetype, physics.notes)
            assert physics.warning_flags == {}
            assert not any(
                data.eq_active[model.equality(name).id] for name in release_schedule.values()
            )
        report = assemble_dual_track_report(
            case.model_copy(update={"case_id": plan.case_token, "regime": regime}),
            method_tag=archetype,
            committed_modes={obj.object_id: mode for obj in plan.objects},
            physics=physics,
        )
        reports.append(DualTrackEvalReport.model_validate_json(report.model_dump_json()))

    markdown = format_dual_track_markdown(reports, rollout_only=True)
    assert len(markdown.splitlines()) == 8
    for report in reports:
        assert f"| `{report.case_id}` |" in markdown
        assert f"| `{report.method_tag}` |" in markdown
    assert "abstain=1 (L0_OOD)" in markdown


def test_v2_cli_runs_both_commands_without_importing_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _write_case(tmp_path)
    prefix_out = tmp_path / "prefix.json"
    full_out = tmp_path / "full.json"
    monkeypatch.setenv("MVOIK4D_ROOT", str(tmp_path))
    for path in case.input_frames[7:]:
        with Image.open(path) as source:
            frame = source.copy()
        ImageDraw.Draw(frame).rectangle((45, 10, 60, 28), fill=(220, 90, 20, 255))
        frame.save(path)
    script = """
import sys
from real2sim_layered.cli import main

case, prefix_out, full_out = sys.argv[1:]
main(["run-layered-v2", "--case", case, "--prefix-only", "--out", prefix_out])
main(["run-layered-v2", "--case", case, "--out", full_out])
main(["eval-dual-track", "--case", case, "--no-render"])
assert not any(
    module == "real2sim_layered.train"
    or module.startswith("real2sim_layered.train.")
    or module == "real2sim_layered.train_cli"
    for module in sys.modules
)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, case.case_id, str(prefix_out), str(full_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    (prefix,) = json.loads(prefix_out.read_text(encoding="utf-8"))
    (full,) = json.loads(full_out.read_text(encoding="utf-8"))
    assert prefix["case_id"] == full["case_id"] == case.case_id
    assert prefix["visible_frames"] == 7
    assert prefix["diagnostics"]["stable"] is True
    assert list(prefix["committed_modes"]) == ["obj_primary"]
    assert full["visible_frames"] == 9
    assert set(full["committed_modes"]) == {"obj_primary_left", "obj_primary_right"}
    assert "Track A (9/9 frames)" in result.stdout
    assert "Track B (7/9 frames)" in result.stdout
    assert "| — | — |" in result.stdout


def test_dual_track_cli_scores_synchronized_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    case = _write_case(tmp_path)
    for view in range(4):
        folder = case.eval_gt_dir / f"eval_{view}"
        folder.mkdir(parents=True)
        for frame in case.input_frames:
            (folder / frame.name).write_bytes(frame.read_bytes())
    visual_calls: list[list[int]] = []

    def render(
        result: LayeredRolloutResult, indices: list[int], views: list[str]
    ) -> dict[str, list[np.ndarray]]:
        assert result.mjcf_xml
        assert views == ["eval_0", "eval_1", "eval_2", "eval_3"]
        visual_calls.append(indices)
        frames = [load_rgba_frame(case.input_frames[index], (160, 120)) for index in indices]
        return {view: frames for view in views}

    monkeypatch.setenv("MVOIK4D_ROOT", str(tmp_path))
    monkeypatch.setattr(cli, "render_layered_rollout", render)
    cli.main(["eval-dual-track", "--case", case.case_id])
    track_a, track_b = capsys.readouterr().out.splitlines()[-2:]
    assert visual_calls == [[0, 1, 2, 3, 5, 6, 7, 8], [7, 8]]
    assert "Track A (9/9 frames)" in track_a
    assert "| 1.000 |" in track_a
    assert "Track B (7/9 frames)" in track_b
    assert "| 1.000 | 0.00 | 1.000 |" in track_b

    def unavailable(*_args: object) -> dict[str, list[np.ndarray]]:
        visual_calls.append([])
        raise RuntimeError("OpenGL context unavailable")

    monkeypatch.setattr(cli, "render_layered_rollout", unavailable)
    cli.main(["eval-dual-track", "--case", case.case_id])
    fallback = capsys.readouterr()
    assert len(visual_calls) == 3
    assert "MuJoCo rendering unavailable: OpenGL context unavailable" in fallback.err
    assert "Track A (9/9 frames)" in fallback.out
    assert "Track B (7/9 frames)" in fallback.out
    assert "| 1.000 |" not in fallback.out
