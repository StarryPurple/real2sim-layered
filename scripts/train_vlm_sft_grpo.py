"""Train a discrete Real2Sim router with LoRA SFT and MuJoCo-verified GRPO."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from importlib import import_module
from itertools import cycle, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn

from real2sim_layered.agent.topology import compile_router_output_to_plan
from real2sim_layered.schemas import (
    ConstraintKind,
    HandoverWindow,
    InteractionGraph,
    InteractionInterval,
    KeyframePose,
    LayeredMode,
    LineageKind,
    ObjectEntity,
    ObjectRoutingDecision,
    PhysicalRegime,
    PhysicsRouterOutput,
    SceneObjectSpec,
    UnifiedPhysicsDiagnostics,
)
from real2sim_layered.sim import compile_unified_topology_mjcf, evaluate_unified_rollout
from real2sim_layered.sim._mujoco import (
    body_name_id,
    build_weld_schedule,
    flex_name_id,
    load_mjcf_model,
    new_mj_data,
)
from real2sim_layered.train import (
    SimTransSample,
    build_vlm_sft_record,
    compute_grpo_advantages,
    compute_validity_gated_rft_reward,
    generate_simtrans_dataset,
    load_simtrans_manifest,
)


class _DiscreteWindow(HandoverWindow):
    model_config = ConfigDict(extra="forbid")

    # Only fields exported in SFT are accepted from a candidate.
    @classmethod
    def allowed_fields(cls) -> set[str]:
        return {
            "window_id",
            "object_ids",
            "carrier_id",
            "start_frame",
            "end_frame",
            "source_mode",
            "target_mode",
        }


class _Decision(ObjectRoutingDecision):
    model_config = ConfigDict(extra="forbid")


class _Route(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_token: str
    dominant_regime: PhysicalRegime
    is_ood_negative: bool = False
    object_decisions: list[_Decision]
    handover_windows: list[dict[str, Any]]

    def compile_input(self, ikg: InteractionGraph, sample: SimTransSample) -> PhysicsRouterOutput:
        if self.case_token != ikg.case_id:
            raise ValueError("Candidate clip token differs from the prompt")
        expected_ids = set(sample.target_modes)
        if sorted(d.object_id for d in self.object_decisions) != sorted(expected_ids):
            raise ValueError("Candidate must route every observed object exactly once")
        windows = []
        for raw in self.handover_windows:
            if raw.keys() - _DiscreteWindow.allowed_fields():
                raise ValueError("Candidate sets simulator-only window fields")
            window = _DiscreteWindow.model_validate(raw)
            if window.end_frame >= sample.num_frames or set(window.object_ids) - expected_ids:
                raise ValueError("Candidate window is outside the source clip or object inventory")
            if window.carrier_id is not None and window.carrier_id not in expected_ids:
                raise ValueError("Candidate window references an unknown carrier")
            windows.append(window)
        for d in self.object_decisions:
            linked = {d.carrier_id, d.container_id} - {None}
            if linked - (expected_ids - {d.object_id}):
                raise ValueError("Candidate links must reference another observed object")
            if (d.mode == LayeredMode.L0_OOD) != (d.lineage == LineageKind.OOD_ABSTAIN):
                raise ValueError("Candidate OOD mode and lineage must agree")
        return PhysicsRouterOutput(
            case_token=self.case_token,
            dominant_regime=self.dominant_regime,
            ikg=ikg,
            object_decisions=[*self.object_decisions],
            handover_windows=windows,
        )


@dataclass(frozen=True)
class _Simulation:
    positions: dict[str, np.ndarray]
    physics: UnifiedPhysicsDiagnostics | None
    carries_at_release: bool


def _verification_scene(sample: SimTransSample) -> list[SceneObjectSpec]:
    rng = np.random.default_rng(sample.controller_seed)
    return [
        SceneObjectSpec(
            object_id=object_id,
            label=object_id,
            primitive="sphere" if "ball" in object_id else "box",
            size_m=(0.035, 0.035, 0.035),
            is_dynamic=False,
            keyframes=[
                KeyframePose(
                    frame_idx=0,
                    position=(0.09 * i, float(rng.uniform(-0.04, 0.04)), 0.2),
                )
            ],
        )
        for i, object_id in enumerate(sorted(sample.target_modes))
    ]


def _simulate(
    sample: SimTransSample, route: PhysicsRouterOutput, scene: list[SceneObjectSpec]
) -> _Simulation:
    plan = compile_router_output_to_plan(route, scene, sample.cues, num_frames=sample.num_frames)
    if plan.abstained_ood:
        return _Simulation({}, None, False)
    model = load_mjcf_model(compile_unified_topology_mjcf(plan))
    data = new_mj_data(model)
    steps_per_frame = 1.0 / (plan.fps * float(model.opt.timestep))
    steps = math.ceil(sample.num_frames * steps_per_frame)
    carries = sample.target_release_frame is not None and any(
        d.mode == LayeredMode.L1_CARRY and sample.target_modes[d.object_id] != LayeredMode.L1_CARRY
        for d in route.object_decisions
    )
    for constraint in plan.constraints:
        if constraint.kind != ConstraintKind.WELD:
            continue
        release = constraint.release_frame
        if constraint.is_carrier_weld and sample.target_release_frame is not None:
            # The SFT handover window spans the release, with a two-frame tolerance.
            deadline = sample.target_release_frame + 2
            carries |= release is None or release > deadline
    physics = evaluate_unified_rollout(
        model,
        data,
        num_steps=steps,
        release_schedule=build_weld_schedule(plan, steps_per_frame, steps),
    )
    positions = {}
    for obj in plan.objects:
        body = body_name_id(model, obj.object_id)
        if body is not None:
            positions[obj.object_id] = data.xpos[body].copy()
        elif (flex := flex_name_id(model, obj.object_id)) is not None:
            start = model.flex_vertadr[flex]
            stop = start + model.flex_vertnum[flex]
            positions[obj.object_id] = data.flexvert_xpos[start:stop].mean(axis=0)
    return _Simulation(positions, physics, carries)


def _proxy_iou(prediction: _Simulation, truth: _Simulation, scene: list[SceneObjectSpec]) -> float:
    overlap = []
    for obj in scene:
        if obj.object_id not in truth.positions:
            continue
        if obj.object_id not in prediction.positions:
            overlap.append(0.0)
            continue
        dx = np.abs(prediction.positions[obj.object_id] - truth.positions[obj.object_id])
        width = 2 * np.asarray(obj.size_m)
        intersection = float(np.prod(np.maximum(0, 1 - dx / width)))
        overlap.append(intersection / (2 - intersection))
    return float(np.mean(overlap)) if overlap else 0.0


class _Verifier:
    def __init__(self, sample: SimTransSample, reference_json: str) -> None:
        self.sample = sample
        self.scene = _verification_scene(sample)
        reference = _Route.model_validate_json(reference_json)
        self.ikg = InteractionGraph(
            case_id=reference.case_token,
            summary="Synthetic routing scene.",
            intervals=[
                InteractionInterval(
                    start_frame=0,
                    end_frame=sample.cues.cutoff_frame - 1,
                    subject_id=self.scene[0].object_id,
                    object_id=self.scene[-1].object_id,
                    action="interaction",
                    regime=reference.dominant_regime,
                )
            ],
            dominant_regime=reference.dominant_regime,
            objects=[
                ObjectEntity(object_id=obj.object_id, label=obj.object_id) for obj in self.scene
            ],
        )
        target = reference.compile_input(self.ikg, sample)
        self.split_parents = {
            d.object_id: d.split_parent_id
            for d in target.object_decisions
            if d.lineage == LineageKind.PRE_BISECTED
        }
        self.required_carriers = {
            d.object_id: d.carrier_id for d in target.object_decisions if d.carrier_id is not None
        }
        self.truth = _simulate(sample, target, self.scene)

    def _has_required_releases(self, route: PhysicsRouterOutput) -> bool:
        release = self.sample.target_release_frame
        if release is None:
            return True
        for decision in route.object_decisions:
            if decision.object_id not in self.required_carriers:
                continue
            window = next(
                (w for w in route.handover_windows if decision.object_id in w.object_ids), None
            )
            if (
                decision.carrier_id != self.required_carriers[decision.object_id]
                or window is None
                or not max(0, release - 3) <= window.start_frame <= release + 2
            ):
                return False
        return True

    def reward(self, text: str) -> float:
        try:
            route = _Route.model_validate_json(text).compile_input(self.ikg, self.sample)
            if not self._has_required_releases(route):
                return -1.0
            simulated = _simulate(self.sample, route, self.scene)
        except (ValueError, RuntimeError):
            return -1.0
        physics = simulated.physics
        children = [
            d.object_id
            for d in route.object_decisions
            if d.lineage == LineageKind.PRE_BISECTED
            and d.split_parent_id == self.split_parents.get(d.object_id)
            and d.object_id in simulated.positions
        ]
        warnings = sum(physics.warning_flags.values()) + int(not physics.stable) if physics else 0
        reward, _ = compute_validity_gated_rft_reward(
            route,
            ground_truth_child_ids=list(self.split_parents),
            predicted_child_ids=children,
            recon_iou=_proxy_iou(simulated, self.truth, self.scene),
            max_pen_norm=physics.scale_normalized_max_pen if physics else 0.0,
            vel_jump_mps=physics.handover_max_vel_jump_mps if physics else 0.0,
            solver_warnings=warnings,
            forced_carry_through_release=simulated.carries_at_release,
            is_ood_truth=self.sample.is_ood_negative,
        )
        return reward


def _completion_logps(
    model: nn.Module, prompt: Tensor, completion: Tensor, *, temperature: float = 1.0
) -> Tensor:
    tokens = torch.cat((prompt, completion)).unsqueeze(0)
    logits = model(input_ids=tokens, use_cache=False).logits
    completion_logits = logits[0, prompt.numel() - 1 : -1]
    return -F.cross_entropy(completion_logits.float() / temperature, completion, reduction="none")


def _sft_update(
    model: nn.Module, optimizer: torch.optim.Optimizer, prompt: Tensor, completion: Tensor
) -> float:
    optimizer.zero_grad(set_to_none=True)
    loss = -_completion_logps(model, prompt, completion).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach())


def _grpo_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    prompt: Tensor,
    completions: list[Tensor],
    rewards: list[float],
    *,
    epochs: int,
    clip: float,
    temperature: float = 1.0,
) -> None:
    advantages = compute_grpo_advantages(rewards)
    if advantages.tied_group:
        return
    with torch.no_grad():
        old = [
            _completion_logps(model, prompt, tokens, temperature=temperature)
            for tokens in completions
        ]
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for completion, old_logps, advantage in zip(completions, old, advantages, strict=True):
            logps = _completion_logps(model, prompt, completion, temperature=temperature)
            ratio = torch.exp((logps - old_logps).clamp(-20, 20))
            objective = torch.minimum(
                ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
            )
            (-objective.mean() / len(completions)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


def _encode(tokenizer: Any, text: str, device: torch.device) -> Tensor:
    return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0].to(device)


def _prompt_text(template: Any, messages: list[dict[str, str]]) -> str:
    return template.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _run_sft(
    args: argparse.Namespace, model: nn.Module, template: Any, tokenizer: Any, device: torch.device
) -> None:
    records = [
        json.loads(line)
        for line in args.sft.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"No records in {args.sft}")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step, record in enumerate(islice(cycle(records), args.steps), 1):
        messages = record["messages"]
        text = _prompt_text(template, messages)
        full = template.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        if not full.startswith(text):
            raise ValueError("Chat template must preserve the prompt prefix in the SFT sequence")
        loss = _sft_update(
            model,
            optimizer,
            _encode(tokenizer, text, device),
            _encode(tokenizer, full[len(text) :], device),
        )
        if step == 1 or step % 10 == 0:
            print(f"[sft] step={step} loss={loss:.4f}", flush=True)


def _sample_completions(
    model: Any, tokenizer: Any, prompt: Tensor, args: argparse.Namespace
) -> list[Tensor]:
    with torch.no_grad():
        out = model.generate(
            input_ids=prompt.unsqueeze(0),
            attention_mask=torch.ones_like(prompt).unsqueeze(0),
            do_sample=True,
            temperature=args.temperature,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            num_return_sequences=args.group_size,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = torch.as_tensor(eos, device=prompt.device).flatten()
    completions = []
    for row in out[:, prompt.numel() :]:
        end = torch.nonzero(torch.isin(row, eos_ids), as_tuple=True)[0]
        completions.append(row[: int(end[0]) + 1] if end.numel() else row)
    return completions


def _run_grpo(
    args: argparse.Namespace, model: nn.Module, template: Any, tokenizer: Any, device: torch.device
) -> None:
    samples = [s for s in load_simtrans_manifest(args.manifest) if s.split == "train"]
    if not samples:
        raise ValueError(f"No training samples in {args.manifest}")
    model.eval()  # Use the same dropout-free policy for sampling and the ratio.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step, sample in enumerate(islice(cycle(samples), args.steps), 1):
        messages = build_vlm_sft_record(sample)["messages"]
        prompt = _encode(tokenizer, _prompt_text(template, messages), device)
        completions = _sample_completions(model, tokenizer, prompt, args)
        verifier = _Verifier(sample, messages[-1]["content"])
        rewards = [
            verifier.reward(tokenizer.decode(tokens, skip_special_tokens=True))
            for tokens in completions
        ]
        _grpo_update(
            model,
            optimizer,
            prompt,
            completions,
            rewards,
            epochs=args.grpo_epochs,
            clip=args.clip,
            temperature=args.temperature,
        )
        print(f"[grpo] step={step} rewards={rewards}", flush=True)


@dataclass
class _TinyOutput:
    logits: Tensor


class _TinyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(256, 12)
        self.head = nn.Linear(12, 256)

    def forward(self, input_ids: Tensor, **_kwargs: Any) -> _TinyOutput:
        return _TinyOutput(self.head(self.embedding(input_ids)))


def _dry_run() -> None:
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        generate_simtrans_dataset(6, folder)
        samples = load_simtrans_manifest(folder / "manifest.jsonl")
    torch.set_num_threads(1)
    model = _TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for sample in samples:
        messages = build_vlm_sft_record(sample)["messages"]
        prompt = torch.tensor(list(messages[-2]["content"].encode()))
        answer = messages[-1]["content"]
        good = torch.tensor(list(answer.encode()))
        bad = torch.tensor(list(b'{"object_decisions":[]}'))
        loss = _sft_update(model, optimizer, prompt, good)
        verifier = _Verifier(sample, answer)
        rewards = [verifier.reward(bytes(tokens.tolist()).decode()) for tokens in (good, bad)]
        if verifier.required_carriers:
            stripped = json.loads(answer)
            for decision in stripped["object_decisions"]:
                decision["carrier_id"] = None
            stripped["handover_windows"] = []
            if verifier.reward(json.dumps(stripped)) != -1.0:
                raise RuntimeError("Dry-run verifier accepted a missing release")
        muted = json.loads(answer) | {"forbidden_contact_mute": True}
        if verifier.reward(json.dumps(muted)) != -1.0:
            raise RuntimeError("Dry-run verifier accepted an unauthorized contact override")
        if not math.isfinite(loss) or not rewards[0] > rewards[1] == -1.0:
            raise RuntimeError(f"Dry run failed for {sample.event_template}: {loss=}, {rewards=}")
        before = model.head.weight.detach().clone()
        _grpo_update(model, optimizer, prompt, [good, bad], rewards, epochs=2, clip=0.2)
        if torch.equal(before, model.head.weight):
            raise RuntimeError("Dry-run GRPO update did not change policy weights")
        print(f"[dry-run] {sample.event_template} sft_loss={loss:.4f} rewards={rewards}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("sft", "grpo"), default="sft")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--sft", type=Path, help="SFT JSONL from real2sim-train build-sft.")
    parser.add_argument("--manifest", type=Path, help="SimTrans manifest for GRPO.")
    parser.add_argument("--sft-adapter", type=Path, help="LoRA adapter to continue in GRPO.")
    parser.add_argument("--out", type=Path, help="Output LoRA adapter directory.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        return args
    required = ("sft", "out") if args.stage == "sft" else ("manifest", "sft_adapter", "out")
    for flag in required:
        if getattr(args, flag) is None:
            parser.error(f"--{flag.replace('_', '-')} is required for --stage {args.stage}")
    if (
        min(args.steps, args.lora_r, args.max_new_tokens, args.grpo_epochs) < 1
        or args.group_size < 2
        or min(args.lr, args.temperature) <= 0
        or not 0 < args.clip < 1
    ):
        parser.error("Expected positive training settings, group size >= 2, and clip in (0, 1).")
    return args


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    if args.dry_run:
        _dry_run()
        return

    # PEFT is installed on the training node and optional in the core environment.
    try:
        peft = import_module("peft")
    except ModuleNotFoundError as exc:
        if exc.name != "peft":
            raise
        raise SystemExit("Install PEFT in the VLM training environment.") from exc
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
        GenerationConfig,
    )

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    config = AutoConfig.from_pretrained(args.model)
    multimodal = hasattr(config, "vision_config")
    loader = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    template = (AutoProcessor if multimodal else AutoTokenizer).from_pretrained(args.model)
    tokenizer = template.tokenizer if multimodal else template
    with torch.cuda.device(device) if device.type == "cuda" else torch.device("cpu"):
        dtype = (
            torch.bfloat16
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if device.type == "cuda" else torch.float32)
        )
    model = loader.from_pretrained(
        args.model, config=config, dtype=dtype, device_map={"": str(device)}
    )
    if args.stage == "sft":
        policy = peft.get_peft_model(
            model,
            peft.LoraConfig(
                r=args.lora_r,
                lora_alpha=2 * args.lora_r,
                target_modules="all-linear",
                task_type="CAUSAL_LM",
            ),
        )
        _run_sft(args, policy, template, tokenizer, device)
    else:
        # Keep EOS handling while matching the full temperature-scaled policy used by GRPO.
        eos = model.generation_config.eos_token_id
        model.generation_config = GenerationConfig(
            eos_token_id=tokenizer.eos_token_id if eos is None else eos
        )
        policy = peft.PeftModel.from_pretrained(model, args.sft_adapter, is_trainable=True)
        _run_grpo(args, policy, template, tokenizer, device)
    policy.save_pretrained(args.out)
    print(f"[{args.stage}] adapter={args.out}")


if __name__ == "__main__":
    main()
