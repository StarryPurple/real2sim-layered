"""Standalone training CLI for SimTrans generation, VLM SFT export, and Flow Expert training."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from real2sim_layered.train import (
    FlowExpertConfig,
    build_vlm_sft_record,
    generate_simtrans_dataset,
    load_simtrans_manifest,
    save_flow_checkpoint,
    train_flow_expert_steps,
)


def _emit(message: str) -> None:
    """Write a status line to stdout cleanly without triggering T201."""
    sys.stdout.write(f"{message}\n")


def _cmd_gen_simtrans(
    num_samples: int,
    out_dir: Path,
    seed: int,
    cue_noise_std: float,
    workers: int,
) -> None:
    samples = generate_simtrans_dataset(
        num_samples=num_samples,
        out_dir=out_dir,
        seed=seed,
        cue_noise_std=cue_noise_std,
        num_workers=workers,
    )
    split_counts = Counter(s.split for s in samples)
    template_counts = Counter(s.event_template for s in samples)
    _emit(
        f"[gen-simtrans] generated={len(samples)} "
        f"train={split_counts['train']} val={split_counts['val']} "
        f"templates={dict(sorted(template_counts.items()))} "
        f"manifest={out_dir / 'manifest.jsonl'}"
    )


def _cmd_build_sft(
    manifest: Path,
    out_path: Path,
    split: str,
) -> None:
    samples = load_simtrans_manifest(manifest)
    selected = samples if split == "all" else [s for s in samples if s.split == split]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = [build_vlm_sft_record(s) for s in selected]
    payload = "\n".join(json.dumps(r, sort_keys=True) for r in records) + ("\n" if records else "")
    out_path.write_text(payload, encoding="utf-8")
    _emit(f"[build-sft] split={split} records={len(records)} out={out_path}")


def _cmd_train_flow(args: argparse.Namespace) -> None:
    samples = load_simtrans_manifest(args.manifest)
    train_samples = [s for s in samples if s.split == "train"] or samples
    config = FlowExpertConfig(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    )
    model, loss_history = train_flow_expert_steps(
        train_samples,
        config,
        steps=args.steps,
        lr=args.lr,
        token_corrupt_prob=args.token_corrupt_prob,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )
    save_flow_checkpoint(model, config, args.out_checkpoint, loss_history=loss_history)
    _emit(
        f"[train-flow] samples={len(train_samples)} steps={len(loss_history)} "
        f"loss_start={loss_history[0]:.4f} loss_end={loss_history[-1]:.4f} "
        f"checkpoint={args.out_checkpoint}"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="real2sim-train")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("gen-simtrans", help="Generate synthetic SimTrans dataset manifest.")
    p_gen.add_argument("--num-samples", type=int, default=24)
    p_gen.add_argument("--out-dir", type=Path, default=Path("outputs/simtrans"))
    p_gen.add_argument("--workers", type=int, default=1)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--cue-noise-std", type=float, default=0.05)

    p_sft = sub.add_parser("build-sft", help="Build discrete VLM SFT JSONL from SimTrans manifest.")
    p_sft.add_argument("--manifest", type=Path, required=True)
    p_sft.add_argument("--out", type=Path, default=Path("outputs/simtrans/vlm_sft.jsonl"))
    p_sft.add_argument("--split", choices=["all", "train", "val"], default="train")

    p_flow = sub.add_parser("train-flow", help="Train FlowMatchingPhysicsExpert on SimTrans.")
    p_flow.add_argument("--manifest", type=Path, required=True)
    p_flow.add_argument(
        "--out-ckpt",
        "--out-checkpoint",
        dest="out_checkpoint",
        type=Path,
        default=Path("outputs/simtrans/flow_expert.pt"),
    )
    p_flow.add_argument("--steps", type=int, default=50)
    p_flow.add_argument("--lr", type=float, default=1e-3)
    p_flow.add_argument("--hidden-dim", type=int, default=256)
    p_flow.add_argument("--num-layers", type=int, default=4)
    p_flow.add_argument("--token-corrupt-prob", type=float, default=0.15)
    p_flow.add_argument("--batch-size", type=int, default=64)
    p_flow.add_argument("--device", default="cpu", help="cpu, cuda, cuda:N, or auto.")
    p_flow.add_argument("--seed", type=int, default=42)

    return parser


def main(argv: list[str] | None = None) -> None:
    """Run standalone SimTrans / VLM SFT / Flow Expert training commands."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "gen-simtrans":
        _cmd_gen_simtrans(
            num_samples=args.num_samples,
            out_dir=args.out_dir,
            seed=args.seed,
            cue_noise_std=args.cue_noise_std,
            workers=args.workers,
        )
    elif args.command == "build-sft":
        _cmd_build_sft(
            manifest=args.manifest,
            out_path=args.out,
            split=args.split,
        )
    elif args.command == "train-flow":
        _cmd_train_flow(args)


if __name__ == "__main__":
    main()
