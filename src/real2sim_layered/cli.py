"""Command-line interface for dataset inspection and factorized 4D Real2Sim workflows."""

from __future__ import annotations

import argparse
from pathlib import Path

from real2sim_layered.tools import DEFAULT_PROBE_MANIFEST


def _cmd_probe_inspect() -> None:
    manifest = DEFAULT_PROBE_MANIFEST
    print(f"Probe manifest: {manifest.name} ({len(manifest.cases)} cases)")
    for spec in manifest.cases:
        print(f"  - {spec.case_id} [{spec.regime.value}]: {spec.rationale}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="real2sim-layered")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("probe-inspect", help="Inspect the cross-regime MVOIK-4D probe manifest.")
    p_profile = sub.add_parser("validate-profile", help="Validate an explicit pipeline profile.")
    p_profile.add_argument("--profile", type=Path, required=True, help="Pipeline profile YAML.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "probe-inspect":
        _cmd_probe_inspect()
    elif args.command == "validate-profile":
        if not args.profile.is_file():
            raise FileNotFoundError(f"Pipeline profile not found: {args.profile}")
        print(f"Profile path verified: {args.profile}")


if __name__ == "__main__":
    main()
