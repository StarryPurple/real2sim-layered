# Agent Note: Nine-Case MVOIK-4D Hard-Split P0/P1 Ablation Findings

Status: concluded

## Hypothesis / Question

Do bounded hollow-container wall carving, tri-state `SupportState` propagation, entity-local dual-gate worthiness with committed recheck, cached inner-loop telemetry (`P0`), and candidate-gated instance admission plus read-only local background support evidence (`P1`) eliminate simulation hangs, `maxgeom` blowups, false `L3_AUTONOMOUS` collapses, and same-color/contact instance merging on the 9-case MVOIK-4D hard split (`configs/experiments/p0_nine_case.yaml`) without physics-bypassing contact fitting?

## Evidence

Sealed study: [.agents/records/2026-12-10-mvoik4d-9case-hard-ablation/README.md](../../../records/2026-12-10-mvoik4d-9case-hard-ablation/README.md) (commits `0f4afc2`, `90126e0`, `69e2276`; `aihc` job `job-5d5mlmkpez82`, 18/18 P0+P1 runs completed with `ZERO_MAXGEOM_WARNINGS`).

- **Solver throughput and stability**: `0029` wall time fell from `1034.5 s` to `388.2 s` (`2.66x`) with `max_pen` dropping `0.8677 -> 0.0000`; `0031` moved from a `>38 min` hang to `451.7 s` (`P0`) / `654.2 s` (`P1`, `3D F@10% 64.7%`); `0019` ran in `461.2 s` (`P0`) with `flex_max_pen 0.3691 -> 0.0000`.
- **Dual-gate worthiness and support tri-state (`P0`)**: `0016` improved from `Recon IoU 0.135 -> 0.547` (`3D F@10% 62.2% -> 97.2%`) and `0017` from `0.082 -> 0.443` (`3D F@10% 42.0% -> 96.5%`), with zero regression on `0005` (`F@10% 93.7%`) and `0010` (`94.2%`).
- **Instance separation and local support (`P1`)**: `0014` separated stick and wire ball (`3D CD 0.1801 -> 0.0782`, `3D F@10% 33.6% -> 67.1%`); `0023` separated gripper and cards (`ents 2 -> 4`); `0017` detected the raised background platform at `z = 0.081 m` (`conf = 0.84`), raising `Recon IoU` to `0.491`; candidate admission rejected single-frame flashes (`0005`, `0023`, `0031`) and co-moving slivers (`0029`).
- **Observed P1 regressions**: `0016` P1 promoted `entity_1` to `L3_AUTONOMOUS`, where the toy tipped ~90° sideways while staying within `pos_err_norm` (`Recon IoU 0.547 -> 0.344`); `0023` P1 suffered green-cloth bleed on the separated card crop (`Input IoU 0.378 -> 0.321`); detached low-contact speckles survived admission in `0010` and `0031`.

## Conclusion

The `P0` runtime/decision stack and `P1` perception upgrades achieve 9/9 completion with zero `maxgeom` overflow and large gains on unstable-support (`0016`, `0017`), hollow-container (`0029`, `0031`), and contact-merged (`0014`, `0023`) cases while preserving calibrated on-ray contact invariants. However, position-only `L3` recheck is insufficient to catch pure rotational tipping (`0016` P1), and residual foreground admission still admits detached speckles with low boundary contact (`0010`, `0031`).

## Direction impact

1. Add a geodesic `rot_err_rad` threshold to `recheck_committed_execution` (`agent/orchestrator.py`) and `worthiness.py` so `L3` entities that tip sideways under contact downgrade to `L0_LOW_GAIN`.
2. Tighten Lab border despill on green-screen/tabletop crops (`tools/geometry.py`) to prevent thick background-tinted meshes on thin flat objects (`0023` card stack).
3. Require stronger multi-frame area/coherence evidence for detached `RESIDUAL_CANDIDATE` regions without blocking small `REVEALED` objects (`0010`, `0031`).

## Alternatives considered

- **Forcing 2D-adjacent objects into 3D contact or locking relative trajectories**: Rejected because off-ray shifts and artificial penetration violate physics-first contact invariants in `docs/architecture.md`.
- **Disabling `L3_AUTONOMOUS` globally (`always_l1` / `L0_LOW_GAIN`)**: Rejected because genuine gravity-driven and contact-driven responses (`0005`, `0029`, `0031`) require autonomous physics escalation once rotational fidelity is gated.
