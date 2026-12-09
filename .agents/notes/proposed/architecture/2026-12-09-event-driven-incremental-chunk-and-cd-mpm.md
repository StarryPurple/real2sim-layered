# Agent Note: Event-Driven Incremental Chunk Remodeling and CD-MPM Fracture

Status: proposed

## Problem

Single-shot `t=0` scene factorization paired with binary rigid-vs-pre-bisected `fission_split` breaks down on three real interaction patterns observed in MVOIK-4D:
1. **Partial cutting and peeling without full separation** (`0009_cut_pear_1`, `0000_cut_apple_1`, `0010_peel_pear_1`): the target remains one connected body with a progressive local kerf or attached flap; pre-bisecting into two rigid halves fabricates unobserved separation, while keeping a single rigid collider blocks blade penetration.
2. **Mid-clip entity emergence and splitting** (`0023_shuffle_5` card-deck split, `0029`/`0033` uncovered small object): newly exposed geometry and textures cannot be reliably inferred at `t=0`.
3. **Long-horizon open-loop drift** on 150–300 frame clips with unobserved human micro-adjustments.

## Proposal

Record a unified future direction extending `FactorizedSceneIR` without altering current short-term deliverables:
- **Three-state fracture spectrum on Plane I**: distinguish intact rigid (`intact + rigid`), progressive local incision/peeling (`intact + plastic_or_fracture` via continuum damage field $d_p \in [0, 1]$), and emergent complete separation (`fission_split` only once damage spans the cross-section or physical detachment is observed).
- **Heterogeneous CD-MPM backend slot**: route `plastic_or_fracture` entities to a Continuum Damage Material Point Method (CD-MPM) backend registered in `sim/registry.py`, while keeping rigid/cavity interactions on MuJoCo.
- **Event-driven incremental chunk remodeling**: trigger localized asset or parameter updates only on four residual events (new emergence/fission, monotonic non-rigid kerf growth, contact/forcing switch, persistent physics-visual divergence), enforcing momentum-continuous $\Phi_{\mathrm{bridge}}$ handovers across chunks and strictly disabling observation updates during Track B (`[0.8T, T)`) forecasting.

## Alternatives considered

- **Pure open-loop CD-MPM from `t=0`**: resolves partial cutting naturally, but cannot recover unseen internal flesh/occluded object textures or suppress long-horizon drift on 150+ frame multi-cup sequences.
- **Fixed-interval short-chunk re-lifting**: causes mesh flickering, collision-hull jumps, and degenerates into frame-wise visual playback that violates momentum conservation and Track B forecasting.

## Acceptance criteria

- `0009_cut_pear_1` and `0000_cut_apple_1` exhibit progressive kerf formation from a single initialized entity without fabricated two-half collapse.
- `0023_shuffle_5` instantiates the split deck at the separation event while preserving momentum continuity across chunk boundaries and passing Track B tail-corruption invariance tests.

## Risks

- High Eulerian grid resolution (1–2 mm) required to avoid numerical blade sticking in MPM.
- Multi-backend coupling overhead between MuJoCo rigid tools/containers and CD-MPM deformable targets.
