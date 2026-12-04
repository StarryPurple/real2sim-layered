"""SimTrans procedural synthetic dataset generator with MuJoCo physics verification."""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Literal, cast

import mujoco
import numpy as np
from pydantic import BaseModel, Field

from real2sim_layered.schemas import DynamicCueSummary, LayeredMode, Vec3

_mj: Any = cast(Any, mujoco)

EventTemplate = Literal[
    "brick_fall",
    "cup_containment",
    "cut_apple",
    "bag_detach",
    "press_ball",
    "ood_negative",
]

EVENT_TEMPLATES: tuple[EventTemplate, ...] = (
    "brick_fall",
    "cup_containment",
    "cut_apple",
    "bag_detach",
    "press_ball",
    "ood_negative",
)

_TRAIN_ASSET_FAMILIES: dict[EventTemplate, tuple[str, ...]] = {
    "brick_fall": ("clay_brick", "wood_block", "stone_tile"),
    "cup_containment": ("ceramic_mug", "steel_tumbler", "plastic_cup"),
    "cut_apple": ("red_apple", "pear_fruit", "melon_wedge"),
    "bag_detach": ("tote_pouch", "paper_sack", "canvas_bag"),
    "press_ball": ("foam_sphere", "rubber_ball", "gel_orb"),
    "ood_negative": ("pouring_water", "rising_steam", "granular_sand"),
}

_VAL_ASSET_FAMILIES: dict[EventTemplate, tuple[str, ...]] = {
    "brick_fall": ("marble_slab", "slate_bar"),
    "cup_containment": ("glass_beaker", "bamboo_cup"),
    "cut_apple": ("green_apple", "peach_fruit"),
    "bag_detach": ("mesh_satchel", "vinyl_pouch"),
    "press_ball": ("silicone_ball", "sponge_sphere"),
    "ood_negative": ("boiling_soup", "drifting_smoke"),
}


class SimTransSample(BaseModel):
    """One procedurally synthesized SimTrans dual-system training example."""

    sample_id: str
    split: Literal["train", "val"]
    asset_family: str
    event_template: EventTemplate
    controller_seed: int
    num_frames: int = Field(ge=4)
    cues: DynamicCueSummary
    target_modes: dict[str, LayeredMode]
    target_release_frame: int | None = None
    target_handover_pos: Vec3
    target_handover_vel: Vec3
    target_young_modulus: float = Field(gt=0.0)
    target_damping_ratio: float = Field(gt=0.0)
    is_ood_negative: bool = False


def _verify_handover_with_mujoco(
    init_pos: Vec3,
    init_vel: Vec3,
    *,
    mass_kg: float,
    half_extent_m: float,
    num_steps: int = 12,
    timestep: float = 0.005,
) -> tuple[Vec3, Vec3]:
    """Run lightweight MuJoCo forward dynamics to verify and refine handover kinematics."""
    z_start = max(float(init_pos[2]), half_extent_m + 0.005)
    xml = f"""
<mujoco>
  <option gravity="0 0 -9.81" timestep="{timestep:.6f}"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="target_obj" pos="{init_pos[0]:.5f} {init_pos[1]:.5f} {z_start:.5f}">
      <freejoint name="target_free"/>
      <geom type="box" size="{half_extent_m:.5f} {half_extent_m:.5f} {half_extent_m:.5f}"
            mass="{mass_kg:.5f}" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""
    model = _mj.MjModel.from_xml_string(xml)
    data = _mj.MjData(model)
    data.qvel[0:3] = np.asarray(init_vel, dtype=np.float64)
    _mj.mj_forward(model, data)
    for _ in range(num_steps):
        _mj.mj_step(model, data)
    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
        raise RuntimeError("MuJoCo forward verification diverged to non-finite state")
    pos = (float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2]))
    vel = (float(data.qvel[0]), float(data.qvel[1]), float(data.qvel[2]))
    return pos, vel


def _template_spec(
    template: EventTemplate,
    rng: np.random.Generator,
    num_frames: int,
) -> tuple[dict[str, LayeredMode], int | None, float, float, bool]:
    """Sample template-consistent target modes, release frame, and material properties."""
    cutoff = max(4, int(num_frames * 0.8))
    release_low = max(2, cutoff // 3)
    release_high = max(release_low + 1, cutoff - 2)

    if template == "brick_fall":
        return (
            {"carrier_hand": LayeredMode.L1_CARRY, "brick": LayeredMode.L3_RIGID},
            int(rng.integers(release_low, release_high)),
            float(rng.uniform(2.0e5, 8.0e5)),
            float(rng.uniform(0.05, 0.25)),
            False,
        )
    if template == "cup_containment":
        return (
            {"cup": LayeredMode.L1_CARRY, "occupant_ball": LayeredMode.L2_BRIDGE},
            int(rng.integers(release_low, release_high)),
            float(rng.uniform(5.0e4, 2.0e5)),
            float(rng.uniform(0.10, 0.35)),
            False,
        )
    if template == "cut_apple":
        return (
            {
                "knife": LayeredMode.L1_CARRY,
                "apple_left": LayeredMode.L3_RIGID,
                "apple_right": LayeredMode.L3_RIGID,
            },
            int(rng.integers(release_low, release_high)),
            float(rng.uniform(1.5e4, 6.0e4)),
            float(rng.uniform(0.15, 0.45)),
            False,
        )
    if template == "bag_detach":
        return (
            {"carrier_hand": LayeredMode.L1_CARRY, "bag_body": LayeredMode.L2_BRIDGE},
            int(rng.integers(release_low, release_high)),
            float(rng.uniform(8.0e3, 3.0e4)),
            float(rng.uniform(0.25, 0.60)),
            False,
        )
    if template == "press_ball":
        return (
            {"press_tool": LayeredMode.L1_CARRY, "soft_ball": LayeredMode.L3_FLEX},
            None,
            float(rng.uniform(3.0e3, 1.5e4)),
            float(rng.uniform(0.35, 0.80)),
            False,
        )
    return (
        {"ood_medium": LayeredMode.L0_OOD},
        None,
        float(rng.uniform(2.0e2, 1.0e3)),
        float(rng.uniform(0.50, 0.95)),
        True,
    )


def _synthesize_noisy_cues(
    template: EventTemplate,
    num_frames: int,
    release_frame: int | None,
    *,
    rng: np.random.Generator,
    cue_noise_std: float,
) -> DynamicCueSummary:
    """Synthesize inference-quality noisy DynamicCueSummary on [0, cutoff_frame)."""
    cutoff = max(4, int(num_frames * 0.8))
    frame_indices = list(range(cutoff))
    t_norm = np.linspace(0.0, 1.0, cutoff, dtype=np.float64)

    base_flow = 0.8 + 0.6 * np.sin(math.pi * t_norm)
    area_delta = np.zeros(cutoff, dtype=np.float64)
    proximity = 35.0 * (1.0 - 0.6 * np.sin(math.pi * t_norm))
    detected_split: int | None = None
    detected_comp: int | None = None

    if template == "brick_fall" and release_frame is not None:
        after = t_norm >= (release_frame / max(1, cutoff))
        base_flow = np.where(after, base_flow + 1.8, base_flow)
        proximity = np.where(after, proximity + 40.0, 8.0 + 4.0 * t_norm)
    elif template == "cup_containment":
        base_flow = 0.6 + 0.5 * t_norm
        proximity = np.full(cutoff, 6.0, dtype=np.float64)
        area_delta = -0.05 * np.sin(math.pi * t_norm)
    elif template == "cut_apple" and release_frame is not None:
        split_idx = min(cutoff - 1, max(1, release_frame))
        area_delta[split_idx:] = 0.18
        proximity[split_idx:] = 18.0
        detected_split = split_idx
    elif template == "bag_detach" and release_frame is not None:
        after = t_norm >= (release_frame / max(1, cutoff))
        base_flow = np.where(after, 1.5 + 0.4 * t_norm, 0.7)
        proximity = np.where(after, 30.0, 5.0)
    elif template == "press_ball":
        peak_idx = cutoff // 2
        area_delta = -0.22 * np.exp(-(((np.arange(cutoff) - peak_idx) / 2.5) ** 2))
        proximity = 4.0 + 12.0 * np.abs(t_norm - 0.5)
        detected_comp = peak_idx
    elif template == "ood_negative":
        base_flow = 2.4 + 0.9 * np.cos(4.0 * math.pi * t_norm)
        area_delta = 0.30 * np.sin(3.0 * math.pi * t_norm)
        proximity = 22.0 + 15.0 * np.sin(5.0 * math.pi * t_norm)

    if cue_noise_std > 0.0:
        base_flow = np.maximum(0.0, base_flow + rng.normal(0.0, cue_noise_std * 2.0, cutoff))
        area_delta = area_delta + rng.normal(0.0, cue_noise_std, cutoff)
        proximity = np.maximum(0.0, proximity + rng.normal(0.0, cue_noise_std * 20.0, cutoff))
        if detected_split is not None and rng.random() < min(0.5, cue_noise_std * 4.0):
            jitter = int(rng.choice([-1, 1]))
            detected_split = min(cutoff - 1, max(1, detected_split + jitter))
        if detected_comp is not None and rng.random() < min(0.5, cue_noise_std * 4.0):
            jitter = int(rng.choice([-1, 1]))
            detected_comp = min(cutoff - 1, max(1, detected_comp + jitter))

    return DynamicCueSummary(
        cutoff_frame=cutoff,
        frame_indices=frame_indices,
        mean_flow_mag=[round(float(v), 5) for v in base_flow],
        mask_area_delta=[round(float(v), 5) for v in area_delta],
        contact_proximity_px=[round(float(v), 5) for v in proximity],
        detected_split_frame=detected_split,
        detected_compression_peak=detected_comp,
    )


def _split_assignments(num_samples: int) -> list[Literal["train", "val"]]:
    """Assign train/val splits ensuring val is non-empty whenever num_samples >= 2."""
    if num_samples <= 1:
        return ["train"] * num_samples
    val_count = max(1, round(num_samples * 0.2))
    val_count = min(val_count, num_samples - 1)
    step = num_samples / val_count
    val_indices = {min(num_samples - 1, round((k + 0.5) * step)) for k in range(val_count)}
    while len(val_indices) < val_count:
        for idx in range(num_samples - 1, -1, -1):
            if idx not in val_indices:
                val_indices.add(idx)
                break
    return ["val" if idx in val_indices else "train" for idx in range(num_samples)]


def _generate_sample(
    assignment: tuple[int, Literal["train", "val"]], *, seed: int, cue_noise_std: float
) -> SimTransSample:
    idx, split = assignment
    template = EVENT_TEMPLATES[idx % len(EVENT_TEMPLATES)]
    # Guarantee strictly disjoint (asset_family, event_template, controller_seed) across splits.
    split_offset = 0 if split == "train" else 100_000
    controller_seed = seed * 1000 + split_offset + idx
    rng = np.random.default_rng(controller_seed)

    families = (
        _TRAIN_ASSET_FAMILIES[template] if split == "train" else _VAL_ASSET_FAMILIES[template]
    )
    asset_family = families[(idx // len(EVENT_TEMPLATES)) % len(families)]
    num_frames = int(rng.integers(20, 37))

    target_modes, release_frame, young_modulus, damping_ratio, is_ood = _template_spec(
        template, rng, num_frames
    )
    cues = _synthesize_noisy_cues(
        template,
        num_frames,
        release_frame,
        rng=rng,
        cue_noise_std=cue_noise_std,
    )

    init_pos: Vec3 = (
        float(rng.uniform(-0.25, 0.25)),
        float(rng.uniform(-0.25, 0.25)),
        float(rng.uniform(0.10, 0.35)),
    )
    init_vel: Vec3 = (
        float(rng.uniform(-0.4, 0.4)),
        float(rng.uniform(-0.4, 0.4)),
        float(rng.uniform(-0.2, 0.3)),
    )

    if is_ood:
        handover_pos, handover_vel = init_pos, init_vel
    else:
        handover_pos, handover_vel = _verify_handover_with_mujoco(
            init_pos,
            init_vel,
            mass_kg=float(rng.uniform(0.15, 0.80)),
            half_extent_m=float(rng.uniform(0.03, 0.06)),
        )

    return SimTransSample(
        sample_id=f"simtrans_{split}_{idx:05d}",
        split=split,
        asset_family=asset_family,
        event_template=template,
        controller_seed=controller_seed,
        num_frames=num_frames,
        cues=cues,
        target_modes=target_modes,
        target_release_frame=release_frame,
        target_handover_pos=handover_pos,
        target_handover_vel=handover_vel,
        target_young_modulus=young_modulus,
        target_damping_ratio=damping_ratio,
        is_ood_negative=is_ood,
    )


def generate_simtrans_dataset(
    num_samples: int,
    out_dir: Path,
    *,
    seed: int = 42,
    cue_noise_std: float = 0.05,
    num_workers: int = 1,
) -> list[SimTransSample]:
    """Synthesize a balanced 5-regime + OOD-negative SimTrans dataset and write manifest.jsonl."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if cue_noise_std < 0.0:
        raise ValueError(f"cue_noise_std must be >= 0, got {cue_noise_std}")

    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")

    generate = partial(_generate_sample, seed=seed, cue_noise_std=cue_noise_std)
    assignments = list(enumerate(_split_assignments(num_samples)))
    if num_workers == 1:
        samples = [generate(assignment) for assignment in assignments]
    else:
        with ProcessPoolExecutor(
            max_workers=min(num_workers, num_samples), mp_context=get_context("spawn")
        ) as executor:
            chunksize = max(1, min(32, num_samples // (4 * num_workers)))
            samples = list(executor.map(generate, assignments, chunksize=chunksize))

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    manifest_text = "\n".join(sample.model_dump_json() for sample in samples) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    return samples


def load_simtrans_manifest(manifest_path: Path) -> list[SimTransSample]:
    """Load SimTransSample entries from a JSONL manifest file."""
    lines = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [SimTransSample.model_validate_json(line) for line in lines]
