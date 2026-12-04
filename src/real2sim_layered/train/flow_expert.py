"""Rectified Flow-Matching Physics Expert (F_flow) and HandoverPredictor adapter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch import Tensor, nn

from real2sim_layered.schemas import (
    DynamicCueSummary,
    HandoverProposal,
    HandoverWindow,
    LayeredMode,
    StiffnessTier,
    Vec3,
)
from real2sim_layered.train.simtrans import SimTransSample
from real2sim_layered.train.vlm_rft import stiffness_tier_from_modulus

_MODE_TO_IDX: dict[LayeredMode, int] = {mode: idx for idx, mode in enumerate(LayeredMode)}
_TIER_TO_IDX: dict[StiffnessTier, int] = {tier: idx for idx, tier in enumerate(StiffnessTier)}


class FlowExpertConfig(BaseModel):
    """Architecture and decoding hyperparameters for FlowMatchingPhysicsExpert."""

    cue_dim: int = Field(default=16, ge=1)
    hidden_dim: int = Field(default=256, ge=16)
    num_layers: int = Field(default=4, ge=1)
    state_dim: int = Field(default=11, ge=11)
    time_embed_dim: int = Field(default=32, ge=4)
    mode_embed_dim: int = Field(default=16, ge=4)
    stiffness_embed_dim: int = Field(default=8, ge=4)
    dropout: float = Field(default=0.0, ge=0.0, lt=0.9)
    eps_material: float = Field(default=1e-3, gt=0.0)


@dataclass(frozen=True)
class FlowCondition:
    """Continuous dynamic cues paired with discrete router embeddings."""

    cue_features: Tensor
    mode_ids: Tensor
    stiffness_ids: Tensor


@dataclass(frozen=True)
class FlowDecodedState:
    """Decoded handover pose, velocity, and strictly positive material estimates."""

    raw_state: Tensor
    position_m: Tensor
    quat_wxyz: Tensor
    linear_vel_mps: Tensor
    young_modulus: Tensor
    damping_ratio: Tensor


def _inv_softplus(value: float) -> float:
    """Numerically stable inverse of softplus for positive scalar targets."""
    clamped = max(value, 1e-6)
    if clamped > 20.0:
        return clamped
    return math.log(math.expm1(clamped))


def _sinusoidal_time_embedding(t: Tensor, dim: int) -> Tensor:
    """Encode scalar flow time t in [0, 1] into sinusoidal features of width `dim`."""
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=t.dtype) * (-math.log(10000.0) / max(half - 1, 1))
    )
    angles = t.unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _rotvec_to_quat_wxyz(rotvec: Tensor) -> Tensor:
    """Convert 3D rotation vector delta to unit quaternion (w, x, y, z) without 0/0 singularity."""
    theta = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    w = torch.cos(0.5 * theta)
    scale = 0.5 * torch.sinc(theta / (2.0 * math.pi))
    xyz = rotvec * scale
    quat = torch.cat([w, xyz], dim=-1)
    return F.normalize(quat, dim=-1, eps=1e-8)


def encode_cue_vector(
    cues: DynamicCueSummary,
    prior_pos: Vec3,
    prior_vel: Vec3,
    *,
    cue_dim: int = 16,
) -> list[float]:
    """Deterministically pack DynamicCueSummary and prior handover state into length `cue_dim`."""
    flow = np.asarray(cues.mean_flow_mag, dtype=np.float32)
    area = np.asarray(cues.mask_area_delta, dtype=np.float32)
    prox = np.asarray(cues.contact_proximity_px, dtype=np.float32)

    vel_norm = float(math.sqrt(prior_vel[0] ** 2 + prior_vel[1] ** 2 + prior_vel[2] ** 2))
    split_flag = 1.0 if cues.detected_split_frame is not None else 0.0
    split_rel = (
        float(cues.detected_split_frame) / max(1, cues.cutoff_frame)
        if cues.detected_split_frame is not None
        else 0.0
    )
    comp_flag = 1.0 if cues.detected_compression_peak is not None else 0.0

    raw = [
        float(cues.cutoff_frame) / 60.0,
        float(np.mean(flow)) if flow.size else 0.0,
        float(np.max(flow)) if flow.size else 0.0,
        float(np.std(flow)) if flow.size else 0.0,
        float(flow[-1]) if flow.size else 0.0,
        float(np.mean(area)) if area.size else 0.0,
        float(np.max(np.abs(area))) if area.size else 0.0,
        float(np.mean(prox)) / 100.0 if prox.size else 0.0,
        float(np.min(prox)) / 100.0 if prox.size else 0.0,
        split_flag,
        split_rel,
        comp_flag,
        float(prior_pos[0]),
        float(prior_pos[1]),
        float(prior_pos[2]),
        vel_norm,
    ]
    if cue_dim <= len(raw):
        return raw[:cue_dim]
    return raw + [0.0] * (cue_dim - len(raw))


def build_flow_condition(
    cues: DynamicCueSummary,
    mode: LayeredMode,
    stiffness_tier: StiffnessTier,
    prior_pos: Vec3,
    prior_vel: Vec3,
    *,
    cue_dim: int = 16,
    device: torch.device | None = None,
) -> FlowCondition:
    """Build a single-item batched FlowCondition tensor bundle."""
    feat = encode_cue_vector(cues, prior_pos, prior_vel, cue_dim=cue_dim)
    return FlowCondition(
        cue_features=torch.tensor([feat], dtype=torch.float32, device=device),
        mode_ids=torch.tensor([_MODE_TO_IDX[mode]], dtype=torch.long, device=device),
        stiffness_ids=torch.tensor([_TIER_TO_IDX[stiffness_tier]], dtype=torch.long, device=device),
    )


class _ResidualMlpBlock(nn.Module):
    """Pre-LayerNorm residual MLP block scalable to ~100M cluster dimensions."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class FlowMatchingPhysicsExpert(nn.Module):
    """Rectified flow-matching velocity network v_theta(x_t, t, cond) for handover states."""

    def __init__(self, config: FlowExpertConfig) -> None:
        super().__init__()
        self.config = config
        self.mode_embed = nn.Embedding(len(LayeredMode), config.mode_embed_dim)
        self.stiffness_embed = nn.Embedding(len(StiffnessTier), config.stiffness_embed_dim)

        in_dim = (
            config.state_dim
            + config.time_embed_dim
            + config.cue_dim
            + config.mode_embed_dim
            + config.stiffness_embed_dim
        )
        self.input_proj = nn.Linear(in_dim, config.hidden_dim)
        self.blocks = nn.ModuleList(
            [_ResidualMlpBlock(config.hidden_dim, config.dropout) for _ in range(config.num_layers)]
        )
        self.out_norm = nn.LayerNorm(config.hidden_dim)
        self.out_proj = nn.Linear(config.hidden_dim, config.state_dim)

    def _normalize_condition(self, cond: FlowCondition | Tensor) -> FlowCondition:
        if isinstance(cond, FlowCondition):
            return cond
        batch = cond.shape[0]
        zeros = torch.zeros(batch, dtype=torch.long, device=cond.device)
        return FlowCondition(cue_features=cond, mode_ids=zeros, stiffness_ids=zeros)

    def forward(self, x_t: Tensor, t: Tensor, cond: FlowCondition | Tensor) -> Tensor:
        """Predict rectified-flow velocity v_theta(x_t, t, cond) of shape (B, state_dim)."""
        c = self._normalize_condition(cond)
        if t.ndim > 1:
            t = t.squeeze(-1)
        t_emb = _sinusoidal_time_embedding(t, self.config.time_embed_dim)
        m_emb = self.mode_embed(c.mode_ids)
        s_emb = self.stiffness_embed(c.stiffness_ids)

        fused = torch.cat([x_t, t_emb, c.cue_features, m_emb, s_emb], dim=-1)
        h = F.silu(self.input_proj(fused))
        for block in self.blocks:
            h = block(h)
        return self.out_proj(self.out_norm(h))

    def compute_flow_loss(
        self,
        x1: Tensor,
        cond: FlowCondition | Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Compute rectified flow-matching MSE loss ||v_theta(x_t, t, cond) - (x1 - x0)||^2."""
        x0 = torch.randn(x1.shape, dtype=x1.dtype, device=x1.device, generator=generator)
        t = torch.rand((x1.shape[0], 1), dtype=x1.dtype, device=x1.device, generator=generator)
        x_t = (1.0 - t) * x0 + t * x1
        target_vel = x1 - x0
        pred_vel = self.forward(x_t, t.squeeze(-1), cond)
        return F.mse_loss(pred_vel, target_vel)

    def decode_state(self, raw_state: Tensor) -> FlowDecodedState:
        """Decode raw 11-D flow state into pose, velocity, and positive (E, zeta)."""
        eps = self.config.eps_material
        pos = raw_state[:, 0:3]
        quat_wxyz = _rotvec_to_quat_wxyz(raw_state[:, 3:6])
        vel = raw_state[:, 6:9]
        log10_e = torch.clamp(F.softplus(raw_state[:, 9]) + eps, max=7.0)
        young_modulus = torch.pow(10.0, log10_e)
        damping_ratio = F.softplus(raw_state[:, 10]) + eps
        return FlowDecodedState(
            raw_state=raw_state,
            position_m=pos,
            quat_wxyz=quat_wxyz,
            linear_vel_mps=vel,
            young_modulus=young_modulus,
            damping_ratio=damping_ratio,
        )

    @torch.no_grad()
    def sample_euler(
        self,
        cond: FlowCondition | Tensor,
        *,
        num_steps: int = 16,
        generator: torch.Generator | None = None,
    ) -> FlowDecodedState:
        """Integrate dx/dt = v_theta(x, t, cond) from t=0 to t=1 using Euler steps."""
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        c = self._normalize_condition(cond)
        batch = c.cue_features.shape[0]
        device = c.cue_features.device
        dtype = c.cue_features.dtype

        x = torch.randn(
            (batch, self.config.state_dim),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        dt = 1.0 / float(num_steps)
        for step in range(num_steps):
            t_val = torch.full((batch,), step * dt, dtype=dtype, device=device)
            vel = self.forward(x, t_val, c)
            x = x + dt * vel
        return self.decode_state(x)


class FlowHandoverPredictor:
    """HandoverPredictor implementation backed by FlowMatchingPhysicsExpert."""

    def __init__(
        self,
        model: FlowMatchingPhysicsExpert,
        *,
        num_steps: int = 16,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.num_steps = num_steps
        self.seed = seed

    def predict(
        self,
        window: HandoverWindow,
        cues: DynamicCueSummary,
        prior_pos: Vec3,
        prior_vel: Vec3,
        stiffness_tier: StiffnessTier,
    ) -> list[HandoverProposal]:
        """Generate continuous handover proposals for each object in `window`."""
        was_training = self.model.training
        self.model.eval()
        device = next(self.model.parameters()).device
        proposals: list[HandoverProposal] = []
        try:
            for idx, object_id in enumerate(window.object_ids):
                cond = build_flow_condition(
                    cues=cues,
                    mode=window.target_mode,
                    stiffness_tier=stiffness_tier,
                    prior_pos=prior_pos,
                    prior_vel=prior_vel,
                    cue_dim=self.model.config.cue_dim,
                    device=device,
                )
                gen = torch.Generator(device=device)
                gen.manual_seed(self.seed + idx)
                decoded = self.model.sample_euler(
                    cond,
                    num_steps=self.num_steps,
                    generator=gen,
                )
                pos = decoded.position_m[0].detach().cpu().tolist()
                quat = decoded.quat_wxyz[0].detach().cpu().tolist()
                vel = decoded.linear_vel_mps[0].detach().cpu().tolist()
                young_e = float(decoded.young_modulus[0].detach().cpu().item())
                damping = float(decoded.damping_ratio[0].detach().cpu().item())

                proposals.append(
                    HandoverProposal(
                        object_id=object_id,
                        position_m=(float(pos[0]), float(pos[1]), float(pos[2])),
                        quat_wxyz=(
                            float(quat[0]),
                            float(quat[1]),
                            float(quat[2]),
                            float(quat[3]),
                        ),
                        linear_vel_mps=(float(vel[0]), float(vel[1]), float(vel[2])),
                        young_modulus=young_e,
                        damping_ratio=damping,
                        feasible=True,
                        source="flow_expert",
                    )
                )
        finally:
            if was_training:
                self.model.train()
        return proposals


def _primary_mode_for_sample(sample: SimTransSample) -> LayeredMode:
    """Pick the non-carrier physical mode for conditioning the flow expert."""
    for mode in sample.target_modes.values():
        if mode != LayeredMode.L1_CARRY:
            return mode
    return next(iter(sample.target_modes.values()))


def _encode_target_state(sample: SimTransSample, state_dim: int) -> list[float]:
    """Encode a SimTransSample's continuous handover state into an 11-D flow target."""
    log10_e_target = _inv_softplus(max(math.log10(max(sample.target_young_modulus, 1.0)), 1e-3))
    damping_target = _inv_softplus(max(sample.target_damping_ratio, 1e-3))
    base = [
        float(sample.target_handover_pos[0]),
        float(sample.target_handover_pos[1]),
        float(sample.target_handover_pos[2]),
        0.0,
        0.0,
        0.0,
        float(sample.target_handover_vel[0]),
        float(sample.target_handover_vel[1]),
        float(sample.target_handover_vel[2]),
        log10_e_target,
        damping_target,
    ]
    if state_dim > len(base):
        return base + [0.0] * (state_dim - len(base))
    return base[:state_dim]


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def save_flow_checkpoint(
    model: FlowMatchingPhysicsExpert,
    config: FlowExpertConfig,
    path: Path | str,
    *,
    loss_history: list[float] | None = None,
) -> None:
    """Save model weights and architecture for portable inference."""
    if model.config != config:
        raise ValueError("Checkpoint configuration must match the model configuration")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {"config": config.model_dump(), "state_dict": model.state_dict()}
    if loss_history is not None:
        payload["loss_history"] = loss_history
    torch.save(payload, path)


def load_flow_checkpoint(
    path: Path | str, device: str = "cpu"
) -> tuple[FlowMatchingPhysicsExpert, FlowExpertConfig]:
    """Restore an evaluation-mode expert on the requested device."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = FlowExpertConfig.model_validate(payload["config"])
    model = FlowMatchingPhysicsExpert(config)
    model.load_state_dict(payload["state_dict"])
    return model.to(_resolve_device(device)).eval(), config


def train_flow_expert_steps(
    samples: list[SimTransSample],
    config: FlowExpertConfig,
    *,
    steps: int = 20,
    lr: float = 1e-3,
    token_corrupt_prob: float = 0.15,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[FlowMatchingPhysicsExpert, list[float]]:
    """Train FlowMatchingPhysicsExpert for `steps` updates with router-token corruption."""
    if not samples:
        raise ValueError("samples must be non-empty")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if not 0.0 <= token_corrupt_prob <= 1.0:
        raise ValueError(f"token_corrupt_prob must be in [0, 1], got {token_corrupt_prob}")

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    target_device = _resolve_device(device)
    active_samples = [s for s in samples if not s.is_ood_negative] or list(samples)
    torch.manual_seed(seed)
    gen = torch.Generator(device=target_device)
    gen.manual_seed(seed)

    model = FlowMatchingPhysicsExpert(config).to(target_device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    x1_all = torch.tensor(
        [_encode_target_state(s, config.state_dim) for s in active_samples],
        dtype=torch.float32,
        device=target_device,
    )
    cue_all = torch.tensor(
        [
            encode_cue_vector(
                s.cues,
                s.target_handover_pos,
                s.target_handover_vel,
                cue_dim=config.cue_dim,
            )
            for s in active_samples
        ],
        dtype=torch.float32,
        device=target_device,
    )
    mode_all = torch.tensor(
        [_MODE_TO_IDX[_primary_mode_for_sample(s)] for s in active_samples],
        dtype=torch.long,
        device=target_device,
    )
    tier_all = torch.tensor(
        [_TIER_TO_IDX[stiffness_tier_from_modulus(s.target_young_modulus)] for s in active_samples],
        dtype=torch.long,
        device=target_device,
    )

    num_active = len(active_samples)
    eff_batch = min(batch_size, num_active)
    num_modes = len(LayeredMode)
    num_tiers = len(StiffnessTier)
    loss_history: list[float] = []

    for _ in range(steps):
        idx = torch.randint(num_active, (eff_batch,), generator=gen, device=target_device)
        x1_batch = x1_all[idx]
        cue_batch = cue_all[idx] + 0.02 * torch.randn(
            (eff_batch, config.cue_dim), generator=gen, device=target_device
        )
        mode_batch = mode_all[idx]
        tier_batch = tier_all[idx]

        if token_corrupt_prob > 0.0:
            corrupt_mode = (
                torch.rand(eff_batch, generator=gen, device=target_device) < token_corrupt_prob
            )
            corrupt_tier = (
                torch.rand(eff_batch, generator=gen, device=target_device) < token_corrupt_prob
            )
            rand_modes = torch.randint(
                0, num_modes, (eff_batch,), generator=gen, device=target_device
            )
            rand_tiers = torch.randint(
                0, num_tiers, (eff_batch,), generator=gen, device=target_device
            )
            mode_batch = torch.where(corrupt_mode, rand_modes, mode_batch)
            tier_batch = torch.where(corrupt_tier, rand_tiers, tier_batch)

        cond = FlowCondition(
            cue_features=cue_batch,
            mode_ids=mode_batch,
            stiffness_ids=tier_batch,
        )
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_flow_loss(x1_batch, cond, generator=gen)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        loss_history.append(float(loss.item()))

    return model, loss_history
