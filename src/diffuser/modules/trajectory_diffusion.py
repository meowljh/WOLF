"""The single learned component in WOLF (README Section 3.1): a Diffuser-style
(Janner et al., 2022) joint state-action trajectory denoiser

    eps_theta(x_tau, tau, z_t)

where x = (q_hat_{t+1}, a_t, ..., q_hat_{t+H}, a_{t+H-1}) and z_t is the current real
observation (conditioning via adaLN). q = (grip_pos, gripper_state) in R^5 (Section
3.1); action in R^4 (Section 7). No reward model, critic, or dynamics-context
embedding - this is the only network trained anywhere in the project.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

Q_DIM = 5  # grip_pos(3) + gripper_state(2)
ACTION_DIM = 4  # dx, dy, dz, gripper_ctrl
STEP_DIM = Q_DIM + ACTION_DIM  # one (q_hat, a) pair per horizon step


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard transformer/DDPM sinusoidal timestep embedding. `t` is (batch,)
    integer diffusion steps; returns (batch, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb


class AdaLNBlock(nn.Module):
    """Transformer block conditioned on (diffusion timestep tau, current obs z_t)
    via adaLN - same conditioning pattern used throughout this project's history.

    DiT-style adaLN-Zero: `cond` produces per-block (shift, scale, gate) for both the
    attention and MLP sub-layers; the gates are initialized to zero so the block
    starts as an identity map and gradually learns to use the conditioning signal.
    """

    def __init__(self, hidden_dim: int, num_heads: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_dim),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            cond
        ).chunk(6, dim=-1)

        h = self._modulate(self.norm1(x), shift_attn, scale_attn)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_attn.unsqueeze(1) * attn_out

        h = self._modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x


class TrajectoryDiffuser(nn.Module):
    """Predicts epsilon over a length-H sequence of (q_hat, a) pairs."""

    def __init__(
        self,
        horizon: int,
        obs_dim: int,
        hidden_dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        condition_on_success: bool = False,
    ):
        """
        Args:
            horizon: H, the planning horizon (README Section 3.1).
            obs_dim: dimensionality of z_t (the current real observation used for
                adaLN conditioning - the full Fetch observation, not just q).
            condition_on_success: if True, additionally conditions on a binary
                success flag at training time, always set to 1 at sampling time
                (README Section 4, point 4 - the Decision-Diffuser-style alternative
                to hard-filtering the training dataset).
        """
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.condition_on_success = condition_on_success

        self.input_proj = nn.Linear(STEP_DIM, hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, horizon, hidden_dim))
        nn.init.normal_(self.pos_embed, std=0.02)

        self.time_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.obs_mlp = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.SiLU())
        cond_dim = hidden_dim
        self.cond_combine = nn.Linear(2 * hidden_dim, cond_dim)
        if condition_on_success:
            self.success_embed = nn.Embedding(2, hidden_dim)
            self.cond_combine = nn.Linear(3 * hidden_dim, cond_dim)

        self.blocks = nn.ModuleList(
            [AdaLNBlock(hidden_dim, num_heads, cond_dim) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * hidden_dim))
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        self.output_proj = nn.Linear(hidden_dim, STEP_DIM)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        z_t: torch.Tensor,
        success: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns predicted epsilon, same shape as x_tau: (batch, horizon, STEP_DIM)."""
        h = self.input_proj(x_tau) + self.pos_embed  # (batch, horizon, hidden_dim)

        t_emb = self.time_mlp(sinusoidal_embedding(tau, self.hidden_dim))
        o_emb = self.obs_mlp(z_t)
        cond_parts = [t_emb, o_emb]
        if self.condition_on_success:
            if success is None:
                raise ValueError("condition_on_success=True requires a `success` tensor")
            cond_parts.append(self.success_embed(success.long()))
        cond = self.cond_combine(torch.cat(cond_parts, dim=-1))

        for block in self.blocks:
            h = block(h, cond)

        shift, scale = self.final_modulation(cond).chunk(2, dim=-1)
        h = AdaLNBlock._modulate(self.final_norm(h), shift, scale)
        return self.output_proj(h)

    @staticmethod
    def split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Splits a (batch, horizon, STEP_DIM) tensor into (q_hat, actions)."""
        return x[..., :Q_DIM], x[..., Q_DIM:]
