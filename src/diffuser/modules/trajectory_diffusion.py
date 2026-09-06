"""The single learned component in WOLF (README Section 3.1): a Diffuser-style
(Janner et al., 2022) joint state-action trajectory denoiser

    eps_theta(x_tau, tau, z_t)

where x = (q_hat_{t+1}, a_t, ..., q_hat_{t+H}, a_{t+H-1}) and z_t is the current
real observation (dual conditioning: AdaLN + token prepend).

Conditioning design
-------------------
z_t conditions the model via two complementary paths:

  1. AdaLN (primary): z_t → z_cond_mlp → z_cond, combined with t_cond (= t_cond + z_cond).
     Every block, every token receives z directly as a shift/scale signal — same mechanism
     used for τ conditioning.  No attention-pattern learning required.

  2. Token prepend (supplementary): z_t → obs_proj → n_obs_tokens context tokens prepended
     to the trajectory sequence.  Self-attention lets trajectory tokens attend to this
     richer goal context.

The diffusion timestep τ also conditions each block via AdaLN.

q dimensions are per-task (see envs/task_specs.py):
  Fetch:          q_ambient_dim=5,  action_dim=4
  Shadow Hand:    q_ambient_dim=31, action_dim=20
  Adroit Pen:     q_ambient_dim=30, action_dim=24
  Franka Kitchen: q_ambient_dim=30, action_dim=9

The diffuser always operates in the AMBIENT state space (ℝ^q_ambient_dim) —
including SO(3) components stored as flat quaternions (ℝ^4).  Manifold structure
is handled entirely at test time by the guidance pipeline (correction/manifold.py).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# Fetch-specific defaults kept for backward compatibility with existing scripts
# that import these module-level constants directly.
Q_DIM = 5       # grip_pos(3) + gripper_state(2)
ACTION_DIM = 4  # dx, dy, dz, gripper_ctrl
STEP_DIM = Q_DIM + ACTION_DIM


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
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
    """DiT-style adaLN-Zero block conditioned on diffusion timestep τ."""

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
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond).chunk(6, dim=-1)
        )
        h = self._modulate(self.norm1(x), shift_attn, scale_attn)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_attn.unsqueeze(1) * attn_out
        h = self._modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x


class TrajectoryDiffuser(nn.Module):
    """Predicts epsilon over a length-H sequence of (q_hat, a) pairs.

    z_t is projected to n_obs_tokens context tokens and prepended to the noisy
    trajectory sequence.  Self-attention lets each trajectory token attend directly
    to observation/goal context.  τ conditions each block via AdaLN only.

    Args:
        horizon:           H, the planning horizon.
        obs_dim:           dimensionality of z_t (observation + goal).
        q_ambient_dim:     ambient dimension of the tracked state q.
                           Defaults to 5 (Fetch) for backward compatibility.
        action_dim:        dimension of the action vector.
                           Defaults to 4 (Fetch) for backward compatibility.
        hidden_dim, depth, num_heads: transformer size.
        n_obs_tokens:      number of context tokens z_t is projected to (default 1).
        condition_on_success: Decision-Diffuser-style binary flag (README Section 4).
    """

    def __init__(
        self,
        horizon: int,
        obs_dim: int,
        q_ambient_dim: int = Q_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        n_obs_tokens: int = 1,
        condition_on_success: bool = False,
    ):
        super().__init__()
        self.horizon = horizon
        self.q_ambient_dim = q_ambient_dim
        self.action_dim = action_dim
        self.step_dim = q_ambient_dim + action_dim
        self.hidden_dim = hidden_dim
        self.n_obs_tokens = n_obs_tokens
        self.condition_on_success = condition_on_success

        # Trajectory token projection
        self.input_proj = nn.Linear(self.step_dim, hidden_dim)

        # Observation token projection: z_t → (n_obs_tokens, hidden_dim)
        self.obs_proj = nn.Linear(obs_dim, n_obs_tokens * hidden_dim)

        # Optional success token (Decision-Diffuser)
        if condition_on_success:
            self.success_embed = nn.Embedding(2, hidden_dim)

        # n_ctx: number of prefix (non-trajectory) tokens in the sequence
        self.n_ctx = n_obs_tokens + (1 if condition_on_success else 0)
        total_len = self.n_ctx + horizon
        self.pos_embed = nn.Parameter(torch.zeros(1, total_len, hidden_dim))
        nn.init.normal_(self.pos_embed, std=0.02)

        # Conditioning via AdaLN: τ and z_t are combined into a single cond vector.
        # z_cond_mlp maps normalized z_t → same space as t_cond so they can be added.
        cond_dim = hidden_dim
        self.time_mlp   = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.z_cond_mlp = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList(
            [AdaLNBlock(hidden_dim, num_heads, cond_dim) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * hidden_dim))
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        self.output_proj = nn.Linear(hidden_dim, self.step_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        z_t: torch.Tensor,
        success: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns predicted epsilon, same shape as x_tau: (batch, horizon, step_dim)."""
        batch = x_tau.shape[0]

        # Observation context tokens: (batch, n_obs_tokens, hidden_dim)
        obs_tokens = self.obs_proj(z_t).view(batch, self.n_obs_tokens, self.hidden_dim)

        # Build prefix: obs [+ success]
        parts: list[torch.Tensor] = [obs_tokens]
        if self.condition_on_success:
            if success is None:
                raise ValueError("condition_on_success=True requires a `success` tensor")
            parts.append(self.success_embed(success.long()).unsqueeze(1))

        # Trajectory tokens: (batch, H, hidden_dim)
        parts.append(self.input_proj(x_tau))

        # Concatenate and add positional embedding
        h = torch.cat(parts, dim=1) + self.pos_embed   # (batch, n_ctx + H, hidden_dim)

        # AdaLN conditioning: τ and z_t combined.
        # z_cond injects goal information directly into every block without requiring
        # the model to learn which tokens to attend to.
        t_cond = self.time_mlp(sinusoidal_embedding(tau, self.hidden_dim))
        z_cond = self.z_cond_mlp(z_t)
        cond   = t_cond + z_cond

        for block in self.blocks:
            h = block(h, cond)

        # Read only trajectory token outputs (last H positions)
        h_traj = h[:, self.n_ctx:]   # (batch, H, hidden_dim)

        shift, scale = self.final_modulation(cond).chunk(2, dim=-1)
        h_traj = AdaLNBlock._modulate(self.final_norm(h_traj), shift, scale)
        return self.output_proj(h_traj)

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Splits (batch, horizon, step_dim) -> (q_hat, actions)."""
        return x[..., : self.q_ambient_dim], x[..., self.q_ambient_dim :]
