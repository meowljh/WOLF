"""The single learned component in WOLF (README Section 3.1): a Diffuser-style
(Janner et al., 2022) joint state-action trajectory denoiser

    eps_theta(x_tau, tau, z_t)

where x = (q_hat_{t+1}, a_t, ..., q_hat_{t+H}, a_{t+H-1}) and z_t is the current
real observation (dual conditioning: AdaLN + cross-attention or token prepend).

Conditioning design
-------------------
z_t conditions the model via two complementary paths:

  1. AdaLN (primary): z_t -> z_cond_mlp -> z_cond, combined with t_cond.
     Every block, every token receives z directly as a shift/scale signal.

  2. Cross-attention (use_cross_attn=True, recommended):
     z_t -> obs_proj -> n_obs_tokens context tokens used as K and V.
     Each trajectory token acts as Q and selectively attends to goal context.
     This cleanly separates "what the trajectory wants to know" (Q) from
     "what the goal offers" (K/V), matching the standard SD/DiT pattern.

     Token prepend (use_cross_attn=False, legacy default):
     obs_tokens prepended to the trajectory sequence, processed with full
     self-attention. Simpler but mixes goal and trajectory tokens.

The diffusion timestep tau also conditions each block via AdaLN.

q dimensions are per-task (see envs/task_specs.py):
  Fetch:          q_ambient_dim=5,  action_dim=4
  Shadow Hand:    q_ambient_dim=31, action_dim=20
  Adroit Pen:     q_ambient_dim=30, action_dim=24
  Franka Kitchen: q_ambient_dim=30, action_dim=9

The diffuser always operates in the AMBIENT state space (R^q_ambient_dim) --
including SO(3) components stored as flat quaternions (R^4). Manifold structure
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
    """DiT-style adaLN-Zero block.

    When use_cross_attn=True the block follows the SD3/DiT structure:
        self-attention  (Q=K=V=trajectory, temporal coherence)
        cross-attention (Q=trajectory, K=V=goal context)
        MLP

    Each sub-layer has its own adaLN shift/scale/gate, giving 9*hidden_dim
    modulation parameters total (vs 6 in the legacy self-attention-only block).

    When use_cross_attn=False the block is unchanged from the original
    (self-attention + MLP, 6 modulation parameters).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        cond_dim: int,
        use_cross_attn: bool = False,
    ):
        super().__init__()
        self.use_cross_attn = use_cross_attn

        # --- self-attention ---
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)

        # --- cross-attention (goal as K/V, trajectory as Q) ---
        if use_cross_attn:
            self.norm_ca = nn.LayerNorm(hidden_dim, elementwise_affine=False)
            self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)

        # --- MLP ---
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )

        # adaLN modulation: 9 params when cross-attn enabled, 6 otherwise.
        n_mod = 9 if use_cross_attn else 6
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, n_mod * hidden_dim),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x:       (batch, seq_len, hidden_dim) -- trajectory tokens
            cond:    (batch, cond_dim)             -- AdaLN conditioning (tau + z)
            context: (batch, n_ctx, hidden_dim)    -- goal tokens for K/V (cross-attn only)
        """
        if self.use_cross_attn:
            (shift_sa, scale_sa, gate_sa,
             shift_ca, scale_ca, gate_ca,
             shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(cond).chunk(9, dim=-1)
        else:
            shift_sa, scale_sa, gate_sa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(cond).chunk(6, dim=-1)
            )

        # self-attention
        h = self._modulate(self.norm1(x), shift_sa, scale_sa)
        sa_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + gate_sa.unsqueeze(1) * sa_out

        # cross-attention: Q=trajectory, K=V=goal context
        if self.use_cross_attn and context is not None:
            h = self._modulate(self.norm_ca(x), shift_ca, scale_ca)
            ca_out, _ = self.cross_attn(h, context, context, need_weights=False)
            x = x + gate_ca.unsqueeze(1) * ca_out

        # MLP
        h = self._modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x


class TrajectoryDiffuser(nn.Module):
    """Predicts epsilon over a length-H sequence of (q_hat, a) pairs.

    Goal conditioning:
      use_cross_attn=True  -- z_t -> obs_proj -> context tokens passed as K/V
                              to cross-attention in each block; trajectory tokens
                              attend to goal via Q. Self-attention covers only
                              trajectory tokens (clean separation).
      use_cross_attn=False -- legacy: obs_tokens prepended to trajectory sequence,
                              full self-attention over the mixed sequence.

    Args:
        horizon:           H, the planning horizon.
        obs_dim:           dimensionality of z_t (observation + goal).
        q_ambient_dim:     ambient dimension of the tracked state q.
        action_dim:        dimension of the action vector.
        hidden_dim, depth, num_heads: transformer size.
        n_obs_tokens:      number of goal context tokens z_t is projected to.
        use_cross_attn:    if True, use cross-attention for goal conditioning.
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
        use_cross_attn: bool = False,
        condition_on_success: bool = False,
    ):
        super().__init__()
        self.horizon = horizon
        self.q_ambient_dim = q_ambient_dim
        self.action_dim = action_dim
        self.step_dim = q_ambient_dim + action_dim
        self.hidden_dim = hidden_dim
        self.n_obs_tokens = n_obs_tokens
        self.use_cross_attn = use_cross_attn
        self.condition_on_success = condition_on_success

        # Trajectory token projection
        self.input_proj = nn.Linear(self.step_dim, hidden_dim)

        # Goal context projection: z_t -> (n_obs_tokens, hidden_dim)
        self.obs_proj = nn.Linear(obs_dim, n_obs_tokens * hidden_dim)

        # Optional success token (Decision-Diffuser)
        if condition_on_success:
            self.success_embed = nn.Embedding(2, hidden_dim)

        if use_cross_attn:
            # Trajectory-only positional embedding (no obs prefix in sequence)
            self.pos_embed = nn.Parameter(torch.zeros(1, horizon, hidden_dim))
        else:
            # Legacy: positional embedding covers obs prefix + trajectory
            n_ctx = n_obs_tokens + (1 if condition_on_success else 0)
            self.n_ctx = n_ctx
            self.pos_embed = nn.Parameter(torch.zeros(1, n_ctx + horizon, hidden_dim))
        nn.init.normal_(self.pos_embed, std=0.02)

        # AdaLN conditioning: tau and z_t combined into a single cond vector.
        cond_dim = hidden_dim
        self.time_mlp   = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.z_cond_mlp = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList([
            AdaLNBlock(hidden_dim, num_heads, cond_dim, use_cross_attn=use_cross_attn)
            for _ in range(depth)
        ])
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

        # Goal context tokens: (batch, n_obs_tokens, hidden_dim)
        obs_tokens = self.obs_proj(z_t).view(batch, self.n_obs_tokens, self.hidden_dim)

        # AdaLN conditioning: tau + z_t
        t_cond = self.time_mlp(sinusoidal_embedding(tau, self.hidden_dim))
        z_cond = self.z_cond_mlp(z_t)
        cond   = t_cond + z_cond

        if self.use_cross_attn:
            # Trajectory tokens only in the sequence; goal goes to cross-attention
            h = self.input_proj(x_tau) + self.pos_embed   # (batch, H, hidden_dim)
            context = obs_tokens                           # (batch, n_obs_tokens, hidden_dim)

            for block in self.blocks:
                h = block(h, cond, context=context)

            h_traj = h  # (batch, H, hidden_dim)

        else:
            # Legacy: obs_tokens prepended to trajectory sequence
            parts: list[torch.Tensor] = [obs_tokens]
            if self.condition_on_success:
                if success is None:
                    raise ValueError("condition_on_success=True requires a `success` tensor")
                parts.append(self.success_embed(success.long()).unsqueeze(1))
            parts.append(self.input_proj(x_tau))

            h = torch.cat(parts, dim=1) + self.pos_embed  # (batch, n_ctx + H, hidden_dim)

            for block in self.blocks:
                h = block(h, cond)  # context=None -> no cross-attn

            h_traj = h[:, self.n_ctx:]  # (batch, H, hidden_dim)

        shift, scale = self.final_modulation(cond).chunk(2, dim=-1)
        h_traj = AdaLNBlock._modulate(self.final_norm(h_traj), shift, scale)
        return self.output_proj(h_traj)

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Splits (batch, horizon, step_dim) -> (q_hat, actions)."""
        return x[..., : self.q_ambient_dim], x[..., self.q_ambient_dim :]
