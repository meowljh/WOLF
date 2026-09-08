"""Per-joint SO(3) token diffuser for SMPL-like observation representations.

Replaces the flat (H, step_dim) tokenisation in TrajectoryDiffuser with a
(H, N_joints) 2-D token grid.  Each anatomical joint / extra field becomes
its own token, allowing the model to express joint-joint interactions and
enabling attention-weight interpretation: "which joints attend to the goal?"

Architecture
------------
  Input : x_tau (B, H, step_dim)  — flat, same format as TrajectoryDiffuser
  Split : per-joint slices + action, project each to hidden_dim
  Stack : (B, H, N_tokens, hidden_dim)   where N_tokens = N_joints + 1
  Flatten: (B, H*N_tokens, hidden_dim)
  Blocks : AdaLNBlock with cross-attention (Q=joint tokens, K/V=goal tokens)
  Reshape: (B, H, N_tokens, hidden_dim)
  Output : per-joint linear → (B, H, step_dim)

Cross-attention weights (available via extract_joint_attention) give a
N_joints × n_obs_tokens matrix per horizon step that can be read as
"which joints are most relevant to reaching the goal".

Interface compatibility
-----------------------
  forward(x_tau, tau, z_t) → (B, H, step_dim)   -- same as TrajectoryDiffuser
  split(x)                  → (q_hat, actions)    -- same as TrajectoryDiffuser
"""

from __future__ import annotations

import math
from typing import Protocol

import torch
import torch.nn as nn

from .trajectory_diffusion import AdaLNBlock, sinusoidal_embedding


class _TokenSpec(Protocol):
    """Duck-type protocol: anything with .ambient_dim and .name."""

    @property
    def ambient_dim(self) -> int: ...
    @property
    def name(self) -> str: ...


class JointTokenDiffuser(nn.Module):
    """Per-joint token diffuser over a SMPL-like q representation.

    Args:
        horizon       : H, planning horizon.
        obs_dim       : dimension of z_t (observation + goal).
        token_specs   : ordered list of JointGroup / ExtraField objects from
                        a KinematicsConfig.  Determines how step_dim is split.
        action_dim    : number of action dimensions appended after q tokens.
        hidden_dim    : transformer width.
        depth         : number of AdaLN blocks.
        num_heads     : multi-head attention heads.
        n_obs_tokens  : number of context tokens z_t is projected into.
    """

    def __init__(
        self,
        horizon: int,
        obs_dim: int,
        token_specs: list,       # list[JointGroup | ExtraField]
        action_dim: int,
        hidden_dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        n_obs_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.n_obs_tokens = n_obs_tokens
        self.token_specs = token_specs

        self.n_joints = len(token_specs)
        self.n_tokens = self.n_joints + 1  # +1 for action token

        # Compute step_dim from specs
        self.q_ambient_dim = sum(s.ambient_dim for s in token_specs)
        self.action_dim = action_dim
        self.step_dim = self.q_ambient_dim + action_dim

        # Per-joint input projections (variable ambient_dim → hidden_dim)
        self.token_projs = nn.ModuleList([
            nn.Linear(s.ambient_dim, hidden_dim) for s in token_specs
        ])
        self.action_proj = nn.Linear(action_dim, hidden_dim)

        # 2D positional embedding: (1, horizon, n_tokens, hidden_dim)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, horizon, self.n_tokens, hidden_dim)
        )
        nn.init.normal_(self.pos_embed, std=0.02)

        # Goal context projection: z_t → (n_obs_tokens, hidden_dim)
        self.obs_proj = nn.Linear(obs_dim, n_obs_tokens * hidden_dim)

        # AdaLN conditioning: diffusion timestep + goal
        cond_dim = hidden_dim
        self.time_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.z_cond_mlp = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Transformer blocks (cross-attention: joint tokens Q, goal K/V)
        self.blocks = nn.ModuleList([
            AdaLNBlock(hidden_dim, num_heads, cond_dim, use_cross_attn=True)
            for _ in range(depth)
        ])

        # Final norm + adaLN modulation
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.final_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(cond_dim, 2 * hidden_dim)
        )
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)

        # Per-joint output projections
        self.out_projs = nn.ModuleList([
            nn.Linear(hidden_dim, s.ambient_dim) for s in token_specs
        ])
        self.action_out = nn.Linear(hidden_dim, action_dim)
        nn.init.zeros_(self.action_out.weight)
        nn.init.zeros_(self.action_out.bias)
        for proj in self.out_projs:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split_tokens(
        self, x_tau: torch.Tensor
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Split (B, H, step_dim) → [per-joint (B,H,d)] + action (B,H,action_dim)."""
        parts: list[torch.Tensor] = []
        offset = 0
        for spec in self.token_specs:
            d = spec.ambient_dim
            parts.append(x_tau[..., offset: offset + d])
            offset += d
        action = x_tau[..., offset:]
        return parts, action

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        z_t: torch.Tensor,
        success: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict epsilon / velocity, same shape as input x_tau.

        Args:
            x_tau : (B, H, step_dim)
            tau   : (B,) integer diffusion timestep
            z_t   : (B, obs_dim) conditioning vector
        Returns:
            (B, H, step_dim)
        """
        B, H, _ = x_tau.shape

        # 1. Split and project each token
        joint_parts, action_part = self._split_tokens(x_tau)

        token_list: list[torch.Tensor] = []
        for part, proj in zip(joint_parts, self.token_projs):
            token_list.append(proj(part))          # (B, H, hidden_dim)
        token_list.append(self.action_proj(action_part))  # (B, H, hidden_dim)

        # 2. Stack → (B, H, n_tokens, hidden_dim) + pos embed
        h = torch.stack(token_list, dim=2)         # (B, H, n_tokens, hidden_dim)
        h = h + self.pos_embed                     # broadcast over batch

        # 3. Flatten H×N_tokens for transformer
        h = h.reshape(B, H * self.n_tokens, self.hidden_dim)

        # 4. Goal context (cross-attention K/V)
        obs_tokens = self.obs_proj(z_t).view(B, self.n_obs_tokens, self.hidden_dim)

        # 5. AdaLN conditioning
        t_cond = self.time_mlp(sinusoidal_embedding(tau, self.hidden_dim))
        z_cond = self.z_cond_mlp(z_t)
        cond = t_cond + z_cond

        # 6. Transformer blocks
        for block in self.blocks:
            h = block(h, cond, context=obs_tokens)

        # 7. Final adaLN modulation
        shift, scale = self.final_modulation(cond).chunk(2, dim=-1)
        h = AdaLNBlock._modulate(self.final_norm(h), shift, scale)

        # 8. Reshape back to (B, H, n_tokens, hidden_dim)
        h = h.reshape(B, H, self.n_tokens, self.hidden_dim)

        # 9. Per-joint output projections
        out_parts: list[torch.Tensor] = []
        for i, out_proj in enumerate(self.out_projs):
            out_parts.append(out_proj(h[:, :, i, :]))      # (B, H, spec.ambient_dim)
        out_parts.append(self.action_out(h[:, :, -1, :]))  # (B, H, action_dim)

        return torch.cat(out_parts, dim=-1)

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split (B, H, step_dim) → (q_hat, actions).  Same API as TrajectoryDiffuser."""
        return x[..., : self.q_ambient_dim], x[..., self.q_ambient_dim :]

    # ------------------------------------------------------------------
    # Attention extraction for interpretability
    # ------------------------------------------------------------------

    @torch.no_grad()
    def extract_joint_attention(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        z_t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute cross-attention weights from the last transformer block.

        Returns:
            attn_weights: (B, H, n_joints+1, n_obs_tokens)
                attn_weights[b, h, j, :] = "how much joint j at horizon step h
                attends to the goal context"

        Call during evaluation only; not part of the training graph.
        """
        B, H, _ = x_tau.shape

        joint_parts, action_part = self._split_tokens(x_tau)
        token_list = [proj(p) for p, proj in zip(joint_parts, self.token_projs)]
        token_list.append(self.action_proj(action_part))

        h = torch.stack(token_list, dim=2) + self.pos_embed
        h = h.reshape(B, H * self.n_tokens, self.hidden_dim)

        obs_tokens = self.obs_proj(z_t).view(B, self.n_obs_tokens, self.hidden_dim)

        t_cond = self.time_mlp(sinusoidal_embedding(tau, self.hidden_dim))
        z_cond = self.z_cond_mlp(z_t)
        cond = t_cond + z_cond

        # Run all blocks except the last
        for block in self.blocks[:-1]:
            h = block(h, cond, context=obs_tokens)

        # Last block: extract cross-attention weights
        last_block = self.blocks[-1]
        mod_params = last_block.adaLN_modulation(cond)
        (_, _, _,
         shift_ca, scale_ca, _,
         _, _, _) = mod_params.chunk(9, dim=-1)

        h_ca = AdaLNBlock._modulate(last_block.norm_ca(h), shift_ca, scale_ca)
        _, attn_w = last_block.cross_attn(
            h_ca, obs_tokens, obs_tokens,
            need_weights=True, average_attn_weights=True,
        )
        # attn_w: (B, H*n_tokens, n_obs_tokens)
        attn_w = attn_w.reshape(B, H, self.n_tokens, self.n_obs_tokens)
        return attn_w

    @property
    def joint_names(self) -> list[str]:
        """Token names in q order (for axis labels in attention heatmaps)."""
        return [s.name for s in self.token_specs] + ["action"]


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def make_joint_token_diffuser(
    task_key: str,
    horizon: int,
    obs_dim: int,
    action_dim: int,
    hidden_dim: int = 256,
    depth: int = 4,
    num_heads: int = 4,
    n_obs_tokens: int = 4,
) -> JointTokenDiffuser:
    """Construct a JointTokenDiffuser for task_key using the registered KinematicsConfig."""
    from src.kinematics import get_kinematics_config

    cfg = get_kinematics_config(task_key)
    if cfg is None:
        raise ValueError(
            f"No KinematicsConfig registered for task {task_key!r}. "
            f"Add it to src/kinematics/task_registry.py."
        )
    all_specs = list(cfg.groups) + list(cfg.extra_fields)
    return JointTokenDiffuser(
        horizon=horizon,
        obs_dim=obs_dim,
        token_specs=all_specs,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        depth=depth,
        num_heads=num_heads,
        n_obs_tokens=n_obs_tokens,
    )
