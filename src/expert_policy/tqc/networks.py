"""Quantile critic for TQC (Truncated Quantile Critics).

Reference: Kuznetsov et al. (2020) "Controlling Overestimation Bias with Truncated
Mixture of Continuous Distributional Quantile Critics".
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.expert_policy.sac.networks import _mlp


class QuantileCritic(nn.Module):
    """n_critics independent quantile heads, each mapping (s, a) → n_quantiles values.

    forward() returns shape (batch, n_critics, n_quantiles).
    The caller sorts/truncates along the last two dims for the TQC Bellman target.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        n_critics: int = 2,
        n_quantiles: int = 25,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.n_critics = n_critics
        self.n_quantiles = n_quantiles
        sa_dim = obs_dim + action_dim

        self.trunks = nn.ModuleList(
            [_mlp(sa_dim, hidden_dim) for _ in range(n_critics)]
        )
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_dim, n_quantiles) for _ in range(n_critics)]
        )

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        sa = torch.cat([obs, action], dim=-1)
        # (batch, n_critics, n_quantiles)
        return torch.stack(
            [head(trunk(sa)) for trunk, head in zip(self.trunks, self.heads)],
            dim=1,
        )
