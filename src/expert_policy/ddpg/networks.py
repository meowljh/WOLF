"""Deterministic policy for DDPG/TD3."""

from __future__ import annotations

import torch
import torch.nn as nn


class DeterministicPolicy(nn.Module):
    """Deterministic actor with LayerNorm: obs → action in [-1, 1].

    LayerNorm after each hidden layer prevents pre-tanh activation explosion,
    which causes the policy to become state-blind (a known DDPG failure mode).
    Matches the OpenAI baselines DDPG+HER implementation (Plappert 2018).
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
