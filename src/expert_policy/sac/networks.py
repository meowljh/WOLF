"""Policy and Q-network architectures for SAC.

Two policy types:
  GaussianPolicy  — single diagonal Gaussian, tanh-squashed (standard SAC)
  GMMPolicy       — K-component Gaussian mixture, tanh-squashed (default K=4)

Both expose the same interface:
  forward(obs)                   -> (action, log_prob)   differentiable
  get_action(obs, deterministic) -> (action, log_prob|None)

QNetwork provides twin Q1/Q2 in a single module.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
_LOG2 = math.log(2.0)


def _mlp(in_dim: int, hidden_dim: int, hidden_layers: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(hidden_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    return nn.Sequential(*layers)


def _tanh_log_det(u: torch.Tensor) -> torch.Tensor:
    """Sum of log |d tanh(u)/du| = sum of log(1 - tanh²(u)), numerically stable."""
    return (2.0 * (_LOG2 - u - F.softplus(-2.0 * u))).sum(dim=-1)


# ---------------------------------------------------------------------------
# Gaussian policy
# ---------------------------------------------------------------------------

class GaussianPolicy(nn.Module):
    """Single diagonal-Gaussian policy with tanh squashing."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.trunk = _mlp(obs_dim, hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def _pre_tanh(self, obs: torch.Tensor):
        h = self.trunk(obs)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std.exp()

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self._pre_tanh(obs)
        dist = Normal(mean, std)
        u = dist.rsample()
        action = torch.tanh(u)
        log_prob = dist.log_prob(u).sum(-1) - _tanh_log_det(u)
        return action, log_prob

    def get_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if deterministic:
            mean, _ = self._pre_tanh(obs)
            return torch.tanh(mean), None
        action, log_prob = self(obs)
        return action, log_prob


# ---------------------------------------------------------------------------
# GMM policy
# ---------------------------------------------------------------------------

class GMMPolicy(nn.Module):
    """K-component Gaussian Mixture Policy with tanh squashing.

    Component selection uses Gumbel-Softmax Straight-Through (ST-GS):
      - Forward pass: hard one-hot ≈ discrete component sample
      - Backward pass: soft Gumbel relaxation — gradient reaches ALL components
        (means, stds, mixing logits) through Q-value loss, not just the selected one.

    This fixes the mode-collapse issue of plain Categorical.sample(), where only
    the selected component receives Q-value gradient; all others freeze.

    Temperature schedule: anneal self.gumbel_tau from tau_start → tau_end during
    training by calling set_gumbel_tau() each eval step.  Higher tau = softer
    (better gradient flow); lower tau = harder (sharper component selection).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        n_components: int = 4,
        gumbel_tau: float = 1.0,
    ):
        super().__init__()
        self.n_components = n_components
        self.action_dim = action_dim
        self.gumbel_tau = gumbel_tau

        self.trunk = _mlp(obs_dim, hidden_dim)
        self.logits_head = nn.Linear(hidden_dim, n_components)
        self.mean_head = nn.Linear(hidden_dim, n_components * action_dim)
        self.log_std_head = nn.Linear(hidden_dim, n_components * action_dim)

    def set_gumbel_tau(self, tau: float) -> None:
        self.gumbel_tau = float(tau)

    def _heads(self, obs: torch.Tensor):
        B = obs.shape[0]
        K, D = self.n_components, self.action_dim
        h = self.trunk(obs)
        logits = self.logits_head(h)                                          # (B, K)
        means = self.mean_head(h).view(B, K, D)                               # (B, K, D)
        log_stds = self.log_std_head(h).view(B, K, D).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return logits, means, log_stds

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, means, log_stds = self._heads(obs)
        stds = log_stds.exp()

        # Gumbel-Softmax Straight-Through: hard one-hot forward, soft backward.
        # Gradient flows to ALL components' means/stds and to mixing logits.
        w = F.gumbel_softmax(logits, tau=self.gumbel_tau, hard=True)  # (B, K)
        mean_k = (w.unsqueeze(-1) * means).sum(1)   # (B, D)
        std_k  = (w.unsqueeze(-1) * stds).sum(1)    # (B, D)

        # Reparameterized pre-tanh sample from selected component
        u = mean_k + std_k * torch.randn_like(mean_k)
        action = torch.tanh(u)

        # Full mixture log-prob at sample u (correct mixture density at tanh(u))
        log_pi = F.log_softmax(logits, dim=-1)                    # (B, K)
        log_comp = Normal(means, stds).log_prob(
            u.unsqueeze(1).expand_as(means)
        ).sum(-1)                                                  # (B, K)
        log_prob_mix = torch.logsumexp(log_pi + log_comp, dim=-1)  # (B,)
        log_prob = log_prob_mix - _tanh_log_det(u)

        return action, log_prob

    def get_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if deterministic:
            logits, means, _ = self._heads(obs)
            best_k = logits.argmax(-1)
            mean_k = means[torch.arange(obs.shape[0]), best_k]
            return torch.tanh(mean_k), None
        action, log_prob = self(obs)
        return action, log_prob


# ---------------------------------------------------------------------------
# Twin Q-network
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """Twin Q1/Q2 in one module to share optimizer."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        sa_dim = obs_dim + action_dim
        self.q1_trunk = _mlp(sa_dim, hidden_dim)
        self.q1_head = nn.Linear(hidden_dim, 1)
        self.q2_trunk = _mlp(sa_dim, hidden_dim)
        self.q2_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([obs, action], dim=-1)
        q1 = self.q1_head(self.q1_trunk(sa)).squeeze(-1)
        q2 = self.q2_head(self.q2_trunk(sa)).squeeze(-1)
        return q1, q2
