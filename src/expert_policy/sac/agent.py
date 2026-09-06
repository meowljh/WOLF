"""SAC agent with automatic entropy tuning and twin Q-networks.

Supports both GMMPolicy (K=4 components, Gumbel-Softmax ST) and GaussianPolicy.
The predict() method mirrors the SB3 SAC interface for compatibility with
collect_diffuser_dataset.py.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import torch
import torch.nn.functional as F

from src.expert_policy.sac.networks import GaussianPolicy, GMMPolicy, QNetwork


class SACAgent:

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        policy_type: str = "gmm",
        hidden_dim: int = 256,
        n_components: int = 4,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: float | None = None,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.policy_type = policy_type
        self.gamma = gamma
        self.tau = tau
        self.device = device
        self.target_entropy = float(target_entropy if target_entropy is not None else -action_dim)

        if policy_type == "gmm":
            self.policy = GMMPolicy(obs_dim, action_dim, hidden_dim, n_components).to(device)
        else:
            self.policy = GaussianPolicy(obs_dim, action_dim, hidden_dim).to(device)

        self.q_network = QNetwork(obs_dim, action_dim, hidden_dim).to(device)
        self.q_target = copy.deepcopy(self.q_network).to(device)
        for p in self.q_target.parameters():
            p.requires_grad_(False)

        # log_alpha as a learnable scalar (auto entropy tuning)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    def set_gumbel_tau(self, tau: float) -> None:
        """Anneal Gumbel-Softmax temperature for GMMPolicy (no-op for Gaussian)."""
        if isinstance(self.policy, GMMPolicy):
            self.policy.set_gumbel_tau(tau)

    # ------------------------------------------------------------------
    # Interaction

    @property
    def alpha(self) -> float:
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def select_action(self, obs_flat: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.FloatTensor(obs_flat).unsqueeze(0).to(self.device)
        action, _ = self.policy.get_action(obs_t, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy()

    def predict(self, obs_flat: np.ndarray, deterministic: bool = True):
        """SB3-compatible interface used by collect_diffuser_dataset.py."""
        return self.select_action(obs_flat, deterministic=deterministic), None

    # ------------------------------------------------------------------
    # Training step

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = batch["obs"]
        next_obs = batch["next_obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        dones = batch["dones"]

        # --- Target Q ---
        with torch.no_grad():
            next_actions, next_log_prob = self.policy(next_obs)
            q1_next, q2_next = self.q_target(next_obs, next_actions)
            q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_prob
            q_target_val = rewards + self.gamma * (1.0 - dones) * q_next

        # --- Q update ---
        q1, q2 = self.q_network(obs, actions)
        q_loss = F.mse_loss(q1, q_target_val) + F.mse_loss(q2, q_target_val)
        self.q_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.q_opt.step()

        # --- Policy update ---
        new_actions, log_prob = self.policy(obs)
        q1_pi, q2_pi = self.q_network(obs, new_actions)
        policy_loss = (self.log_alpha.exp().detach() * log_prob - torch.min(q1_pi, q2_pi)).mean()
        self.policy_opt.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.policy_opt.step()

        # --- Alpha update ---
        alpha_loss = (-self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # --- Soft target update ---
        with torch.no_grad():
            for p, p_t in zip(self.q_network.parameters(), self.q_target.parameters()):
                p_t.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {
            "q_loss": q_loss.item(),
            "policy_loss": policy_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha,
        }

    # ------------------------------------------------------------------
    # Persistence

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(
            {
                "policy_type": self.policy_type,
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "policy": self.policy.state_dict(),
                "q_network": self.q_network.state_dict(),
                "q_target": self.q_target.state_dict(),
                "log_alpha": self.log_alpha.item(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "SACAgent":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        agent = cls(
            obs_dim=ckpt["obs_dim"],
            action_dim=ckpt["action_dim"],
            policy_type=ckpt.get("policy_type", "gmm"),
            device=device,
        )
        agent.policy.load_state_dict(ckpt["policy"])
        agent.q_network.load_state_dict(ckpt["q_network"])
        agent.q_target.load_state_dict(ckpt["q_target"])
        agent.log_alpha = torch.tensor([ckpt["log_alpha"]], requires_grad=True, device=device)
        return agent
