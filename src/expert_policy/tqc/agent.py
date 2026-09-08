"""TQC agent: SAC actor + distributional quantile critics + top-d truncation.

Reference: Kuznetsov et al. (2020) "Controlling Overestimation Bias with Truncated
Mixture of Continuous Distributional Quantile Critics".

Same interface as SACAgent; drop-in for train_expert.py.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import torch
import torch.nn.functional as F

from src.expert_policy.sac.networks import GaussianPolicy
from src.expert_policy.tqc.networks import QuantileCritic


class TQCAgent:

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        n_critics: int = 2,
        n_quantiles: int = 25,
        top_quantiles_to_drop: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: float | None = None,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_critics = n_critics
        self.n_quantiles = n_quantiles
        self.top_quantiles_to_drop = top_quantiles_to_drop
        self.gamma = gamma
        self.tau = tau
        self.device = device
        self.target_entropy = float(
            target_entropy if target_entropy is not None else -action_dim
        )

        # Actor: SAC Gaussian (stochastic)
        self.policy = GaussianPolicy(obs_dim, action_dim, hidden_dim).to(device)

        # Distributional critics
        self.critic = QuantileCritic(
            obs_dim, action_dim, n_critics, n_quantiles, hidden_dim
        ).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        # Evenly-spaced quantile fractions τ_i ∈ (0,1)
        n = n_critics * n_quantiles
        taus = torch.arange(1, n + 1, device=device).float() / n - 0.5 / n
        self.register_buffer_taus = taus  # saved as attribute

    @property
    def alpha(self) -> float:
        return self.log_alpha.exp().item()

    # ------------------------------------------------------------------
    # Interaction (identical to SACAgent)

    @torch.no_grad()
    def select_action(
        self, obs_flat: np.ndarray, deterministic: bool = False
    ) -> np.ndarray:
        obs_t = torch.FloatTensor(obs_flat).unsqueeze(0).to(self.device)
        action, _ = self.policy.get_action(obs_t, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy()

    def predict(self, obs_flat: np.ndarray, deterministic: bool = True):
        return self.select_action(obs_flat, deterministic=deterministic), None

    # ------------------------------------------------------------------
    # Training

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = batch["obs"]
        next_obs = batch["next_obs"]
        actions = batch["actions"]
        rewards = batch["rewards"].unsqueeze(-1)      # (B, 1)
        dones = batch["dones"].unsqueeze(-1)

        B = obs.shape[0]
        drop = self.top_quantiles_to_drop  # per critic

        # --- TQC Bellman target ---
        with torch.no_grad():
            next_actions, next_log_prob = self.policy(next_obs)  # (B,)
            # Target Z: (B, n_critics, n_quantiles)
            z_target = self.critic_target(next_obs, next_actions)
            # Sort quantiles and drop top-d per critic → (B, n_critics, n_quantiles - drop)
            z_target_sorted, _ = z_target.sort(dim=-1)
            if drop > 0:
                z_target_sorted = z_target_sorted[:, :, :-drop]
            # Flatten critics: (B, n_critics * (n_quantiles - drop))
            n_kept = self.n_quantiles - drop
            z_target_flat = z_target_sorted.reshape(B, self.n_critics * n_kept)
            # Entropy-regularized target
            z_target_val = (
                rewards + self.gamma * (1.0 - dones) * z_target_flat
                - self.alpha * next_log_prob.unsqueeze(-1)
            )  # (B, n_critics * n_kept)

        # --- Critic (quantile Huber) update ---
        z_pred = self.critic(obs, actions)  # (B, n_critics, n_quantiles)
        # Reshape for pairwise broadcast:
        #   z_pred_2d: (B, n_c*n_q, 1)   — each predicted quantile as a row
        #   z_tgt_2d:  (B, 1, n_c*n_k)   — each target quantile as a column
        n_q_total = self.n_critics * self.n_quantiles
        n_kept = self.n_quantiles - drop
        n_k_total = self.n_critics * n_kept

        z_pred_2d = z_pred.reshape(B, n_q_total, 1)          # (B, n_c*n_q, 1)
        z_tgt_2d  = z_target_val.unsqueeze(1)                 # (B, 1, n_c*n_k)

        # Pairwise TD errors: (B, n_c*n_q, n_c*n_k)
        delta = z_tgt_2d - z_pred_2d

        # Quantile fractions τ aligned with z_pred ordering: (1, n_c*n_q, 1)
        taus = self.register_buffer_taus.to(self.device).unsqueeze(0).unsqueeze(-1)

        # Huber part: computed on the same pairwise delta
        huber = torch.where(
            delta.abs() < 1.0,
            0.5 * delta ** 2,
            delta.abs() - 0.5,
        )
        critic_loss = (torch.abs(taus - (delta < 0).float()) * huber).mean()

        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()

        # --- Actor update ---
        new_actions, log_prob = self.policy(obs)
        # Use mean of all quantiles for actor gradient
        q_val = self.critic(obs, new_actions).mean(dim=(1, 2))  # (B,)
        policy_loss = (self.log_alpha.exp().detach() * log_prob - q_val).mean()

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
            for p, p_t in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_t.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {
            "q_loss": critic_loss.item(),
            "policy_loss": policy_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha,
        }

    # ------------------------------------------------------------------
    # Persistence

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "n_critics": self.n_critics,
                "n_quantiles": self.n_quantiles,
                "top_quantiles_to_drop": self.top_quantiles_to_drop,
                "policy": self.policy.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.item(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "TQCAgent":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        agent = cls(
            obs_dim=ckpt["obs_dim"],
            action_dim=ckpt["action_dim"],
            n_critics=ckpt.get("n_critics", 2),
            n_quantiles=ckpt.get("n_quantiles", 25),
            top_quantiles_to_drop=ckpt.get("top_quantiles_to_drop", 2),
            device=device,
        )
        agent.policy.load_state_dict(ckpt["policy"])
        agent.critic.load_state_dict(ckpt["critic"])
        agent.critic_target.load_state_dict(ckpt["critic_target"])
        agent.log_alpha = torch.tensor([ckpt["log_alpha"]], requires_grad=True, device=device)
        return agent
