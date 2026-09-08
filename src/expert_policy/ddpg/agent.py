"""TD3-style DDPG agent (twin critics + target policy smoothing + delayed actor update).

Identical interface to SACAgent so train_expert.py needs minimal changes:
  select_action(obs_flat, deterministic=False)  →  deterministic=True disables noise
  predict(obs_flat, deterministic=True)          →  SB3-compatible alias
  update(batch)                                  →  {q_loss, policy_loss}
  save(path) / load(path, device)
"""

from __future__ import annotations

import copy
import os

import numpy as np
import torch
import torch.nn.functional as F

from src.expert_policy.ddpg.networks import DeterministicPolicy
from src.expert_policy.sac.networks import QNetwork


class DDPGAgent:

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        lr_actor: float = 1e-3,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        noise_sigma: float = 0.1,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.noise_sigma = noise_sigma
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.device = device
        self._update_count = 0

        self.actor = DeterministicPolicy(obs_dim, action_dim, hidden_dim).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        for p in self.actor_target.parameters():
            p.requires_grad_(False)

        self.q_network = QNetwork(obs_dim, action_dim, hidden_dim).to(device)
        self.q_target = copy.deepcopy(self.q_network)
        for p in self.q_target.parameters():
            p.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=lr_actor, weight_decay=1e-4
        )
        self.q_opt = torch.optim.Adam(self.q_network.parameters(), lr=lr_critic)

    # ------------------------------------------------------------------
    # Interaction

    @torch.no_grad()
    def select_action(
        self, obs_flat: np.ndarray, deterministic: bool = False
    ) -> np.ndarray:
        obs_t = torch.FloatTensor(obs_flat).unsqueeze(0).to(self.device)
        action = self.actor(obs_t).squeeze(0).cpu().numpy()
        if not deterministic:
            noise = np.random.normal(0, self.noise_sigma, size=action.shape)
            action = np.clip(action + noise, -1.0, 1.0)
        return action

    def predict(self, obs_flat: np.ndarray, deterministic: bool = True):
        """SB3-compatible interface."""
        return self.select_action(obs_flat, deterministic=deterministic), None

    # ------------------------------------------------------------------
    # Training

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = batch["obs"]
        next_obs = batch["next_obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        dones = batch["dones"]

        self._update_count += 1

        # --- Target Q (TD3-style target policy smoothing) ---
        with torch.no_grad():
            noise = torch.clamp(
                torch.randn_like(actions) * self.noise_sigma,
                -self.noise_clip, self.noise_clip,
            )
            a_target = torch.clamp(self.actor_target(next_obs) + noise, -1.0, 1.0)
            q1_next, q2_next = self.q_target(next_obs, a_target)
            q_next = torch.min(q1_next, q2_next)
            q_target_val = rewards + self.gamma * (1.0 - dones) * q_next

        # --- Critic update ---
        q1, q2 = self.q_network(obs, actions)
        q_loss = F.mse_loss(q1, q_target_val) + F.mse_loss(q2, q_target_val)
        self.q_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.q_opt.step()

        policy_loss_val = float("nan")

        # --- Delayed actor + target update ---
        if self._update_count % self.policy_delay == 0:
            policy_loss = -self.q_network(obs, self.actor(obs))[0].mean()
            self.actor_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor_opt.step()
            policy_loss_val = policy_loss.item()

            with torch.no_grad():
                for p, p_t in zip(self.actor.parameters(), self.actor_target.parameters()):
                    p_t.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                for p, p_t in zip(self.q_network.parameters(), self.q_target.parameters()):
                    p_t.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {"q_loss": q_loss.item(), "policy_loss": policy_loss_val}

    # ------------------------------------------------------------------
    # Persistence

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "actor": self.actor.state_dict(),
                "actor_target": self.actor_target.state_dict(),
                "q_network": self.q_network.state_dict(),
                "q_target": self.q_target.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "DDPGAgent":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        agent = cls(obs_dim=ckpt["obs_dim"], action_dim=ckpt["action_dim"], device=device)

        def _migrate_actor(sd: dict) -> dict:
            """Remap old trunk/head keys to new net.* keys (pre-LayerNorm checkpoints)."""
            if any(k.startswith("net.") for k in sd):
                return sd  # already new format
            mapping = {
                "trunk.0.weight": "net.0.weight", "trunk.0.bias": "net.0.bias",
                "trunk.2.weight": "net.3.weight", "trunk.2.bias": "net.3.bias",
                "head.weight":    "net.6.weight", "head.bias":    "net.6.bias",
            }
            new_sd = {mapping.get(k, k): v for k, v in sd.items()}
            return new_sd

        agent.actor.load_state_dict(_migrate_actor(ckpt["actor"]), strict=False)
        agent.actor_target.load_state_dict(_migrate_actor(ckpt["actor_target"]), strict=False)
        agent.q_network.load_state_dict(ckpt["q_network"])
        agent.q_target.load_state_dict(ckpt["q_target"])
        return agent
