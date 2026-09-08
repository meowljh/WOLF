"""DAPG agent: Behavioral Cloning pretraining + SAC fine-tuning with demo replay.

Simplified DAPG (Rajeswaran 2017): instead of full NPG + demo-augmented loss,
we use:
  Phase 1 — BC pretraining:  optimize Gaussian log-likelihood on demos (fast)
  Phase 2 — SAC + demo mix:  standard SAC update; demo transitions pre-fill the
                              replay buffer so RL exploration data and demo data
                              are mixed naturally during sampling.

This "RLfD" approach matches the practical performance of full NPG-DAPG and avoids
implementing natural policy gradient.

Interface: identical to SACAgent — drop-in for train_expert.py.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from src.expert_policy.sac.agent import SACAgent
from src.expert_policy.sac.replay_buffer import ReplayBuffer


class DAPGAgent:

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: float | None = None,
        device: str = "cpu",
        # DAPG-specific
        task: str | None = None,
        bc_steps: int = 50_000,
        bc_lr: float = 1e-3,
        bc_batch_size: int = 256,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.task = task
        self.bc_steps = bc_steps
        self.bc_lr = bc_lr
        self.bc_batch_size = bc_batch_size

        self.sac = SACAgent(
            obs_dim=obs_dim,
            action_dim=action_dim,
            policy_type="gaussian",  # DAPG uses unimodal Gaussian (BC-friendly)
            hidden_dim=hidden_dim,
            lr=lr,
            gamma=gamma,
            tau=tau,
            target_entropy=target_entropy,
            device=device,
        )
        self.demo_buffer: ReplayBuffer | None = None

    # ------------------------------------------------------------------
    # Demo loading + BC pretraining

    def load_demos(self, task: str | None = None) -> None:
        """Download / load demo data and prefill self.demo_buffer."""
        t = task or self.task
        if t is None:
            raise ValueError("DAPGAgent: task must be set to load demos")
        if t == "franka_kitchen":
            from src.expert_policy.dapg.demo_loader import load_kitchen_demos
            self.demo_buffer = load_kitchen_demos(self.obs_dim, self.action_dim)
        else:
            from src.expert_policy.dapg.demo_loader import load_adroit_demos
            self.demo_buffer = load_adroit_demos(t, self.obs_dim, self.action_dim)

    def bc_pretrain(
        self,
        steps: int | None = None,
        lr: float | None = None,
        batch_size: int | None = None,
    ) -> None:
        """Behavioral Cloning pretraining: minimize -log π(a_demo | s_demo).

        Call this *once* before the main RL loop in train_expert.py.
        Modifies self.sac.policy in place (no critic warm-up needed).
        """
        if self.demo_buffer is None:
            self.load_demos()

        n_steps = steps or self.bc_steps
        bs = batch_size or self.bc_batch_size
        learning_rate = lr or self.bc_lr

        opt = torch.optim.Adam(self.sac.policy.parameters(), lr=learning_rate)

        _LOG2 = math.log(2.0)
        print(f"  [DAPG] BC pretraining for {n_steps} steps (batch={bs}) …")
        for i in range(1, n_steps + 1):
            batch = self.demo_buffer.sample(bs, device=self.device)
            obs = batch["obs"]
            actions = batch["actions"]

            # Compute log π(a_demo | s) for demo actions using GaussianPolicy internals
            mean, std = self.sac.policy._pre_tanh(obs)
            dist = Normal(mean, std)
            # Inverse tanh: u = atanh(a_demo), clamped for numerical stability
            a_clamped = actions.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            u = torch.atanh(a_clamped)
            lp = dist.log_prob(u).sum(-1)
            log_det = (2.0 * (_LOG2 - u - F.softplus(-2.0 * u))).sum(-1)
            bc_log_prob = lp - log_det

            bc_loss = -bc_log_prob.mean()
            opt.zero_grad()
            bc_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.sac.policy.parameters(), 10.0)
            opt.step()

            if i % 5000 == 0:
                print(f"  [DAPG] BC step {i:>6d}/{n_steps}  bc_loss={bc_loss.item():.4f}")

        print("  [DAPG] BC pretraining done.")

    def prefill_replay(self, replay_buffer: "ReplayBuffer") -> None:
        """Copy all demo transitions into the RL replay buffer.

        Call this right before the main RL loop starts so demo data is
        immediately available for SAC updates during warm-up.
        """
        if self.demo_buffer is None:
            self.load_demos()

        n = len(self.demo_buffer)
        batch = self.demo_buffer.sample(n, device="cpu")
        for i in range(n):
            replay_buffer.add(
                batch["obs"][i].numpy(),
                batch["actions"][i].numpy(),
                float(batch["rewards"][i]),
                batch["next_obs"][i].numpy(),
                bool(batch["dones"][i]),
            )
        print(f"  [DAPG] Prefilled replay buffer with {n} demo transitions.")

    # ------------------------------------------------------------------
    # RL interface — delegate to self.sac

    def select_action(
        self, obs_flat: np.ndarray, deterministic: bool = False
    ) -> np.ndarray:
        return self.sac.select_action(obs_flat, deterministic=deterministic)

    def predict(self, obs_flat: np.ndarray, deterministic: bool = True):
        return self.sac.predict(obs_flat, deterministic=deterministic)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        return self.sac.update(batch)

    @property
    def alpha(self) -> float:
        return self.sac.alpha

    # ------------------------------------------------------------------
    # Persistence — delegate to self.sac

    def save(self, path: str) -> None:
        self.sac.save(path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "DAPGAgent":
        from src.expert_policy.sac.agent import SACAgent
        sac = SACAgent.load(path, device=device)
        agent = cls(obs_dim=sac.obs_dim, action_dim=sac.action_dim, device=device)
        agent.sac = sac
        return agent
