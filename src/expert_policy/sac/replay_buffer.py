"""Replay buffer and episode accumulator for SAC and SAC+HER."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Flat replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Circular replay buffer — stores flat numpy arrays, samples PyTorch batches."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int):
        self.capacity = capacity
        self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=np.float32)
        self._ptr = 0
        self._size = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self._obs[self._ptr] = obs
        self._next_obs[self._ptr] = next_obs
        self._actions[self._ptr] = action
        self._rewards[self._ptr] = float(reward)
        self._dones[self._ptr] = float(done)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, device: str = "cpu") -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, self._size, size=batch_size)
        return {
            "obs":      torch.FloatTensor(self._obs[idx]).to(device),
            "next_obs": torch.FloatTensor(self._next_obs[idx]).to(device),
            "actions":  torch.FloatTensor(self._actions[idx]).to(device),
            "rewards":  torch.FloatTensor(self._rewards[idx]).to(device),
            "dones":    torch.FloatTensor(self._dones[idx]).to(device),
        }

    def __len__(self) -> int:
        return self._size


# ---------------------------------------------------------------------------
# Episode accumulator (used by HERReplayBuffer)
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    """Accumulates one episode before HER relabeling.

    For GoalEnv tasks:
      obs_base[t]       = obs['observation'] at step t
      next_obs_base[t]  = next_obs['observation'] at step t
      achieved_goals[t] = next_obs['achieved_goal'] after step t  (what we achieved)
      desired_goal      = obs['desired_goal'] (fixed for the episode)

    For non-GoalEnv tasks (Adroit):
      obs_base[t]       = flat observation at step t
      next_obs_base[t]  = flat next_observation at step t
      achieved_goals / desired_goal are unused.
    """

    is_goal_env: bool = True
    obs_base: list = field(default_factory=list)
    next_obs_base: list = field(default_factory=list)
    achieved_goals: list = field(default_factory=list)   # only GoalEnv
    desired_goal: np.ndarray | None = None               # only GoalEnv
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    dones: list = field(default_factory=list)
    infos: list = field(default_factory=list)

    def add(
        self,
        obs,
        action: np.ndarray,
        reward: float,
        next_obs,
        done: bool,
        info: dict,
    ) -> None:
        if self.is_goal_env:
            if self.desired_goal is None:
                self.desired_goal = obs["desired_goal"].copy()
            self.obs_base.append(obs["observation"].copy())
            self.next_obs_base.append(next_obs["observation"].copy())
            self.achieved_goals.append(next_obs["achieved_goal"].copy())
        else:
            base = obs["observation"] if isinstance(obs, dict) else np.asarray(obs)
            next_base = next_obs["observation"] if isinstance(next_obs, dict) else np.asarray(next_obs)
            self.obs_base.append(base.copy().astype(np.float32))
            self.next_obs_base.append(next_base.copy().astype(np.float32))

        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.infos.append(info)

    def __len__(self) -> int:
        return len(self.actions)
