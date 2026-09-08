"""Hindsight Experience Replay buffer for GoalEnv tasks.

Strategy: 'future' (default) — for each step t, sample n_sampled_goals
future timesteps t' >= t from the same episode and replace the desired_goal
with achieved_goals[t'].  Rewards are recomputed via env.compute_reward().

Reference: Andrychowicz et al. (2017), "Hindsight Experience Replay".
           ycz0512/SAC-HER for the future-strategy implementation.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

from src.expert_policy.sac.replay_buffer import Episode, ReplayBuffer


class HERReplayBuffer:
    """Wraps a flat ReplayBuffer and adds hindsight relabeling on episode boundaries."""

    def __init__(
        self,
        capacity: int,
        obs_base_dim: int,
        goal_dim: int,
        action_dim: int,
        env,
        n_sampled_goals: int = 4,
        strategy: Literal["future", "final"] = "future",
    ):
        # Flat policy obs = concat([obs_base, goal]) -> obs_base_dim + goal_dim
        self._inner = ReplayBuffer(capacity, obs_base_dim + goal_dim, action_dim)
        self.obs_base_dim = obs_base_dim
        self.goal_dim = goal_dim
        # gymnasium 1.x removed Wrapper.__getattr__, so attribute delegation through
        # wrapper layers no longer works.  Walk the chain to find the first env that
        # directly exposes compute_reward:
        #   - FrankaKitchenGoalWrapper defines it on the outer wrapper (numpy→dict)
        #   - standard GoalEnvs define it on the unwrapped env (e.g. MujocoHandReachEnv
        #     inherits it from BaseHandReachEnv / gymnasium_robotics.core.GoalEnv)
        _e = env
        while not hasattr(_e, 'compute_reward'):
            inner = getattr(_e, 'env', None)
            if inner is None:
                raise AttributeError(
                    f"No compute_reward found in wrapper chain for {type(env).__name__}"
                )
            _e = inner
        self._cr_env = _e
        self.n_sampled_goals = n_sampled_goals
        self.strategy = strategy

    # ------------------------------------------------------------------

    def add_episode(self, episode: Episode) -> None:
        """Stores original transitions + n_sampled_goals relabeled copies per step."""
        T = len(episode)
        if T == 0:
            return

        desired = episode.desired_goal

        # Original transitions
        for t in range(T):
            obs_f = np.concatenate([episode.obs_base[t], desired])
            nxt_f = np.concatenate([episode.next_obs_base[t], desired])
            self._inner.add(obs_f, episode.actions[t], episode.rewards[t], nxt_f, episode.dones[t])

        # HER relabeling
        for t in range(T):
            for _ in range(self.n_sampled_goals):
                if self.strategy == "future":
                    t_future = np.random.randint(t, T)  # inclusive on t (step may already achieve)
                else:
                    t_future = T - 1

                new_goal = episode.achieved_goals[t_future]
                # achieved_goals[t] = what was achieved AFTER step t (next_obs achieved_goal)
                new_reward = float(
                    self._cr_env.compute_reward(episode.achieved_goals[t], new_goal, episode.infos[t])
                )
                # done=False for relabeled transitions: setting done based on reward
                # is env-specific; False is conservative and avoids wrong terminal estimates.
                new_done = 0.0

                obs_f = np.concatenate([episode.obs_base[t], new_goal])
                nxt_f = np.concatenate([episode.next_obs_base[t], new_goal])
                self._inner.add(obs_f, episode.actions[t], new_reward, nxt_f, new_done)

    def sample(self, batch_size: int, device: str = "cpu") -> dict[str, torch.Tensor]:
        return self._inner.sample(batch_size, device)

    def __len__(self) -> int:
        return len(self._inner)
