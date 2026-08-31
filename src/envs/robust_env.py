"""Standardizes Robust-Gymnasium's interface into the ordinary
`obs, reward, terminated, truncated, info = env.step(action)` shape the rest of the
codebase (evaluation) expects.

Two adaptations are needed, not just the action-dict wrapping the module originally
only handled:

1. `robust_gymnasium.make(action)` requires a `robust_input` dict, not a raw action.
2. `robust_gymnasium`'s vendored Fetch envs (registered as `-v3`, not `-v4` -
   verified live: `-v4` isn't in `robust_gymnasium`'s own registry at all) return a
   **flat observation array** (just the `observation` sub-vector), unlike plain
   `gymnasium_robotics`'s Dict observation (`envs/nominal_env.py`) - and the goal is
   not in the returned observation at all, only as `env.unwrapped.goal`. Verified
   live against `FetchReach-v3`. This module normalizes both into the same
   `{"observation": ..., "desired_goal": ...}` dict shape so `obs_to_q`/`obs_to_z`/
   `TestTimeController._encode` never need to know which source produced an
   observation.

Used ONLY for evaluation (WOLF README Section 4 "Robust-Gymnasium's Role: Evaluation
Only", Section 8). Neither the expert SAC+HER policy nor the diffuser is ever trained
on anything this module produces - see `nominal_env.py`.
"""

from __future__ import annotations

import numpy as np
import robust_gymnasium as robust_gym

from .disruption_specs import DisruptionSpec, build_robust_args


class RobustEnv:
    """Thin adapter around a `robust_gymnasium` environment for one fixed `DisruptionSpec`."""

    def __init__(self, spec: DisruptionSpec):
        self.spec = spec
        self.robust_config = build_robust_args(spec)
        self.env = robust_gym.make(self.robust_config.env_name)

    def _normalize_obs(self, obs) -> dict:
        if isinstance(obs, dict):
            return obs
        # robust_gymnasium's Fetch envs return a flat ndarray - the goal lives on
        # the underlying env instance instead, not in the returned observation.
        goal = np.asarray(self.env.unwrapped.goal, dtype=np.float64)
        return {"observation": obs, "achieved_goal": None, "desired_goal": goal}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._normalize_obs(obs), info

    def step(self, action):
        robust_input = {
            "action": action,
            "robust_type": self.spec.robust_type,
            "robust_config": self.robust_config,
        }
        obs, reward, terminated, truncated, info = self.env.step(robust_input)
        return self._normalize_obs(obs), reward, terminated, truncated, info

    def close(self):
        self.env.close()

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space
