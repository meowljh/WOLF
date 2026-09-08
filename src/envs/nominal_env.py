"""Clean, undisturbed environment factory for all WOLF task families.

Used for (1) expert-policy training and (2) collecting the diffuser's training
dataset.  This module MUST NOT import or depend on `robust_gymnasium` — disruption
only ever enters through `envs/robust_env.py`, used exclusively for evaluation
(README Section 4, Section 8).

Task keys and environment IDs are the canonical source of truth in
`envs/task_specs.py`; the helpers below are thin wrappers for scripts that only
need a gym.Env and don't need the full TaskSpec.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import gymnasium_robotics  # noqa: F401  registers Fetch-* and Hand* env ids


class FrankaKitchenGoalWrapper(gym.Wrapper):
    """Convert FrankaKitchen-v1's dict-valued achieved/desired_goal to flat float32 arrays.

    FrankaKitchen >= gymnasium-robotics 1.3 returns goals as OrderedDict {task: ndarray}.
    Each task's value may have a different shape, so we concatenate all after ravel().
    All downstream code (HERReplayBuffer, flatten_obs) expects numpy arrays, so we
    intercept reset/step and compute_reward to do the conversion transparently.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        obs, _ = env.reset()
        self._task_keys: list[str] = sorted(obs["desired_goal"].keys())
        # Record per-task sizes so we can reconstruct dicts in compute_reward
        self._task_sizes: list[int] = [
            np.asarray(obs["desired_goal"][k]).ravel().shape[0]
            for k in self._task_keys
        ]
        n = sum(self._task_sizes)
        base_obs = env.observation_space["observation"]
        self.observation_space = spaces.Dict({
            "observation": base_obs,
            "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32),
            "desired_goal": spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32),
        })

    def _flatten_goal(self, goal_dict: dict) -> np.ndarray:
        return np.concatenate(
            [np.asarray(goal_dict[k], dtype=np.float32).ravel() for k in self._task_keys]
        )

    def _unflatten_goal(self, flat: np.ndarray) -> dict:
        result: dict = {}
        offset = 0
        for k, size in zip(self._task_keys, self._task_sizes):
            result[k] = flat[offset: offset + size]
            offset += size
        return result

    def _convert(self, obs: dict) -> dict:
        return {
            "observation": obs["observation"],
            "achieved_goal": self._flatten_goal(obs["achieved_goal"]),
            "desired_goal": self._flatten_goal(obs["desired_goal"]),
        }

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._convert(obs), info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        return self._convert(obs), reward, done, truncated, info

    def compute_reward(self, achieved_goal, desired_goal, info):
        ag_dict = self._unflatten_goal(achieved_goal)
        dg_dict = self._unflatten_goal(desired_goal)
        return self.env.unwrapped.compute_reward(ag_dict, dg_dict, info)

# Fetch-specific shortcuts kept for backward compatibility.
FETCH_TASK_IDS: dict[str, str] = {
    "reach":          "FetchReach-v4",
    "push":           "FetchPush-v4",
    "slide":          "FetchSlide-v4",
    "pick_and_place": "FetchPickAndPlace-v4",
}

HAS_OBJECT: dict[str, bool] = {
    "reach":          False,
    "push":           True,
    "slide":          True,
    "pick_and_place": True,
}

# All task keys recognised by WOLF — derived from task_specs.py at import time
# so there is a single source of truth.
def _all_env_ids() -> dict[str, str]:
    from src.envs.task_specs import TASK_SPECS
    return {spec.key: spec.env_id for spec in TASK_SPECS.values()}


def make_nominal_env(task: str, **kwargs) -> gym.Env:
    """Create a plain, undisturbed environment for `task`.

    Args:
        task: a task key (e.g. "fetch_reach", "robosuite_lift") OR a raw
              Gymnasium/robosuite environment id.
        **kwargs: forwarded to the env constructor (gymnasium.make or the
                  robosuite wrapper).
    """
    all_ids = _all_env_ids()
    env_id = all_ids.get(task, task)
    # Backward compat: accept short Fetch keys ("reach", "push", …).
    if env_id not in all_ids.values():
        env_id = FETCH_TASK_IDS.get(task, task)

    # Route robosuite env ids to the plain Env wrapper (can't use gym.make).
    if env_id.startswith("robosuite/"):
        from src.envs.robosuite_wrapper import RoboSuiteEnv
        task_name = env_id.split("/", 1)[1]
        return RoboSuiteEnv(task_name=task_name, **kwargs)

    if env_id == "FrankaKitchen-v1":
        # Lock to the 4 tasks present in the Minari D4RL/kitchen/*-v2 datasets so that
        # the goal dimensionality (11-dim) matches BC demo data at training time.
        kitchen_defaults = dict(tasks_to_complete=["microwave", "kettle", "light switch", "slide cabinet"])
        kitchen_defaults.update(kwargs)
        env = gym.make(env_id, **kitchen_defaults)
        env = FrankaKitchenGoalWrapper(env)
    else:
        env = gym.make(env_id, **kwargs)
    return env


def has_object_for(task: str) -> bool:
    """Whether a Fetch task has a manipulated object (legacy helper for Fetch scripts)."""
    if task in HAS_OBJECT:
        return HAS_OBJECT[task]
    for key, env_id in FETCH_TASK_IDS.items():
        if env_id == task:
            return HAS_OBJECT[key]
    raise ValueError(f"has_object_for: not a Fetch task: {task!r}")
