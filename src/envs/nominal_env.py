"""Clean, undisturbed Fetch environment factory (WOLF README Section 1 "Scope", Section 3.2).

Used for (1) SAC+HER expert-policy training (`expert_policy/train_sac_her.py`) and
(2) rolling out that policy to collect the diffuser's training dataset
(`data_collection/collect_diffuser_dataset.py`). This module MUST NOT import or depend
on `robust_gymnasium` - disruption only ever enters through `envs/robust_env.py`, used
exclusively for evaluation (README Section 4, Section 8).
"""

from __future__ import annotations

import gymnasium as gym
import gymnasium_robotics  # noqa: F401  (registers the Fetch-* environment ids)

FETCH_TASK_IDS: dict[str, str] = {
    "reach": "FetchReach-v4",
    "push": "FetchPush-v4",
    "slide": "FetchSlide-v4",
    "pick_and_place": "FetchPickAndPlace-v4",
}

# Whether each task has a manipulated object - determines where gripper_state sits in
# the flat "observation" vector (see envs/nominal_env.py's HAS_OBJECT and
# data_collection/collect_diffuser_dataset.py's obs_to_q, which depends on this).
# Verified against Gymnasium-Robotics/gymnasium_robotics/envs/fetch/*.py's
# has_object=... constructor args.
HAS_OBJECT: dict[str, bool] = {
    "reach": False,
    "push": True,
    "slide": True,
    "pick_and_place": True,
}


def make_nominal_env(task: str, **kwargs) -> gym.Env:
    """Create a plain, undisturbed Fetch environment.

    Args:
        task: one of `FETCH_TASK_IDS`'s keys ("reach", "push", "slide", "pick_and_place"),
            or a raw Gymnasium environment id (e.g. "FetchPush-v3") directly.
        **kwargs: forwarded to `gymnasium.make`.

    Returns:
        A standard `gymnasium.Env`. No physics randomization or disruption is applied.
    """
    env_id = FETCH_TASK_IDS.get(task, task)
    return gym.make(env_id, **kwargs)


def has_object_for(task: str) -> bool:
    """Whether `task` has a manipulated object (README Section 7) - `data_collection`
    needs this to locate `gripper_state` correctly in the flat observation vector."""
    if task in HAS_OBJECT:
        return HAS_OBJECT[task]
    # task given as a raw env id (e.g. "FetchPush-v4") - match by substring.
    for key, env_id in FETCH_TASK_IDS.items():
        if env_id == task:
            return HAS_OBJECT[key]
    raise ValueError(f"unknown Fetch task/env id: {task!r}")
