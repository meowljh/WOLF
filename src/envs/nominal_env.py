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

import gymnasium as gym
import gymnasium_robotics  # noqa: F401  registers Fetch-* and Hand* env ids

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

    return gym.make(env_id, **kwargs)


def has_object_for(task: str) -> bool:
    """Whether a Fetch task has a manipulated object (legacy helper for Fetch scripts)."""
    if task in HAS_OBJECT:
        return HAS_OBJECT[task]
    for key, env_id in FETCH_TASK_IDS.items():
        if env_id == task:
            return HAS_OBJECT[key]
    raise ValueError(f"has_object_for: not a Fetch task: {task!r}")
