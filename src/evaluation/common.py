"""Shared evaluation helpers used across `eval_*.py` (README Section 8)."""

from __future__ import annotations

from src.correction.controller import TestTimeController
from src.envs.robust_env import RobustEnv


def run_success_rate(controller: TestTimeController | None, env: RobustEnv, n_episodes: int) -> float:
    """If `controller` is None, acts with a uniform-random policy (a trivial "no
    diffuser at all" sanity floor, distinct from an unguided-but-competent diffuser)."""
    n_success = 0
    for _ in range(n_episodes):
        obs, _ = env.reset()
        if controller is not None:
            controller.reset()
        done = truncated = False
        info = {}
        while not (done or truncated):
            action = controller.act(obs) if controller is not None else env.action_space.sample()
            obs, _, done, truncated, info = env.step(action)
        n_success += int(bool(info.get("is_success", False)))
    return n_success / n_episodes
