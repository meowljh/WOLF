"""Stage 2 of gain tuning (WOLF README Section 6, "A small held-out validation sweep
to refine"): a small grid/random search over Robust-Gymnasium disruption
configurations DISJOINT from the final evaluation sweep (Section 8), to refine Stage
1's gains and set w, gamma (which classical PID tuning doesn't cover).

Also the site where Section 8.6's "tuning-cost measurement" is produced: how many
iterations this search actually needed.

Picks the configuration that is best in the *worst case* across `held_out_specs`
(a robust-control margin, not a per-disruption optimum) - matching README Section 6's
principle that one fixed gain set must hold up across the whole disruption range, not
be re-selected per disruption.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from src.correction.controller import TestTimeController
from src.correction.pid import PIDController, PIDGains
from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser
from src.envs.disruption_specs import DisruptionSpec
from src.envs.nominal_env import has_object_for
from src.envs.robust_env import RobustEnv


@dataclass
class TunedConfig:
    gains: PIDGains
    w: float
    gamma: float
    n_iterations_used: int  # Section 8.6 tuning-cost measurement


def _run_episodes(controller: TestTimeController, env: RobustEnv, n_episodes: int) -> float:
    """Returns mean success rate over `n_episodes`."""
    n_success = 0
    for _ in range(n_episodes):
        obs, _ = env.reset()
        controller.reset()
        done = truncated = False
        info = {}
        while not (done or truncated):
            action = controller.act(obs)
            obs, _, done, truncated, info = env.step(action)
        n_success += int(bool(info.get("is_success", False)))
    return n_success / n_episodes


def validation_sweep_tune(
    task: str,
    model: TrajectoryDiffuser,
    schedule: NoiseSchedule,
    initial_gains: PIDGains,
    held_out_specs: list[DisruptionSpec],
    w_grid: list[float],
    gamma_grid: list[float],
    gain_scale_grid: list[float],
    episodes_per_config: int = 10,
) -> TunedConfig:
    """Grid-searches `w`, `gamma`, and a uniform scale on `initial_gains` (from Stage
    1) against `held_out_specs`; returns the best-performing, most stable combination
    and how many configurations were tried."""
    has_object = has_object_for(task)
    envs = [RobustEnv(spec) for spec in held_out_specs]

    best_config: TunedConfig | None = None
    best_worst_case_success = -1.0
    n_iterations = 0

    for scale, w, gamma in itertools.product(gain_scale_grid, w_grid, gamma_grid):
        n_iterations += 1
        gains = PIDGains(
            kp=initial_gains.kp * scale,
            ki=initial_gains.ki * scale,
            kd=initial_gains.kd * scale,
            integral_clamp=initial_gains.integral_clamp,
        )
        controller = TestTimeController(
            model=model,
            schedule=schedule,
            pid=PIDController(gains, dt=1.0),
            w=w,
            gamma=gamma,
            has_object=has_object,
        )

        per_spec_success = [
            _run_episodes(controller, env, episodes_per_config) for env in envs
        ]
        worst_case = float(np.min(per_spec_success))

        if worst_case > best_worst_case_success:
            best_worst_case_success = worst_case
            best_config = TunedConfig(gains=gains, w=w, gamma=gamma, n_iterations_used=n_iterations)

    for env in envs:
        env.close()

    if best_config is None:
        raise RuntimeError("validation sweep grids were empty")
    best_config.n_iterations_used = n_iterations
    return best_config
