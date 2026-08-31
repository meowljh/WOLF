"""WOLF README Section 8.6 - Gain Sensitivity, Term Ablation, and Real-Time Feasibility.

- P vs. PD vs. full PID ablation, per task.
- Tuning-cost measurement (README Section 6): how many Stage 1/2 iterations were needed.
- Gain sensitivity surface, including deliberately mis-tuned gains.
- Real-time feasibility: control frequency vs. diffuser sampling latency.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from src.correction.controller import TestTimeController
from src.correction.pid import PIDController, PIDGains
from src.diffuser.train_diffuser import load_diffuser
from src.envs.disruption_specs import load_sweep
from src.envs.nominal_env import has_object_for
from src.envs.robust_env import RobustEnv
from src.evaluation.common import run_success_rate
from src.tuning.ziegler_nichols import auto_tune_task


def evaluate_term_ablation(
    task: str, diffuser_checkpoint: str, sweep_yaml: str, w: float, gamma: float, episodes_per_spec: int = 20
) -> dict:
    """Compares mode="P" / "PD" / "PID" (see `tuning/ziegler_nichols.py`) under the
    same evaluation sweep."""
    model, schedule = load_diffuser(diffuser_checkpoint)
    has_object = has_object_for(task)
    specs = load_sweep(sweep_yaml)

    results: dict[str, dict[str, float]] = {}
    for mode in ("P", "PD", "PID"):
        gains = auto_tune_task(task, mode=mode)
        controller = TestTimeController(
            model, schedule, PIDController(gains, dt=1.0), w=w, gamma=gamma, has_object=has_object
        )
        per_spec = {}
        for spec in specs:
            env = RobustEnv(spec)
            per_spec[spec.name or "unnamed"] = run_success_rate(controller, env, episodes_per_spec)
            env.close()
        results[mode] = per_spec
    return results


def evaluate_gain_sensitivity_surface(
    task: str,
    diffuser_checkpoint: str,
    sweep_yaml: str,
    base_gains: PIDGains,
    gain_scale_grid: list[float],
    w_grid: list[float],
    episodes_per_config: int = 10,
) -> dict:
    """Includes deliberately mis-tuned (very small / very large) scale values in
    `gain_scale_grid` on purpose - README Section 8.6 wants the failure mode
    (oscillation vs. sluggishness) characterized, not just the best-case surface."""
    model, schedule = load_diffuser(diffuser_checkpoint)
    has_object = has_object_for(task)
    specs = load_sweep(sweep_yaml)
    envs = [RobustEnv(spec) for spec in specs]

    surface = {}
    for scale in gain_scale_grid:
        for w in w_grid:
            gains = PIDGains(
                kp=base_gains.kp * scale, ki=base_gains.ki * scale, kd=base_gains.kd * scale,
                integral_clamp=base_gains.integral_clamp,
            )
            controller = TestTimeController(
                model, schedule, PIDController(gains, dt=1.0), w=w, gamma=1.0, has_object=has_object
            )
            success_rates = [run_success_rate(controller, env, episodes_per_config) for env in envs]
            surface[(scale, w)] = {
                "mean_success": float(np.mean(success_rates)),
                "worst_case_success": float(np.min(success_rates)),
            }

    for env in envs:
        env.close()
    return {f"scale={s},w={w}": v for (s, w), v in surface.items()}


def benchmark_control_frequency(
    controller: TestTimeController, obs_sample: dict, num_denoising_steps_options: list[int]
) -> dict:
    """Measures wall-clock latency of `controller.act` at different denoising-step
    budgets, to report against a task's required control rate (README Section 8.6).

    A fresh `NoiseSchedule` is built per option rather than mutating
    `controller.schedule.num_timesteps` in place - `NoiseSchedule` precomputes
    `alphas`/`alpha_bars`/`betas` at construction time from `num_timesteps`, so
    changing the attribute afterward would desync it from those tensors' actual
    length (an out-of-bounds or silently-wrong-noise-level bug), not genuinely
    shorten the sampling loop.
    """
    from src.diffuser.modules.noise_schedule import NoiseSchedule

    results = {}
    original_schedule = controller.schedule
    for n_steps in num_denoising_steps_options:
        controller.schedule = NoiseSchedule(num_timesteps=n_steps, schedule=original_schedule.schedule)
        controller.reset()

        # Warm-up call (excludes one-time lazy-init / JIT overhead from the timing).
        controller.act(obs_sample)

        n_trials = 20
        start = time.perf_counter()
        for _ in range(n_trials):
            controller.act(obs_sample)
        elapsed = time.perf_counter() - start

        latency_s = elapsed / n_trials
        results[n_steps] = {"latency_s": latency_s, "max_control_hz": 1.0 / latency_s}

    controller.schedule = original_schedule
    return results
