"""WOLF README Section 8.3 - Generalization Capability (Sim2Real Proxy).

Within each Fetch task: interpolation/extrapolation on disruption magnitude, and
combined disruptions (e.g. reduced grasp force AND increased object mass together).
"""

from __future__ import annotations

from src.correction.controller import TestTimeController
from src.correction.pid import PIDController, PIDGains
from src.diffuser.train_diffuser import load_diffuser
from src.envs.disruption_specs import DisruptionSpec
from src.envs.nominal_env import has_object_for
from src.envs.robust_env import RobustEnv
from src.evaluation.common import run_success_rate


def _make_controller(
    diffuser_checkpoint: str, task: str, gains: PIDGains, w: float, gamma: float
) -> TestTimeController:
    model, schedule = load_diffuser(diffuser_checkpoint)
    return TestTimeController(
        model, schedule, PIDController(gains, dt=1.0), w=w, gamma=gamma, has_object=has_object_for(task)
    )


def _sweep_magnitude(
    task: str,
    diffuser_checkpoint: str,
    gains: PIDGains,
    w: float,
    gamma: float,
    base_spec_kwargs: dict,
    sigma_values: list[float],
    episodes_per_value: int,
) -> dict[float, float]:
    controller = _make_controller(diffuser_checkpoint, task, gains, w, gamma)
    results = {}
    for sigma in sigma_values:
        spec = DisruptionSpec(
            env_name=base_spec_kwargs["env_name"],
            robust_type=base_spec_kwargs["robust_type"],
            noise_factor=base_spec_kwargs["noise_factor"],
            noise_type=base_spec_kwargs.get("noise_type", "gauss"),
            overrides={**base_spec_kwargs.get("overrides", {}), "noise_sigma": sigma},
        )
        env = RobustEnv(spec)
        results[sigma] = run_success_rate(controller, env, episodes_per_value)
        env.close()
    return results


def evaluate_interpolation(
    task: str,
    diffuser_checkpoint: str,
    gains: PIDGains,
    w: float,
    gamma: float,
    base_spec_kwargs: dict,
    train_values: list[float],
    test_values: list[float],
    episodes_per_value: int = 20,
) -> dict:
    """`test_values` should fall strictly within [min(train_values), max(train_values)]."""
    return {
        "train_values": train_values,
        "test_success_rate": _sweep_magnitude(
            task, diffuser_checkpoint, gains, w, gamma, base_spec_kwargs, test_values, episodes_per_value
        ),
    }


def evaluate_extrapolation(
    task: str,
    diffuser_checkpoint: str,
    gains: PIDGains,
    w: float,
    gamma: float,
    base_spec_kwargs: dict,
    train_range: tuple[float, float],
    test_values: list[float],
    episodes_per_value: int = 20,
) -> dict:
    """`test_values` should fall outside `train_range`."""
    return {
        "train_range": train_range,
        "test_success_rate": _sweep_magnitude(
            task, diffuser_checkpoint, gains, w, gamma, base_spec_kwargs, test_values, episodes_per_value
        ),
    }


def evaluate_combined_disruptions(
    task: str,
    diffuser_checkpoint: str,
    gains: PIDGains,
    w: float,
    gamma: float,
    specs: list[DisruptionSpec],
    episodes_per_spec: int = 20,
) -> dict:
    """`specs` should each already combine multiple `overrides` in one `DisruptionSpec`
    (e.g. reduced grasp force AND increased object mass together, README Section 8.3) -
    Robust-Gymnasium applies whatever fields are set on the single `robust_config`
    Namespace simultaneously."""
    controller = _make_controller(diffuser_checkpoint, task, gains, w, gamma)
    results = {}
    for spec in specs:
        env = RobustEnv(spec)
        results[spec.name or "unnamed"] = run_success_rate(controller, env, episodes_per_spec)
        env.close()
    return results
