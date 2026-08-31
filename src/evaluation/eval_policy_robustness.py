"""WOLF README Section 8.2 - Policy Robustness Under Disruption.

Compares, per Fetch task, across a Robust-Gymnasium evaluation sweep:
  1. unguided diffuser (u_PID == 0)
  2. PID-guided diffuser (proposed)
  3. model-free domain-randomization baseline (expensive upper reference)
  4. earlier abandoned designs (README Section 10), as compute allows - not
     implemented here (each lived in a since-removed design iteration; re-running
     them would mean re-implementing the abandoned code, which is out of scope for
     the active pipeline).
"""

from __future__ import annotations

import numpy as np

from src.correction.controller import TestTimeController
from src.correction.pid import PIDController, PIDGains
from src.diffuser.train_diffuser import load_diffuser
from src.envs.disruption_specs import load_sweep
from src.envs.nominal_env import has_object_for
from src.envs.robust_env import RobustEnv
from src.evaluation.common import run_success_rate


def evaluate_policy_robustness(
    task: str,
    diffuser_checkpoint: str,
    sweep_yaml: str,
    gains: PIDGains,
    w: float,
    gamma: float,
    baselines: list[str],
    episodes_per_spec: int = 20,
) -> dict:
    """`baselines` subset of {"unguided", "pid_guided"} - "domain_randomization" and
    earlier-design baselines require artifacts (a separately trained domain-randomized
    policy; removed design-iteration code) not produced by this pipeline, and are
    reported as `None` if requested."""
    model, schedule = load_diffuser(diffuser_checkpoint)
    has_object = has_object_for(task)
    specs = load_sweep(sweep_yaml)

    results: dict[str, dict[str, float]] = {b: {} for b in baselines}
    for spec in specs:
        env = RobustEnv(spec)
        if "unguided" in baselines:
            controller = TestTimeController(
                model, schedule, PIDController(PIDGains(kp=np.zeros(5)), dt=1.0),
                w=0.0, gamma=gamma, has_object=has_object,
            )
            results["unguided"][spec.name or "unnamed"] = run_success_rate(
                controller, env, episodes_per_spec
            )
        if "pid_guided" in baselines:
            controller = TestTimeController(
                model, schedule, PIDController(gains, dt=1.0), w=w, gamma=gamma, has_object=has_object,
            )
            results["pid_guided"][spec.name or "unnamed"] = run_success_rate(
                controller, env, episodes_per_spec
            )
        for unsupported in ("domain_randomization",):
            if unsupported in baselines:
                results[unsupported][spec.name or "unnamed"] = None
        env.close()

    return results
