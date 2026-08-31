"""WOLF README Section 8.4 - Structural-Mismatch Stress Test.

Deliberately introduces a disruption outside any parametric family an earlier
white-box design (README Section 10, item 6) would have assumed - e.g. a
discontinuous/non-Coulomb contact response - and checks that PID guidance degrades
gracefully rather than failing silently. The honest boundary-of-applicability test.

Robust-Gymnasium's `robust_config` only exposes parametric multipliers/sigmas
(README Section 2), so a genuinely *structural* mismatch (not just an extreme
parametric value) must be injected directly into the underlying MuJoCo model rather
than through the disruptor - `mismatch_config` below is applied that way.
"""

from __future__ import annotations

import numpy as np

from src.correction.controller import TestTimeController
from src.correction.pid import PIDController, PIDGains
from src.diffuser.train_diffuser import load_diffuser
from src.envs.nominal_env import has_object_for, make_nominal_env
from src.evaluation.common import run_success_rate


def _apply_structural_mismatch(env, mismatch_config: dict) -> None:
    """Directly edits MuJoCo model fields to inject a disruption outside the
    multiplicative-parameter family Robust-Gymnasium's disruptor covers.

    Example `mismatch_config`:
        {"type": "joint_coupling", "joint_a": "robot0:shoulder_pan_joint",
         "joint_b": "robot0:shoulder_lift_joint", "coupling_ratio": 0.3}
        {"type": "sticky_contact", "geom": "robot0:r_gripper_finger_link",
         "static_friction_threshold": 5.0}

    Both are genuinely structural (a new coupling term / a friction discontinuity
    the disruptor's multiplicative model cannot express), not just an extreme value
    of an existing parameter.
    """
    raise NotImplementedError(
        "Structural mismatch is deliberately task/config-specific - implement the "
        "specific mismatch(es) chosen for the stress test here once one is picked; "
        "there is no single generic 'structural mismatch' to apply."
    )


def evaluate_structural_mismatch(
    task: str,
    diffuser_checkpoint: str,
    gains: PIDGains,
    w: float,
    gamma: float,
    mismatch_config: dict,
    n_episodes: int = 20,
) -> dict:
    model, schedule = load_diffuser(diffuser_checkpoint)
    has_object = has_object_for(task)

    env = make_nominal_env(task)
    _apply_structural_mismatch(env, mismatch_config)

    baseline_unguided = TestTimeController(
        model, schedule, PIDController(PIDGains(kp=np.zeros(5)), dt=1.0),
        w=0.0, gamma=gamma, has_object=has_object,
    )
    baseline_success = run_success_rate(baseline_unguided, env, n_episodes)

    guided = TestTimeController(
        model, schedule, PIDController(gains, dt=1.0), w=w, gamma=gamma, has_object=has_object
    )
    guided_success = run_success_rate(guided, env, n_episodes)

    env.close()
    return {
        "mismatch_config": mismatch_config,
        "unguided_success_rate": baseline_success,
        "pid_guided_success_rate": guided_success,
        "graceful_degradation": guided_success >= baseline_success,
    }
