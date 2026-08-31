"""Stage 1 of gain tuning (WOLF README Section 6, "Classical auto-tuning on the clean
simulator"): relay-feedback / Ziegler-Nichols auto-tuning, per state dimension, using
ONLY the clean environment - no Robust-Gymnasium, no disruption information at all.

Characterizes how twitchy/damped the *nominal* system is; output feeds Stage 2
(`tuning/validation_sweep.py`) as the starting gain set.
"""

from __future__ import annotations

import numpy as np

from src.correction.pid import PIDGains
from src.data_collection.collect_diffuser_dataset import obs_to_q
from src.envs.nominal_env import has_object_for, make_nominal_env

# state_dim -> which action_dim drives it (README Section 7's mocap displacement
# action controls grip_pos directly; both gripper_state dims share gripper_ctrl).
_STATE_TO_ACTION_DIM = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3}


def _find_peaks(signal: np.ndarray, min_distance: int = 3) -> np.ndarray:
    """Minimal local-maxima detector (no scipy dependency): index i is a peak if it
    is strictly greater than its neighbors and at least `min_distance` steps from the
    previous accepted peak."""
    peaks = []
    for i in range(1, len(signal) - 1):
        if signal[i - 1] < signal[i] > signal[i + 1]:
            if not peaks or i - peaks[-1] >= min_distance:
                peaks.append(i)
    return np.array(peaks, dtype=int)


def relay_feedback_tune(
    task: str, state_dim_index: int, relay_amplitude: float = 0.5, n_steps: int = 200
) -> tuple[float, float]:
    """Runs relay-feedback (Astrom-Hagglund) auto-tuning on one state dimension of
    the clean environment to find the ultimate gain K_u and ultimate period T_u.

    Drives the mapped action dimension with a bang-bang (relay) controller around
    the dimension's value at reset, and reads the resulting sustained-oscillation
    amplitude/period off the *measured* state trajectory - classical, no learning.

    Returns:
        (K_u, T_u). If no sustained oscillation is detected (rare for a
        4-dim mocap-displacement action space with light damping), returns (0.0, 1.0)
        as a conservative, "add essentially no correction" fallback.
    """
    env = make_nominal_env(task)
    has_object = has_object_for(task)
    action_dim = _STATE_TO_ACTION_DIM[state_dim_index]

    obs, _ = env.reset()
    setpoint = obs_to_q(obs, has_object)[state_dim_index]

    trace = []
    for _ in range(n_steps):
        q = obs_to_q(obs, has_object)
        error = setpoint - q[state_dim_index]
        action = np.zeros(4, dtype=np.float32)
        action[action_dim] = relay_amplitude if error >= 0 else -relay_amplitude
        obs, _, done, truncated, _ = env.step(action)
        trace.append(obs_to_q(obs, has_object)[state_dim_index])
        if done or truncated:
            obs, _ = env.reset()
    dt = env.unwrapped.dt
    env.close()

    trace = np.asarray(trace)
    # Discard the first quarter as transient before measuring sustained oscillation.
    steady = trace[len(trace) // 4 :]
    peaks = _find_peaks(steady)
    troughs = _find_peaks(-steady)

    if len(peaks) < 2 or len(troughs) < 2:
        return 0.0, 1.0  # no sustained oscillation detected - conservative fallback

    amplitude = 0.5 * (steady[peaks].mean() - steady[troughs].mean())
    period_steps = np.mean(np.diff(peaks))
    t_u = float(period_steps * dt)  # dt = model.opt.timestep * n_substeps, verified

    if amplitude <= 1e-8:
        return 0.0, 1.0
    k_u = 4.0 * relay_amplitude / (np.pi * amplitude)
    return float(k_u), t_u


def ziegler_nichols_gains(k_u: float, t_u: float, mode: str = "PID") -> tuple[float, float, float]:
    """Standard Ziegler-Nichols formulas mapping (K_u, T_u) to (Kp, Ki, Kd).

    `mode`: "P", "PI", "PD", or "PID" - which terms to derive (README Section 3.2,
    "Which terms to include is itself an open, per-task question").
    """
    if mode == "P":
        return 0.5 * k_u, 0.0, 0.0
    if mode == "PI":
        return 0.45 * k_u, 0.54 * k_u / t_u, 0.0
    if mode == "PD":
        return 0.8 * k_u, 0.0, 0.1 * k_u * t_u
    if mode == "PID":
        return 0.6 * k_u, 1.2 * k_u / t_u, 0.075 * k_u * t_u
    raise ValueError(f"unknown mode {mode!r}")


def auto_tune_task(task: str, mode: str = "PD") -> PIDGains:
    """Runs Stage 1 for all 5 state dimensions and assembles a `PIDGains`.

    Default `mode="PD"` per README Section 3.2's recommendation to start without the
    integral term (receding-horizon replanning already provides much of what Ki would,
    README turn history) - `mode="PID"` is available for the Section 8.6 ablation.
    """
    kp, ki, kd = [], [], []
    for dim in range(5):
        k_u, t_u = relay_feedback_tune(task, dim)
        p, i, d = ziegler_nichols_gains(k_u, t_u, mode=mode)
        kp.append(p)
        ki.append(i)
        kd.append(d)
    return PIDGains(kp=np.array(kp), ki=np.array(ki), kd=np.array(kd))
