"""Discrete PID control law (WOLF README Section 3.2):

    u_PID(t) = Kp e(t) + Ki sum_{s<=t} e(s) dt + Kd (e(t) - e(t-dt)) / dt

Kp, Ki, Kd are fixed 5x5 diagonal gain matrices (README Section 3.2) - never learned;
see `tuning/` for how they are set. Which terms are active (P-only / PD / full PID)
is a per-task configuration choice, not hardcoded here (README Section 3.2, Section
8.6 ablation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data_collection.writer import GRIP_POS_DIM, GRIPPER_STATE_DIM

Q_DIM = GRIP_POS_DIM + GRIPPER_STATE_DIM


@dataclass
class PIDGains:
    """Diagonal gain matrices, stored as (5,) vectors (README Section 3.2)."""

    kp: np.ndarray  # shape (5,)
    ki: np.ndarray = None  # shape (5,), all-zero if unused (P-only / PD configs)
    kd: np.ndarray = None  # shape (5,), all-zero if unused
    integral_clamp: float = 1.0  # anti-windup bound on the accumulated integral term

    def __post_init__(self):
        if self.ki is None:
            self.ki = np.zeros(Q_DIM)
        if self.kd is None:
            self.kd = np.zeros(Q_DIM)


class PIDController:
    """Stateful discrete PID accumulator - one instance per deployment episode
    (`correction/controller.py` owns the instance and calls `reset()` between
    episodes)."""

    def __init__(self, gains: PIDGains, dt: float):
        self.gains = gains
        self.dt = dt
        self._integral = np.zeros(Q_DIM)
        self._prev_error: np.ndarray | None = None

    def reset(self) -> None:
        self._integral[:] = 0.0
        self._prev_error = None

    def update(self, error: np.ndarray) -> np.ndarray:
        """Feed the latest tracking error e(t) (README Section 3.2); returns u_PID(t)."""
        self._integral += error * self.dt
        self._integral = np.clip(
            self._integral, -self.gains.integral_clamp, self.gains.integral_clamp
        )
        derivative = (
            np.zeros_like(error)
            if self._prev_error is None
            else (error - self._prev_error) / self.dt
        )
        self._prev_error = error
        return self.gains.kp * error + self.gains.ki * self._integral + self.gains.kd * derivative
