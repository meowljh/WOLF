"""Discrete PID control law (WOLF README Section 3.2):

    u_PID(t) = Kp e(t) + Ki sum_{s<=t} e(s) dt + Kd (e(t) - e(t-dt)) / dt

e(t) and u_PID(t) both live in the Lie algebra of the task's state manifold
(ℝ^lie_dim from StateManifold.compute_error).  For Fetch this is identical to
the previous ℝ^5 formulation; for tasks with SO(3) components lie_dim is 3
smaller than ambient_dim because SO(3) contributes ℝ^3, not ℝ^4.

Kp, Ki, Kd are fixed diagonal gain matrices stored as (lie_dim,) vectors —
never learned; see `tuning/` for how they are set.  Which terms are active
(P-only / PD / full PID) is a per-task configuration choice, not hardcoded
here (README Section 3.2, Section 8.6 ablation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PIDGains:
    """Diagonal gain matrices, stored as (lie_dim,) vectors."""

    kp: np.ndarray          # shape (lie_dim,)
    ki: np.ndarray | None = None   # None -> all-zero (P-only / PD configs)
    kd: np.ndarray | None = None   # None -> all-zero
    integral_clamp: float = 1.0

    def __post_init__(self):
        dim = self.kp.shape[0]
        if self.ki is None:
            self.ki = np.zeros(dim)
        if self.kd is None:
            self.kd = np.zeros(dim)

    @classmethod
    def zeros(cls, lie_dim: int) -> "PIDGains":
        return cls(kp=np.zeros(lie_dim))


class PIDController:
    """Stateful discrete PID accumulator — one instance per deployment episode.

    `lie_dim` matches the StateManifold's lie_dim, NOT the ambient q dimension.
    `controller.py` owns the instance and calls `reset()` between episodes.
    """

    def __init__(self, gains: PIDGains, dt: float):
        self.gains = gains
        self.dt = dt
        self._lie_dim = gains.kp.shape[0]
        self._integral = np.zeros(self._lie_dim)
        self._prev_error: np.ndarray | None = None

    def reset(self) -> None:
        self._integral[:] = 0.0
        self._prev_error = None

    def update(self, error: np.ndarray) -> np.ndarray:
        """Feed e(t) ∈ ℝ^lie_dim (from StateManifold.compute_error); return u_PID(t)."""
        self._integral += error * self.dt
        self._integral = np.clip(
            self._integral, -self.gains.integral_clamp, self.gains.integral_clamp
        )
        derivative = (
            np.zeros(self._lie_dim)
            if self._prev_error is None
            else (error - self._prev_error) / self.dt
        )
        self._prev_error = error.copy()
        return (
            self.gains.kp * error
            + self.gains.ki * self._integral
            + self.gains.kd * derivative
        )
