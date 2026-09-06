"""Deployment loop (WOLF README Section 3.3 / Appendix A).

Five error modes (ErrorMode) span a no-guidance baseline plus two independent axes:
  - Mode 0 (NONE):      plain diffuser, no PID, no guidance — ablation baseline
  - Mode A (EUCLIDEAN): flat e(t), score guidance
  - Mode B (MANIFOLD):  SO(3) Log map e(t), score guidance          [DEFAULT]
  - Mode C (ACTION):    SO(3) Log map e(t), action-space correction only
  - Mode D (COMBINED):  SO(3) Log map e(t), score guidance + action correction

Default is Mode B.  For all-Euclidean tasks (Fetch, most Adroit) Modes A and B
are identical; the only difference between Mode 0 and the rest is whether e(t)
drives the diffusion at all.

See README Appendix A for the full ablation design and evaluation protocol.
"""

from __future__ import annotations

import numpy as np
import torch

from src.correction.action_correction import ActionCorrector
from src.correction.error_modes import ErrorMode
from src.correction.guided_sampler import guided_sample
from src.correction.pid import PIDController
from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser
from src.diffuser.training.so3_normalizer import SO3SliceNormalizer
from src.envs.task_specs import TaskSpec


class TestTimeController:
    """README Section 3.3, steps 1-6, as a single callable per control step."""

    def __init__(
        self,
        model: TrajectoryDiffuser,
        schedule: NoiseSchedule,
        pid: PIDController,
        spec: TaskSpec,
        w: float,
        gamma: float,
        device: str = "cpu",
        error_mode: ErrorMode = ErrorMode.MANIFOLD,
        action_corrector: ActionCorrector | None = None,
        kd_d: float = 0.0,
        ki_d: float = 0.0,
        integral_clamp_d: float = 1.0,
        norm_mean: np.ndarray | None = None,
        norm_std: np.ndarray | None = None,
        so3_norms: list[SO3SliceNormalizer] | None = None,
        z_input_norm_mean: np.ndarray | None = None,
        z_input_norm_std: np.ndarray | None = None,
        prediction_type: str = "eps",
    ):
        self.model = model.to(device).eval()
        self.schedule = schedule
        self.pid = pid
        self.spec = spec
        self.w = w
        self.gamma = gamma
        self.device = device
        self.error_mode = error_mode
        self.action_corrector = action_corrector
        self.kd_d = kd_d
        self.ki_d = ki_d
        self.integral_clamp_d = integral_clamp_d
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.so3_norms = so3_norms
        self.prediction_type = prediction_type
        # Pre-convert z normalizer to tensors for fast per-step encoding
        self._z_mean_t = (
            torch.as_tensor(z_input_norm_mean, dtype=torch.float32, device=device)
            if z_input_norm_mean is not None else None
        )
        self._z_std_t = (
            torch.as_tensor(z_input_norm_std, dtype=torch.float32, device=device)
            if z_input_norm_std is not None else None
        )
        self._q_hat_next: np.ndarray | None = None

    def reset(self) -> None:
        self.pid.reset()
        self._q_hat_next = None

    def act(self, obs: dict) -> np.ndarray:
        """Returns a_t to execute on the real robot (README Section 3.3)."""
        q_real = self.spec.obs_to_q(obs)
        lie_zeros = np.zeros(self.spec.manifold.lie_dim, dtype=np.float32)

        # --- Mode 0 (NONE): plain diffuser, no guidance whatsoever ---
        if self.error_mode == ErrorMode.NONE:
            z_t = self._encode(obs)
            x = guided_sample(
                self.model, self.schedule, z_t, lie_zeros,
                self.spec.manifold, self._q_hat_next, self.w, self.gamma,
                normalizer_mean=self.norm_mean,
                normalizer_std=self.norm_std,
                so3_normalizers=self.so3_norms,
                prediction_type=self.prediction_type,
            )
            q_hat, actions = self.model.split(x)
            self._q_hat_next = q_hat[0, 0].cpu().numpy()
            return actions[0, 0].cpu().numpy()

        # --- e(t) and PID update (Modes A/B/C/D) ---
        if self._q_hat_next is not None:
            error     = self._compute_error(self._q_hat_next, q_real)
            u_pid_lie = self.pid.update(error)
        else:
            error     = lie_zeros
            u_pid_lie = lie_zeros

        # --- score guidance signal (Modes A, B, D — zero for Mode C) ---
        u_score = lie_zeros if self.error_mode == ErrorMode.ACTION else u_pid_lie

        # --- diffuser sample with denoising-time PID ---
        z_t = self._encode(obs)
        x = guided_sample(
            self.model, self.schedule, z_t, u_score,
            self.spec.manifold, self._q_hat_next, self.w, self.gamma,
            kd_d=self.kd_d,
            ki_d=self.ki_d,
            integral_clamp_d=self.integral_clamp_d,
            normalizer_mean=self.norm_mean,
            normalizer_std=self.norm_std,
            so3_normalizers=self.so3_norms,
            prediction_type=self.prediction_type,
        )
        q_hat, actions = self.model.split(x)

        a_t = actions[0, 0].cpu().numpy()

        # --- action-space residual correction (Modes C, D) ---
        if self.action_corrector is not None and self.error_mode in (
            ErrorMode.ACTION, ErrorMode.COMBINED
        ):
            a_t = a_t + self.action_corrector.apply(error)

        self._q_hat_next = q_hat[0, 0].cpu().numpy()
        return a_t

    # ------------------------------------------------------------------

    def _compute_error(self, q_hat: np.ndarray, q_real: np.ndarray) -> np.ndarray:
        """Dispatch e(t) computation to the selected mode. Not called for NONE."""
        if self.error_mode == ErrorMode.EUCLIDEAN:
            return self.spec.manifold.compute_error_flat(q_hat, q_real)
        return self.spec.manifold.compute_error(q_hat, q_real)

    def _encode(self, obs: dict) -> torch.Tensor:
        flat = self.spec.obs_to_z(obs)
        z = torch.as_tensor(flat, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self._z_mean_t is not None:
            z = (z - self._z_mean_t) / self._z_std_t
        return z
