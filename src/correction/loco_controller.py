"""Locomotion deployment controller with motion-based guidance (WOLF).

Motion guidance computes e_t as a *movement* deviation rather than a *positional* deviation:

    Δq_hat  = motion from q_real_{t-1} to q_hat_t   (what the diffuser planned)
    Δq_real = motion from q_real_{t-1} to q_real_t  (what actually happened)
    e_t     = Δq_hat - Δq_real

For Euclidean state dimensions this reduces to the standard absolute error (q_hat - q_real).
For SO(3) dimensions (Ant body quaternion) it computes the difference of relative rotations in
the Lie algebra — correcting angular velocity deviation rather than absolute orientation error,
which is invariant to the global orientation reference frame.

Usage
-----
    from src.correction.loco_controller import LocoController
    controller = LocoController(model, schedule, pid, spec, w=w, gamma=gamma, device=device)
    controller.reset()
    for step in episode:
        action = controller.act(obs)
        obs, reward, done, truncated, _ = env.step(action)
"""

from __future__ import annotations

import numpy as np
import torch

from src.correction.error_modes import ErrorMode
from src.correction.guided_sampler import guided_sample
from src.correction.pid import PIDController
from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser
from src.diffuser.training.so3_normalizer import SO3SliceNormalizer
from src.envs.task_specs import TaskSpec


class LocoController:
    """Motion-based guidance controller for locomotion tasks (Hopper, HalfCheetah, Walker2d, Ant).

    Key difference from TestTimeController:
      - Stores q_real_{t-1} to compute Δq_real = motion(prev → actual)
      - Error = Δq_hat - Δq_real  (movement deviation in Lie algebra)
      - No ActionCorrector — locomotion does not use action-space residuals

    Euclidean note: for all-Euclidean tasks (Hopper/HalfCheetah/Walker2d), the motion error
    is numerically identical to absolute position error.  The distinction is only meaningful
    for SO(3) components (Ant body quaternion), where it corrects angular velocity rather
    than absolute orientation.
    """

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
        kd_d: float = 0.0,
        ki_d: float = 0.0,
        integral_clamp_d: float = 1.0,
        norm_mean: np.ndarray | None = None,
        norm_std: np.ndarray | None = None,
        so3_norms: list[SO3SliceNormalizer] | None = None,
        z_input_norm_mean: np.ndarray | None = None,
        z_input_norm_std: np.ndarray | None = None,
        prediction_type: str = "eps",
        delta_q_model: bool = False,
        warm_start_tau: int = 0,
        num_inference_steps: int | None = None,
        k_exec: int = 16,
    ):
        self.model = model.to(device).eval()
        self.schedule = schedule
        self.pid = pid
        self.spec = spec
        self.w = w
        self.gamma = gamma
        self.device = device
        self.error_mode = error_mode
        self.kd_d = kd_d
        self.ki_d = ki_d
        self.integral_clamp_d = integral_clamp_d
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.so3_norms = so3_norms
        self.prediction_type = prediction_type
        self.delta_q_model = delta_q_model
        self.warm_start_tau = warm_start_tau
        self.num_inference_steps = num_inference_steps
        self.k_exec = k_exec

        self._z_mean_t = (
            torch.as_tensor(z_input_norm_mean, dtype=torch.float32, device=device)
            if z_input_norm_mean is not None else None
        )
        self._z_std_t = (
            torch.as_tensor(z_input_norm_std, dtype=torch.float32, device=device)
            if z_input_norm_std is not None else None
        )

        self._q_hat_next: np.ndarray | None = None   # diffuser's prediction for the upcoming step
        self._q_real_prev: np.ndarray | None = None  # q_real at previous step
        self.q_hat_guided: np.ndarray | None = None  # current step's guided prediction (rendering)
        self._x_plan: torch.Tensor | None = None     # last clean plan, original space (warm start)
        self._step_count: int = 0                    # total steps since last reset

    def reset(self) -> None:
        self.pid.reset()
        self._q_hat_next = None
        self._q_real_prev = None
        self.q_hat_guided = None
        self._x_plan = None
        self._step_count = 0

    def act(self, obs) -> np.ndarray:
        """One control step. Returns the action a_t to execute.

        Replanning runs every k_exec steps (or on the first call after reset).
        Between replan calls the stored plan is executed step-by-step, so
        guided_sample is called only once per k_exec environment steps.
        """
        q_real = self.spec.obs_to_q(obs)
        lie_zeros = np.zeros(self.spec.manifold.lie_dim, dtype=np.float32)
        step_in_window = self._step_count % self.k_exec

        # ── Replan every k_exec steps (or when no plan exists yet) ───────────
        if step_in_window == 0 or self._x_plan is None:
            if self.error_mode == ErrorMode.NONE:
                u_pid_lie = lie_zeros
            elif self._q_hat_next is not None and self._q_real_prev is not None:
                error = self._motion_error(self._q_hat_next, q_real, self._q_real_prev)
                u_pid_lie = self.pid.update(error)
            else:
                u_pid_lie = lie_zeros

            z_t = self._encode(obs)
            x_init, start_tau = self._prepare_warm_start()
            x = guided_sample(
                self.model, self.schedule, z_t, u_pid_lie,
                self.spec.manifold, self._q_hat_next, self.w, self.gamma,
                kd_d=self.kd_d,
                ki_d=self.ki_d,
                integral_clamp_d=self.integral_clamp_d,
                normalizer_mean=self.norm_mean,
                normalizer_std=self.norm_std,
                so3_normalizers=self.so3_norms,
                prediction_type=self.prediction_type,
                num_inference_steps=self.num_inference_steps,
                delta_q_model=self.delta_q_model,
                x_init=x_init,
                start_tau=start_tau,
            )
            self._x_plan = x.detach()

        # ── Execute from stored plan ──────────────────────────────────────────
        q_hat_all, actions_all = self.model.split(self._x_plan)
        H = q_hat_all.shape[1]

        action = actions_all[0, step_in_window].cpu().numpy()

        # q_hat_guided: current step's prediction (for rendering)
        cur_dq_or_q = q_hat_all[0, step_in_window].cpu().numpy()
        if self.delta_q_model:
            # apply_delta_q handles SO(3) components via Exp map; reduces to addition for
            # all-Euclidean tasks (Hopper/HalfCheetah/Walker2d)
            self.q_hat_guided = self.spec.manifold.apply_delta_q(q_real, cur_dq_or_q)
        else:
            self.q_hat_guided = cur_dq_or_q.copy()

        # _q_hat_next: reference for PID error at the next replan boundary.
        # delta_q model: q_hat_all[i] IS the predicted motion for step i → use directly.
        # absolute model: motion from step i to i+1 is q_hat_all[i+1] → use next index.
        if self.delta_q_model:
            self._q_hat_next = q_hat_all[0, step_in_window].cpu().numpy()
        else:
            next_in_plan = min(step_in_window + 1, H - 1)
            self._q_hat_next = q_hat_all[0, next_in_plan].cpu().numpy()

        self._q_real_prev = q_real
        self._step_count += 1
        return action

    def predict_unguided(self, obs) -> np.ndarray:
        """Sample one trajectory with w=0 (no guidance). Returns predicted next state.

        Used for three-panel GIF visualization: shows what the diffuser expects
        in the absence of any guidance correction.
        Called AFTER act() so _q_hat_next reflects the current planning state.
        When delta_q_model=True, reconstructs the predicted next state by adding
        the predicted Δq to the current q_real.
        """
        z_t = self._encode(obs)
        lie_zeros = np.zeros(self.spec.manifold.lie_dim, dtype=np.float32)
        with torch.no_grad():
            x = guided_sample(
                self.model, self.schedule, z_t, lie_zeros,
                self.spec.manifold, self._q_hat_next, 0.0, self.gamma,
                normalizer_mean=self.norm_mean,
                normalizer_std=self.norm_std,
                so3_normalizers=self.so3_norms,
                prediction_type=self.prediction_type,
                delta_q_model=self.delta_q_model,
            )
        q_hat, _ = self.model.split(x)
        dq_or_q = q_hat[0, 0].cpu().numpy()
        if self.delta_q_model:
            q_real = self.spec.obs_to_q(obs)
            return self.spec.manifold.apply_delta_q(q_real, dq_or_q)
        return dq_or_q

    # ------------------------------------------------------------------

    def _prepare_warm_start(self) -> tuple[torch.Tensor | None, int | None]:
        """Shift previous plan by k_exec steps, forward-diffuse to warm_start_tau.

        Returns (x_init, start_tau) ready to pass to guided_sample, or (None, None)
        when warm start is disabled or no plan is stored yet.

        Re-normalization is Euclidean only (mean/std).
        - delta_q_model=True:  always valid (Lie-algebra space is all Euclidean).
        - delta_q_model=False: not supported for tasks with SO(3) components because the
          quaternion slices require non-Euclidean renormalization; returns (None, None).
        """
        if self.warm_start_tau == 0 or self._x_plan is None:
            return None, None
        if not self.delta_q_model and self.spec.manifold.has_so3:
            return None, None

        x_plan = self._x_plan  # (1, H, step_dim), in original (denormalized) space
        H = x_plan.shape[1]
        step_dim = x_plan.shape[2]

        # Re-normalize to model space (Euclidean; SO3 tasks not supported here)
        if self.norm_mean is not None:
            mean_t = torch.as_tensor(self.norm_mean, dtype=x_plan.dtype, device=self.device)
            std_t  = torch.as_tensor(self.norm_std,  dtype=x_plan.dtype, device=self.device)
            x_norm = (x_plan - mean_t) / std_t
        else:
            x_norm = x_plan

        # Shift by k_exec: carry over the un-executed tail; pad the last k_exec steps
        # with zeros in normalized space (zero = no prior → ~sqrt(1-ᾱ)·ε after diffusion)
        k = min(self.k_exec, H)
        x_shifted = torch.zeros(1, H, step_dim, dtype=x_norm.dtype, device=self.device)
        x_shifted[:, : H - k, :] = x_norm[:, k:, :]

        # Forward diffusion to warm_start_tau
        ab = self.schedule.alpha_bars[self.warm_start_tau].to(self.device)
        eps = torch.randn_like(x_shifted)
        x_init = torch.sqrt(ab) * x_shifted + torch.sqrt(1.0 - ab) * eps

        return x_init, self.warm_start_tau

    # ------------------------------------------------------------------

    def _motion_error(
        self,
        q_hat_or_dq: np.ndarray,
        q_real: np.ndarray,
        q_real_prev: np.ndarray,
    ) -> np.ndarray:
        """e_t = Δq_hat - Δq_real in Lie algebra coordinates.

        delta_q_model=False (absolute q model):
            Δq_hat  = compute_error(q_hat,  q_real_prev)
            Δq_real = compute_error(q_real, q_real_prev)
            (Euclidean: reduces to q_hat - q_real)

        delta_q_model=True (Δq model, q_hat_or_dq IS the predicted motion):
            Δq_hat  = q_hat_or_dq  (model output directly)
            Δq_real = compute_error(q_real, q_real_prev)
        """
        if self.delta_q_model:
            dq_hat = q_hat_or_dq  # model already outputs motion vector
        elif self.error_mode == ErrorMode.EUCLIDEAN:
            dq_hat = self.spec.manifold.compute_error_flat(q_hat_or_dq, q_real_prev)
        else:
            dq_hat = self.spec.manifold.compute_error(q_hat_or_dq, q_real_prev)

        if self.error_mode == ErrorMode.EUCLIDEAN:
            dq_real = self.spec.manifold.compute_error_flat(q_real, q_real_prev)
        else:
            dq_real = self.spec.manifold.compute_error(q_real, q_real_prev)
        return dq_hat - dq_real

    def _encode(self, obs) -> torch.Tensor:
        flat = self.spec.obs_to_z(obs)
        z = torch.as_tensor(flat, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self._z_mean_t is not None:
            z = (z - self._z_mean_t) / self._z_std_t
        return z
