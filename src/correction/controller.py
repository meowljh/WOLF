"""Deployment loop (WOLF README Section 3.3): encode -> guided sample -> execute ->
measure -> update PID -> repeat. No network weight is touched anywhere here; no
simulator, world model, or estimator of any kind is invoked (README Section 3.3).
"""

from __future__ import annotations

import numpy as np
import torch

from src.correction.guided_sampler import guided_sample
from src.correction.pid import PIDController
from src.data_collection.collect_diffuser_dataset import obs_to_q
from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser


class TestTimeController:
    """README Section 3.3, steps 1-6, as a single callable per control step."""

    def __init__(
        self,
        model: TrajectoryDiffuser,
        schedule: NoiseSchedule,
        pid: PIDController,
        w: float,
        gamma: float,
        has_object: bool,
        device: str = "cpu",
    ):
        self.model = model.to(device).eval()
        self.schedule = schedule
        self.pid = pid
        self.w = w
        self.gamma = gamma
        self.has_object = has_object
        self.device = device
        self._q_hat_next: np.ndarray | None = None  # this step's prediction, from the *previous* call

    def reset(self) -> None:
        self.pid.reset()
        self._q_hat_next = None

    def act(self, obs: dict) -> np.ndarray:
        """Returns a_t to execute on the real robot (README Section 3.3)."""
        q_real = obs_to_q(obs, self.has_object)

        # Step 5 (of the *previous* iteration): compute e(t), update PID.
        if self._q_hat_next is not None:
            error = self._q_hat_next - q_real
            u_pid = self.pid.update(error)
        else:
            u_pid = np.zeros_like(q_real)  # first step: no prior prediction to compare against

        # Steps 1-2: encode + guided sample.
        z_t = self._encode(obs)
        u_pid_t = torch.as_tensor(u_pid, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            x = guided_sample(self.model, self.schedule, z_t, u_pid_t, self.w, self.gamma)
        q_hat, actions = self.model.split(x)

        # Step 3: action to execute now; step "next prediction" retained for the next call.
        a_t = actions[0, 0].cpu().numpy()
        self._q_hat_next = q_hat[0, 0].cpu().numpy()
        return a_t

    def _encode(self, obs: dict) -> torch.Tensor:
        """z_t for adaLN conditioning: the full raw Fetch observation plus the goal
        the policy needs to know about (README Section 3.1's `z_t` is "the current
        real observation" - `desired_goal` is included because it is information the
        diffuser needs and is not otherwise recoverable from `observation` alone;
        `achieved_goal` is omitted as redundant with fields already inside
        `observation` - see `Gymnasium-Robotics/gymnasium_robotics/envs/fetch/fetch_env.py`).
        """
        flat = np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)
        return torch.as_tensor(flat, device=self.device).unsqueeze(0)  # (1, obs_dim)
