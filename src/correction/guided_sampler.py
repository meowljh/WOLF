"""Discrete, implementable form of the PID-guided reverse SDE (WOLF README Section
3.2, "Discrete, Implementable Form"):

    eps_tilde = eps_theta(x_tau, tau, z_t) - sqrt(1 - alpha_bar_tau) * w * Gamma (*) u_PID(t)
    x_{tau-1} = (1/sqrt(alpha_tau)) * (x_tau - (1-alpha_tau)/sqrt(1-alpha_bar_tau) * eps_tilde) + sigma_tau * z

u_PID(t) is computed once per control step (`correction/pid.py`) and held constant
across the whole tau: 1 -> 0 ancestral sampling loop for that one planning call - it
is NOT recomputed per diffusion step.
"""

from __future__ import annotations

import torch

from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import Q_DIM, STEP_DIM, TrajectoryDiffuser


def horizon_decay(horizon: int, gamma: float, device=None) -> torch.Tensor:
    """Gamma = (gamma^0, ..., gamma^{H-1}) (README Section 3.2) - near-term predicted
    states are corrected more than far-future ones."""
    gamma_t = torch.as_tensor(gamma, dtype=torch.float32, device=device)
    return torch.pow(gamma_t, torch.arange(horizon, device=device, dtype=torch.float32))


@torch.no_grad()
def guided_sample(
    model: TrajectoryDiffuser,
    schedule: NoiseSchedule,
    z_t: torch.Tensor,
    u_pid: torch.Tensor,
    w: float,
    gamma: float,
    success: torch.Tensor | None = None,
) -> torch.Tensor:
    """Runs the full guided ancestral sampling loop (tau: T -> 0) for one planning
    call and returns the clean trajectory x (README Section 3.2/3.3).

    Args:
        z_t: current real observation, shape (1, obs_dim), for adaLN conditioning.
        u_pid: this control step's PID correction vector, shape (Q_DIM,) - constant
            across the whole loop below (see module docstring).
        w: guidance strength.
        gamma: horizon-decay base for `horizon_decay`.
        success: if `model.condition_on_success`, the success flag to condition on -
            README Section 4, point 4 says always use success=1 at sampling time.
    """
    device = z_t.device
    horizon = model.horizon
    batch = z_t.shape[0]

    if model.condition_on_success and success is None:
        success = torch.ones(batch, dtype=torch.long, device=device)

    gamma_vec = horizon_decay(horizon, gamma, device=device)  # (H,)
    # Guidance only ever touches the q_hat slice (README Section 3.2): build a
    # (horizon, STEP_DIM) bias with zeros over the action columns.
    guidance_per_step = gamma_vec.unsqueeze(-1) * u_pid.view(1, -1)  # (H, Q_DIM)
    guidance_bias = torch.zeros(horizon, STEP_DIM, device=device)
    guidance_bias[:, :Q_DIM] = guidance_per_step
    guidance_bias = guidance_bias.unsqueeze(0)  # (1, H, STEP_DIM), broadcasts over batch

    x_tau = torch.randn(batch, horizon, STEP_DIM, device=device)

    for tau in range(schedule.num_timesteps - 1, -1, -1):
        tau_batch = torch.full((batch,), tau, dtype=torch.long, device=device)
        eps = model(x_tau, tau_batch, z_t, success=success)

        sigma_tau = schedule.sigma(tau)
        eps_tilde = eps - sigma_tau * w * guidance_bias

        alpha_tau = schedule.alphas[tau]
        alpha_bar_tau = schedule.alpha_bars[tau]
        mean = (x_tau - (1 - alpha_tau) / torch.sqrt(1 - alpha_bar_tau) * eps_tilde) / torch.sqrt(
            alpha_tau
        )

        if tau > 0:
            noise_scale = torch.sqrt(schedule.betas[tau])
            x_tau = mean + noise_scale * torch.randn_like(x_tau)
        else:
            x_tau = mean

    return x_tau
