"""Flat DDPM training loss — Baseline variant.

Treats the entire trajectory as Euclidean ℝ^step_dim, ignoring any SO(3)
structure that may be present in quaternion slices.  This is the comparison
baseline against FM (Variant B) and SM+IGSO(3) (Variant A).

x0-parameterization (default):
    L = E[||x0 − x0_θ(x_τ, τ, z)||²]
    Model predicts the clean trajectory directly.  The gradient from EVERY
    noise level requires the model to condition on z_t (because x0 is
    goal-conditioned), producing a strong signal for obs_proj / z_cond_mlp.

eps-parameterization (legacy, prediction_type="eps"):
    L = E[||ε − ε_θ(x_τ, τ, z)||²]
    At high noise levels the optimal prediction is largely goal-independent,
    giving a weak conditioning gradient.  Kept for backward compatibility.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser
from src.diffuser.training.manifold_config import ManifoldTrainingConfig


def ddpm_loss(
    model: TrajectoryDiffuser,
    schedule: NoiseSchedule,
    x0: torch.Tensor,
    z_t: torch.Tensor,
    manifold_cfg: ManifoldTrainingConfig | None = None,
    prediction_type: str = "x0",
) -> torch.Tensor:
    """DDPM loss with configurable parameterization.

    Args:
        x0:               (batch, H, step_dim) clean trajectory windows.
        z_t:              (batch, obs_dim) normalized observation conditioning.
        manifold_cfg:     accepted but ignored — flat DDPM treats everything as ℝ^n.
        prediction_type:  "x0" (default) or "eps".
    """
    batch = x0.shape[0]
    device = x0.device

    tau = torch.randint(0, schedule.num_timesteps, (batch,), device=device)
    alpha_bar = schedule.alpha_bars.to(device)[tau].view(batch, 1, 1)

    eps = torch.randn_like(x0)
    x_tau = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * eps

    pred = model(x_tau, tau, z_t)

    if prediction_type == "x0":
        return F.mse_loss(pred, x0)
    else:
        return F.mse_loss(pred, eps)
