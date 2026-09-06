"""SM + IGSO(3) training loss — Variant A.

For Euclidean components: standard DDPM variance-preserving noise.
  x_τ = √ᾱ_τ · x₀ + σ_τ · ε,   ε ~ N(0, I)
  target: ε

For SO(3) components: geometric perturbation in the Lie algebra.
  q_τ = q₀ ⊗ exp(σ_τ · ω),   ω ~ N(0, I₃)   ← isotropic Gaussian in so(3)
  target: push_forward(q₀, ω) ∈ ℝ⁴            ← ambient representation of ω

Loss: L_igso3 = E[||target − ε_θ(x_τ, τ, z)||²]

The model interface is identical to DDPM (same architecture, predicts ambient
ℝ^step_dim), so checkpoints for this variant CAN use the existing
guided_sampler (DDPM reverse step) with quaternion renormalization after each
step.  Full geometric DDPM inference is a TODO.

Why "geometric" rather than exact IGSO(3)?
The exact IGSO(3) heat kernel requires an infinite Wigner D-matrix series
(50–100 terms per sample).  Using a Lie-algebra Gaussian (wrapped Normal on
SO(3)) gives indistinguishable results at moderate noise levels and is one
randn call.  This approximation is standard in SE(3) diffusion literature.

References
----------
Leach et al. (2022) "Denoising Diffusion Probabilistic Models on SO(3) for
  Rotational Alignment"
Yim et al. (2023) "SE(3) diffusion model with application to protein backbone
  generation"
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser
from src.diffuser.training.manifold_config import ManifoldTrainingConfig
from src.diffuser.training.manifold_ops import quat_multiply, quat_push_forward_batch


def igso3_loss(
    model: TrajectoryDiffuser,
    schedule: NoiseSchedule,
    x0: torch.Tensor,
    z_t: torch.Tensor,
    manifold_cfg: ManifoldTrainingConfig,
) -> torch.Tensor:
    """L_igso3 = E[||target − ε_θ(x_τ, τ, z)||²].

    For Euclidean slices, target = Gaussian noise eps.
    For SO(3) slices, target = push_forward(q₀, ω) — the ambient representation
    of the Lie-algebra noise used to perturb q₀.

    Args:
        x0:           (batch, H, step_dim) clean trajectory windows.
        z_t:          (batch, obs_dim) observation conditioning.
        manifold_cfg: which slices in step_dim are SO(3).
    """
    batch, H, step_dim = x0.shape
    device = x0.device

    tau = torch.randint(0, schedule.num_timesteps, (batch,), device=device)
    alpha_bar = schedule.alpha_bars.to(device)[tau].view(batch, 1, 1)
    sigma_tau = torch.sqrt(1.0 - alpha_bar)  # (batch, 1, 1)

    # ── Euclidean forward process (default for all dims) ─────────────────────
    eps = torch.randn_like(x0)
    x_tau = torch.sqrt(alpha_bar) * x0 + sigma_tau * eps
    target = eps.clone()

    # ── SO(3) forward process (override quaternion slices) ───────────────────
    for sl_cfg in manifold_cfg.so3_slices:
        sl = sl_cfg.step_slice
        q0_sl = x0[..., sl]  # (batch, H, 4)

        # ω ~ N(0, σ_τ² · I₃) — one sample per (batch, H) element
        sigma_h = sigma_tau.expand(batch, H, 1)              # (batch, H, 1)
        omega = sigma_h * torch.randn(batch, H, 3, device=device, dtype=x0.dtype)

        # q_τ = q₀ ⊗ exp(ω)
        angle = torch.norm(omega, dim=-1, keepdim=True)      # (batch, H, 1)
        safe = angle > 1e-8
        axis = torch.where(safe, omega / angle, omega)       # (batch, H, 3)
        delta_q = F.normalize(
            torch.cat([torch.cos(angle / 2.0), torch.sin(angle / 2.0) * axis], dim=-1),
            dim=-1,
        )  # (batch, H, 4)
        q_tau = F.normalize(quat_multiply(q0_sl, delta_q), dim=-1)

        # Override x_tau and target for this slice
        x_tau = x_tau.clone()
        x_tau[..., sl] = q_tau

        # target for SO(3): ambient representation of ω at base point q₀
        target = target.clone()
        target[..., sl] = quat_push_forward_batch(q0_sl, omega)  # (batch, H, 4)

    # ── Model forward + loss ─────────────────────────────────────────────────
    eps_pred = model(x_tau, tau, z_t)
    return F.mse_loss(eps_pred, target)
