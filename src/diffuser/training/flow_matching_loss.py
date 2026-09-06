"""Flow Matching training loss — Variant B (FM + SO(3)).

For Euclidean components: Optimal-Transport FM (straight-line conditional paths).
  Source:  x_noise ~ N(0, I)
  Path:    x_t = (1−t)·x_noise + t·x₀
  Target:  u_t = x₀ − x_noise      (constant velocity, independent of t)

For SO(3) components: Riemannian FM (geodesic paths on S³).
  Source:  q_noise ~ Uniform(S³)
  Path:    x_t = slerp(q_noise, q₀, t)
  Target:  u_t = Log_{x_t}(q₀) / (1−t)  [geodesic velocity, in tangent ℝ³]
           then pushed-forward to ambient ℝ⁴ via quat_push_forward_batch

Both share the same MSE loss and the same model interface (ambient ℝ^step_dim).

Loss: L_fm = E[||v_θ(x_t, t, z) − u_t||²]

The model predicts VELOCITY (not noise).  Checkpoints trained with this loss
must be loaded with the flow_sampler (not guided_sampler).

References
----------
Lipman et al. (2022) "Flow Matching for Generative Modeling"
Chen & Lipman (2024) "Riemannian Flow Matching on General Geometries"
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser
from src.diffuser.training.manifold_config import ManifoldTrainingConfig
from src.diffuser.training.manifold_ops import (
    quat_push_forward_batch,
    quat_slerp,
    random_unit_quaternions,
    so3_log_batch,
)


def fm_loss(
    model: TrajectoryDiffuser,
    x0: torch.Tensor,
    z_t: torch.Tensor,
    manifold_cfg: ManifoldTrainingConfig,
    num_timesteps: int = 1000,
) -> torch.Tensor:
    """L_fm = E[||v_θ(x_t, t_int, z) − u_t||²].

    Args:
        x0:            (batch, H, step_dim) clean trajectory windows.
        z_t:           (batch, obs_dim) observation conditioning.
        manifold_cfg:  which slices in step_dim are SO(3) (unit quaternions).
        num_timesteps: model's integer time range T — same T used during training,
                       maps continuous t ∈ [0,1] to int in [0, T−1].
    """
    batch, H, step_dim = x0.shape
    device = x0.device

    # Continuous time t ∈ (ε, 1−ε) — avoid boundary numerics at t=0 and t=1
    t = torch.rand(batch, device=device) * (1.0 - 2e-4) + 1e-4  # (batch,)
    t_int = (t * (num_timesteps - 1)).long()                      # (batch,) for sinusoidal emb

    # ── Source distribution ──────────────────────────────────────────────────
    x_noise = torch.randn_like(x0)
    for sl_cfg in manifold_cfg.so3_slices:
        sl = sl_cfg.step_slice
        x_noise[..., sl] = random_unit_quaternions(
            (batch, H), device=device, dtype=x0.dtype
        )

    # ── Interpolation: x_t ──────────────────────────────────────────────────
    t_bcast = t.view(batch, 1, 1)
    x_t = (1.0 - t_bcast) * x_noise + t_bcast * x0   # Euclidean default

    for sl_cfg in manifold_cfg.so3_slices:
        sl = sl_cfg.step_slice
        # slerp expects t with same leading dims as q0/q1: (batch, H)
        t_h = t.unsqueeze(-1).expand(batch, H)   # (batch, H)
        x_t = x_t.clone()
        x_t[..., sl] = quat_slerp(x_noise[..., sl], x0[..., sl], t_h)

    # ── Target velocity: u_t ────────────────────────────────────────────────
    u_t = x0 - x_noise  # Euclidean: constant velocity, (batch, H, step_dim)

    for sl_cfg in manifold_cfg.so3_slices:
        sl = sl_cfg.step_slice
        # Riemannian FM target: Log_{x_t}(x₀) / (1−t), pushed-forward to ℝ⁴
        one_minus_t = (1.0 - t).view(batch, 1, 1).expand(batch, H, 1)  # (batch, H, 1)
        u_lie = so3_log_batch(x_t[..., sl], x0[..., sl]) / one_minus_t  # (batch, H, 3)
        u_t = u_t.clone()
        u_t[..., sl] = quat_push_forward_batch(x_t[..., sl], u_lie)     # (batch, H, 4)

    # ── Model forward + loss ─────────────────────────────────────────────────
    v_pred = model(x_t, t_int, z_t)   # (batch, H, step_dim)
    return F.mse_loss(v_pred, u_t)
