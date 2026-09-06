"""FM ODE Euler integrator — inference counterpart of the DDPM guided_sampler.

Integrates the learned velocity field v_θ(x_t, t, z) from t=0 (noise source)
to t=1 (clean data) using uniform Euler steps.

Euler step (per dimension type)
--------------------------------
Euclidean:   x_{t+dt} = x_t + ṽ · dt
SO(3):       q_{t+dt} = Exp_{q_t}(ω̃ · dt)   — geodesic step on S³

Guidance mechanism
------------------
Pass guidance_traj (B, H, step_dim) and w ∈ (0, 1] to bias sampling toward
a target trajectory.  Each Euler step blends the Tweedie-predicted final
state/rotation toward the target BEFORE the step is taken.

Euclidean (Tweedie blending):
  x̂₁  = x_t + (1−t) · v
  ṽ    = (1−w)·v  +  w·(x_target − x_t)/(1−t)

SO(3) (slerp on S³ — not additive in Lie algebra):
  q̂₁  = Exp_{q_t}(ω·(1−t))          ← Tweedie on S³
  q̃₁  = slerp(q̂₁, q_target, w)      ← blend toward target on S³
  ω̃   = Log_{q_t}(q̃₁) / (1−t)       ← recompute velocity
  q_{t+dt} = Exp_{q_t}(ω̃·dt)        ← Riemannian step

The slerp operates in quaternion space (SO(3) multiplication structure),
not in the Lie algebra (ω-space addition).  This respects the manifold
for any guidance magnitude and avoids overshooting for large corrections.
"""

from __future__ import annotations

import torch

from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser
from src.diffuser.training.manifold_config import ManifoldTrainingConfig
from src.diffuser.training.manifold_ops import (
    quat_exp_step,
    quat_pull_back_batch,
    quat_push_forward_batch,
    quat_slerp,
    random_unit_quaternions,
    so3_log_batch,
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@torch.no_grad()
def flow_sample(
    model: TrajectoryDiffuser,
    z_t: torch.Tensor,
    manifold_cfg: ManifoldTrainingConfig,
    num_steps: int = 100,
    num_timesteps: int = 1000,
    guidance_traj: torch.Tensor | None = None,
    w: float = 0.0,
) -> torch.Tensor:
    """ODE Euler integration: noise (t=0) → trajectory (t=1).

    Args:
        model:          TrajectoryDiffuser trained with fm_loss.
        z_t:            (batch, obs_dim) conditioning observation.
        manifold_cfg:   SO(3) slice specification for this task.
        num_steps:      Number of Euler steps (50–100 is typical).
        num_timesteps:  Must match T used during FM training.
        guidance_traj:  (batch, H, step_dim) target trajectory. None or w=0
                        disables guidance entirely.
        w:              Guidance strength ∈ [0, 1].
                        0 → unguided model output.
                        1 → steer Tweedie prediction fully to target each step.

    Returns:
        (batch, H, step_dim) sampled trajectory at t=1.
    """
    device = z_t.device
    batch = z_t.shape[0]
    H = model.horizon
    step_dim = model.step_dim
    dt = 1.0 / num_steps

    # ── Source distribution ───────────────────────────────────────────────────
    x_t = torch.randn(batch, H, step_dim, device=device, dtype=z_t.dtype)
    for sl_cfg in manifold_cfg.so3_slices:
        x_t[..., sl_cfg.step_slice] = random_unit_quaternions(
            (batch, H), device=device, dtype=z_t.dtype
        )

    use_guidance = guidance_traj is not None and w > 0.0
    so3_mask = _build_so3_mask(step_dim, manifold_cfg, device) if use_guidance else None

    # ── Euler ODE integration ─────────────────────────────────────────────────
    for i in range(num_steps):
        t_float = i * dt
        one_minus_t = max(1.0 - t_float, 1e-4)

        t_int = torch.tensor(
            [int(t_float * (num_timesteps - 1))], dtype=torch.long, device=device
        ).expand(batch)

        v = model(x_t, t_int, z_t)  # (batch, H, step_dim)

        if use_guidance:
            v = _apply_guidance(
                x_t, v, guidance_traj, manifold_cfg,
                so3_mask, w, one_minus_t, device,
            )

        # Euclidean Euler step (all dims first; SO(3) overridden below)
        x_t_new = x_t + v * dt

        # SO(3): Riemannian Exp map step — must use x_t BEFORE the update above
        for sl_cfg in manifold_cfg.so3_slices:
            sl = sl_cfg.step_slice
            v_lie = quat_pull_back_batch(x_t[..., sl], v[..., sl])  # (B, H, 3)
            x_t_new[..., sl] = quat_exp_step(x_t[..., sl], v_lie * dt)

        x_t = x_t_new

    return x_t


# ---------------------------------------------------------------------------
# Guidance helpers
# ---------------------------------------------------------------------------


def _build_so3_mask(
    step_dim: int,
    manifold_cfg: ManifoldTrainingConfig,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask of SO(3) quaternion indices within step_dim."""
    mask = torch.zeros(step_dim, dtype=torch.bool, device=device)
    for sl_cfg in manifold_cfg.so3_slices:
        mask[sl_cfg.start : sl_cfg.stop] = True
    return mask


def _apply_guidance(
    x_t: torch.Tensor,
    v: torch.Tensor,
    guidance_traj: torch.Tensor,
    manifold_cfg: ManifoldTrainingConfig,
    so3_mask: torch.Tensor,
    w: float,
    one_minus_t: float,
    device: torch.device,
) -> torch.Tensor:
    """Return guided velocity field.

    Euclidean dims: Tweedie-blend velocity toward target.
    SO(3) dims:     slerp Tweedie prediction toward target on S³, then recompute ω.
    """
    v_guided = v.clone()
    g = guidance_traj.to(device=device, dtype=x_t.dtype)  # (B, H, step_dim)

    # ── Euclidean: blend velocity toward target ───────────────────────────────
    # ṽ = (1−w)·v + w·(x_target − x_t) / (1−t)
    euc = ~so3_mask  # boolean index of Euclidean dims
    if euc.any():
        v_guided[..., euc] = (
            (1.0 - w) * v[..., euc]
            + w * (g[..., euc] - x_t[..., euc]) / one_minus_t
        )

    # ── SO(3): slerp Tweedie prediction toward target ─────────────────────────
    for sl_cfg in manifold_cfg.so3_slices:
        sl = sl_cfg.step_slice
        q_t = x_t[..., sl]   # (B, H, 4) — current rotation on S³
        q_tgt = g[..., sl]   # (B, H, 4) — target rotation

        # Pull back predicted 4-velocity to tangent ℝ³
        omega_pred = quat_pull_back_batch(q_t, v[..., sl])  # (B, H, 3)

        # Tweedie: predicted final rotation via geodesic from q_t
        q_hat_1 = quat_exp_step(q_t, omega_pred * one_minus_t)  # (B, H, 4)

        # Blend on S³ — slerp respects the multiplicative SO(3) structure
        w_scalar = x_t.new_tensor(w)                           # scalar tensor
        q_tilde_1 = quat_slerp(q_hat_1, q_tgt, w_scalar)     # (B, H, 4)

        # Log map: direction from q_t to blended target, scaled to velocity
        omega_guided = so3_log_batch(q_t, q_tilde_1) / one_minus_t  # (B, H, 3)

        # Push forward to ambient ℝ⁴ so the Euler step's pull_back round-trips
        v_guided[..., sl] = quat_push_forward_batch(q_t, omega_guided)

    return v_guided
