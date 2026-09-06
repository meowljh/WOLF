"""PyTorch batch-vectorized SO(3) operations for diffuser training variants.

Torch equivalents of the numpy primitives in correction/manifold.py, designed
for batched GPU execution and gradient-capable arithmetic during training.
All quaternions use the wxyz convention.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def quat_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Quaternion product (wxyz).  Supports arbitrary batch dims (..., 4)."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Spherical linear interpolation between unit quaternions (wxyz).

    Args:
        q0: (..., 4) start (unit)
        q1: (..., 4) end   (unit)
        t:  (...) interpolation parameter in [0, 1]
    Returns:
        (..., 4) interpolated unit quaternion
    """
    # Bring t to (..., 1) for broadcasting
    while t.dim() < q0.dim():
        t = t.unsqueeze(-1)

    # Shortest arc: flip q1 if dot < 0
    dot = (q0 * q1).sum(dim=-1, keepdim=True)  # (..., 1)
    q1 = torch.where(dot < 0.0, -q1, q1)
    dot = dot.abs().clamp(max=1.0 - 1e-7)

    theta = torch.acos(dot)        # (..., 1)
    sin_theta = torch.sin(theta)   # (..., 1)

    use_linear = sin_theta.squeeze(-1) < 1e-6  # (...) mask for near-parallel

    w0 = torch.sin((1.0 - t) * theta) / sin_theta
    w1_coef = torch.sin(t * theta) / sin_theta

    # Fall back to linear interpolation for near-parallel quaternions
    w0 = torch.where(use_linear.unsqueeze(-1), 1.0 - t, w0)
    w1_coef = torch.where(use_linear.unsqueeze(-1), t, w1_coef)

    return F.normalize(w0 * q0 + w1_coef * q1, dim=-1)


def so3_log_batch(q_from: torch.Tensor, q_to: torch.Tensor) -> torch.Tensor:
    """SO(3) Log map: axis-angle tangent vector at q_from pointing to q_to.

    Computes Log_{q_from}(q_to) ∈ ℝ³.

    Args:
        q_from, q_to: (..., 4) unit quaternions (wxyz)
    Returns:
        (..., 3) axis-angle vector
    """
    # Relative quaternion: q_rel = q_from^{-1} ⊗ q_to
    q_from_inv = q_from * q_from.new_tensor([1.0, -1.0, -1.0, -1.0])
    q_rel = quat_multiply(q_from_inv, q_to)  # (..., 4)

    # Ensure shortest arc (positive w representative)
    q_rel = torch.where(q_rel[..., :1] < 0.0, -q_rel, q_rel)

    # q_rel = (cos(θ/2), sin(θ/2)·n̂)  →  log = θ·n̂
    sin_half = torch.norm(q_rel[..., 1:], dim=-1, keepdim=True).clamp(min=0.0)
    cos_half = q_rel[..., :1].clamp(-1.0, 1.0)
    theta = 2.0 * torch.atan2(sin_half, cos_half)  # (..., 1)

    safe = sin_half > 1e-7
    axis_angle = torch.where(
        safe,
        q_rel[..., 1:] / sin_half * theta,  # θ · n̂
        2.0 * q_rel[..., 1:],               # small-angle: θ ≈ 2 sin(θ/2) ≈ 2 * |xyz|
    )
    return axis_angle  # (..., 3)


def quat_push_forward_batch(q: torch.Tensor, u_lie: torch.Tensor) -> torch.Tensor:
    """Push tangent vector u_lie ∈ ℝ³ to ambient quaternion space ℝ⁴.

    δq = ½ q ⊗ (0, u_lie)   [quaternion kinematics: q̇ = ½ q ⊗ ω]

    Args:
        q:     (..., 4) unit quaternion (wxyz)
        u_lie: (..., 3) tangent vector
    Returns:
        (..., 4) ambient-space representation of u_lie at q
    """
    zero = torch.zeros(u_lie.shape[:-1] + (1,), device=u_lie.device, dtype=u_lie.dtype)
    u_quat = torch.cat([zero, u_lie], dim=-1)  # (..., 4) pure-imaginary quaternion
    return 0.5 * quat_multiply(q, u_quat)


def quat_pull_back_batch(q: torch.Tensor, v_ambient: torch.Tensor) -> torch.Tensor:
    """Project ambient 4-vector v_ambient to tangent space ℝ³ at q.

    Inverse of quat_push_forward_batch:  ω = 2 · (q⁻¹ ⊗ v).xyz

    Args:
        q:         (..., 4) unit quaternion (wxyz)
        v_ambient: (..., 4) ambient vector
    Returns:
        (..., 3) tangent vector
    """
    q_inv = q * q.new_tensor([1.0, -1.0, -1.0, -1.0])
    prod = quat_multiply(q_inv, v_ambient)  # (..., 4)
    return 2.0 * prod[..., 1:]              # take xyz, scale by 2


def quat_exp_step(q: torch.Tensor, omega_dt: torch.Tensor) -> torch.Tensor:
    """Riemannian Exp map step: q_new = q ⊗ exp(ω·dt).

    Exact geodesic step from q in direction ω (axis-angle) scaled by dt.

    Args:
        q:        (..., 4) unit quaternion (wxyz)
        omega_dt: (..., 3) axis-angle * step-size (small rotation vector)
    Returns:
        (..., 4) renormalized unit quaternion
    """
    angle = torch.norm(omega_dt, dim=-1, keepdim=True)  # (..., 1)
    safe = angle > 1e-8
    axis = torch.where(safe, omega_dt / angle, omega_dt)  # (..., 3)

    w_delta = torch.cos(angle / 2.0)                    # (..., 1)
    xyz_delta = torch.sin(angle / 2.0) * axis           # (..., 3)
    delta_q = F.normalize(
        torch.cat([w_delta, xyz_delta], dim=-1), dim=-1
    )  # (..., 4)
    return F.normalize(quat_multiply(q, delta_q), dim=-1)


def random_unit_quaternions(shape: tuple, device=None, dtype=None) -> torch.Tensor:
    """Sample uniformly random unit quaternions (wxyz) of given (*shape, 4)."""
    q = torch.randn(*shape, 4, device=device, dtype=dtype)
    return F.normalize(q, dim=-1)
