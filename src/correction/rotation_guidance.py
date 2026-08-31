"""INACTIVE EXTENSION - not wired into `guided_sampler.py` or `controller.py`.

Implements WOLF README Appendix A ("Rotation-Aware Guidance"). No Fetch task's `q`
(README Section 3.1) has a rotational degree of freedom, so nothing in this module is
called by the active pipeline. It exists only so a future scope extension (a free-body
task, or a Fetch variant with an orientation goal) has a worked implementation to
compose in, rather than needing this derived again.

Do not import this module from `correction/pid.py`, `guided_sampler.py`, or
`controller.py` unless `q` actually gains a quaternion-valued dimension - see the
README appendix's "Why Not Just Implement This Properly (Riemannian Diffusion) Now"
for why this stays a stub rather than a full Riemannian-diffusion implementation.

Two competing ways to get guidance into the ambient (quaternion) space that
eps_theta occupies are implemented side by side, plus a no-guidance baseline, as a
three-way ablation (README Appendix A, "Method Ablation") rather than a committed
default - see `evaluation/eval_rotation_guidance_ablation.py`.
"""

from __future__ import annotations

import enum

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Method 1: manual log-map error + PID in the tangent space + hand-derived
# push-forward back into ambient quaternion coordinates.
# ---------------------------------------------------------------------------


def so3_log_map(r_intended: np.ndarray, r_actual: np.ndarray) -> np.ndarray:
    """e^R(t) = Log(R_intended @ R_actual^-1) in R^3 (README Appendix A, Method 1).

    Args:
        r_intended, r_actual: (3, 3) rotation matrices.

    Returns:
        Axis-angle error vector, shape (3,).
    """
    r_err = r_intended @ r_actual.T  # rotation matrices: inverse == transpose
    cos_theta = np.clip((np.trace(r_err) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-6:
        return np.zeros(3)
    axis = np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ]
    ) / (2.0 * np.sin(theta))
    return axis * theta


def quaternion_push_forward(q_ref: np.ndarray, correction_lie: np.ndarray) -> np.ndarray:
    """delta(q_ref) = 1/2 * q_ref (x) (0, correction_lie) in R^4 (README Appendix A,
    Method 1) - hand-derived map from a tangent-space PID correction into the ambient
    quaternion coordinates eps_theta actually operates on.

    Args:
        q_ref: the diffuser's currently predicted quaternion, shape (4,), (w,x,y,z).
        correction_lie: u_PID^R(t), shape (3,), from a `PIDController` operating on
            `so3_log_map` errors (mirrors `correction/pid.py`'s Euclidean PID exactly,
            just with a rotation-specific error function feeding it).

    Returns:
        Ambient-space perturbation to subtract from eps_theta's quaternion slice,
        shape (4,).
    """
    w, x, y, z = q_ref
    ox, oy, oz = correction_lie  # pure quaternion (0, correction_lie)
    # Hamilton product q_ref (x) (0, correction_lie):
    return 0.5 * np.array(
        [
            -x * ox - y * oy - z * oz,
            w * ox + y * oz - z * oy,
            w * oy - x * oz + z * ox,
            w * oz + x * oy - y * ox,
        ]
    )


# ---------------------------------------------------------------------------
# Method 2: a single scalar geodesic-distance energy, differentiated by autograd -
# the chain rule lands the gradient back in ambient (quaternion) space automatically,
# the same way classifier/reward guidance works (README Appendix A discussion).
# ---------------------------------------------------------------------------


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Differentiable (w, x, y, z) quaternion -> (3, 3) rotation matrix. Normalizes
    first, since a diffusion-model-predicted `q` is not guaranteed unit-norm
    (README Appendix A's core point)."""
    q = q / q.norm().clamp_min(1e-8)
    w, x, y, z = q[0], q[1], q[2], q[3]
    return torch.stack(
        [
            torch.stack([1 - 2 * (y**2 + z**2), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x**2 + z**2), 2 * (y * z - w * x)]),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x**2 + y**2)]),
        ]
    )


def rotation_energy(q_pred: torch.Tensor, r_actual: torch.Tensor) -> torch.Tensor:
    """E(x_tau) = 1/2 || Log( R(q_pred) @ R_actual^-1 ) ||^2 (README Appendix A,
    Method 2). `R(.)` (quaternion -> rotation matrix) must itself be differentiable
    so autograd can backprop through it.

    Args:
        q_pred: predicted quaternion slice of x_tau, shape (4,), requires_grad=True.
        r_actual: measured rotation matrix, shape (3, 3), constant (no grad needed -
            it comes from a real sensor reading, not from x_tau).

    Returns:
        Scalar energy.
    """
    r_pred = quaternion_to_matrix(q_pred)
    r_err = r_pred @ r_actual.T
    # cos(theta) clamped strictly inside (-1, 1): arccos's derivative is infinite at
    # the boundary, which would produce NaN gradients for a near-identity r_err.
    cos_theta = ((torch.trace(r_err) - 1.0) / 2.0).clamp(-1 + 1e-6, 1 - 1e-6)
    theta = torch.arccos(cos_theta)
    return 0.5 * theta**2


def energy_guidance_gradient(q_pred: torch.Tensor, r_actual: torch.Tensor) -> torch.Tensor:
    """-grad_{q_pred} rotation_energy(q_pred, r_actual), via autograd - no manual
    push-forward needed; the chain rule handles it (README Appendix A, Method 2)."""
    q_pred = q_pred.detach().requires_grad_(True)
    energy = rotation_energy(q_pred, r_actual)
    (grad,) = torch.autograd.grad(energy, q_pred)
    return -grad


# ---------------------------------------------------------------------------
# Shared: renormalization is required after EITHER method, since neither one
# guarantees the unit-norm manifold constraint by construction.
# ---------------------------------------------------------------------------


def renormalize_quaternion(q: np.ndarray | torch.Tensor):
    """q <- q / ||q|| (README Appendix A) - required after every guided step that
    touches a quaternion slice, since nothing else in the pipeline enforces the
    unit-norm manifold constraint (that is the entire point of this appendix)."""
    if isinstance(q, torch.Tensor):
        return q / q.norm()
    return q / np.linalg.norm(q)


# ---------------------------------------------------------------------------
# Three-way ablation registry (README Appendix A, "Method Ablation";
# `evaluation/eval_rotation_guidance_ablation.py`).
# ---------------------------------------------------------------------------


class RotationGuidanceMethod(enum.Enum):
    LOG_MAP_PUSH_FORWARD = "log_map_push_forward"  # Method 1
    SCALAR_ENERGY_AUTODIFF = "scalar_energy_autodiff"  # Method 2
    NONE = "none"  # baseline: no rotation guidance at all


def compute_rotation_guidance(
    method: RotationGuidanceMethod,
    q_pred: torch.Tensor,
    r_actual: torch.Tensor,
    pid_correction_lie: np.ndarray | None = None,
) -> torch.Tensor:
    """Dispatches to whichever method the ablation is currently evaluating.

    `pid_correction_lie` is required (and only used) for
    `LOG_MAP_PUSH_FORWARD` - it is `u_PID^R(t)`, already computed upstream via
    `so3_log_map` + a `PIDController` (README Appendix A, Method 1).
    """
    if method is RotationGuidanceMethod.NONE:
        return torch.zeros_like(q_pred)
    if method is RotationGuidanceMethod.LOG_MAP_PUSH_FORWARD:
        if pid_correction_lie is None:
            raise ValueError("pid_correction_lie is required for LOG_MAP_PUSH_FORWARD")
        delta = quaternion_push_forward(q_pred.detach().cpu().numpy(), pid_correction_lie)
        return torch.as_tensor(delta, dtype=q_pred.dtype, device=q_pred.device)
    if method is RotationGuidanceMethod.SCALAR_ENERGY_AUTODIFF:
        return energy_guidance_gradient(q_pred, r_actual)
    raise ValueError(f"unknown method {method!r}")
