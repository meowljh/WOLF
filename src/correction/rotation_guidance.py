"""SO(3) guidance ablation methods (WOLF README Appendix A).

Now ACTIVE for tasks with SO(3) state components (Shadow Hand, Franka Kitchen
kettle).  The default pipeline (controller.py -> guided_sampler.py) uses Method 1
(log_map_push_forward) via StateManifold in manifold.py.  This module provides the
three-way ablation (Method 1 / Method 2 / no-guidance baseline) for
`evaluation/eval_rotation_guidance_ablation.py`.

Math primitives (so3_log_map, quaternion_push_forward, renormalize_quaternion)
are thin wrappers around manifold.py's implementations to avoid duplication.
"""

from __future__ import annotations

import enum

import numpy as np
import torch

from src.correction.manifold import (
    quat_push_forward as _quat_push_forward,
    quat_wxyz_to_matrix,
    renormalize_quat,
    so3_error,
    so3_log,
)


# Public aliases for callers that imported from this module directly.
def so3_log_map(r_intended: np.ndarray, r_actual: np.ndarray) -> np.ndarray:
    """e^R(t) = Log(R_intended @ R_actual^{-1}) ∈ ℝ³ (README Appendix A, Method 1)."""
    return so3_log(r_intended @ r_actual.T)


def quaternion_push_forward(q_ref: np.ndarray, correction_lie: np.ndarray) -> np.ndarray:
    """δq = ½ q_ref ⊗ (0, correction_lie) ∈ ℝ^4 (README Appendix A, Method 1)."""
    return _quat_push_forward(q_ref, correction_lie, convention="wxyz")


def renormalize_quaternion(q: np.ndarray | torch.Tensor):
    if isinstance(q, torch.Tensor):
        return q / q.norm().clamp_min(1e-8)
    return renormalize_quat(q)


# ---------------------------------------------------------------------------
# Method 2: scalar geodesic-distance energy, differentiated by autograd.
# ---------------------------------------------------------------------------


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Differentiable (w, x, y, z) quaternion -> (3, 3) rotation matrix."""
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
    """E = ½ ‖Log(R(q_pred) @ R_actual^{-1})‖² (README Appendix A, Method 2)."""
    r_pred = quaternion_to_matrix(q_pred)
    r_err = r_pred @ r_actual.T
    cos_theta = ((torch.trace(r_err) - 1.0) / 2.0).clamp(-1 + 1e-6, 1 - 1e-6)
    return 0.5 * torch.arccos(cos_theta) ** 2


def energy_guidance_gradient(q_pred: torch.Tensor, r_actual: torch.Tensor) -> torch.Tensor:
    """-∇_{q_pred} rotation_energy(q_pred, r_actual) via autograd (Method 2)."""
    q_pred = q_pred.detach().requires_grad_(True)
    energy = rotation_energy(q_pred, r_actual)
    (grad,) = torch.autograd.grad(energy, q_pred)
    return -grad


# ---------------------------------------------------------------------------
# Three-way ablation registry (README Appendix A, "Method Ablation").
# ---------------------------------------------------------------------------


class RotationGuidanceMethod(enum.Enum):
    LOG_MAP_PUSH_FORWARD = "log_map_push_forward"   # Method 1 (default pipeline)
    SCALAR_ENERGY_AUTODIFF = "scalar_energy_autodiff"  # Method 2
    NONE = "none"                                    # no-guidance baseline


def compute_rotation_guidance(
    method: RotationGuidanceMethod,
    q_pred: torch.Tensor,
    r_actual: torch.Tensor,
    pid_correction_lie: np.ndarray | None = None,
) -> torch.Tensor:
    """Dispatches to the method being ablated.

    `pid_correction_lie` (shape (3,)) is required for LOG_MAP_PUSH_FORWARD only —
    it is u_PID^R(t) already computed via so3_log_map + PIDController.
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
