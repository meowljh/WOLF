"""StateManifold: geometry of the tracked state q for WOLF's manifold-aware guidance.

q is a product manifold: a sequence of Euclidean or SO(3) components.  Each component
knows how to compute its error in the Lie algebra and how to push a Lie-algebra
correction back into the ambient coordinates that epsilon_theta operates on.

Three operations that change relative to the Fetch-only implementation:
  1. error computation  — manifold.compute_error(q_hat, q_real) -> ℝ^lie_dim
  2. PID accumulation   — runs entirely in ℝ^lie_dim (unchanged numerics; just different dim)
  3. push-forward       — manifold.push_forward(q_hat, u_lie) -> ℝ^ambient_dim
                          (identity for Euclidean; quaternion kinematics for SO(3))

The diffuser is still a flat DDPM on ℝ^ambient_dim — training does not change.
After guided denoising steps that touch quaternion slices, call manifold.renormalize
to enforce unit norm (the flat diffuser does not do this automatically).

For delta_q models (recommended for locomotion):
  compute_delta_q(q_next, q_curr) -> ℝ^lie_dim  maps absolute q pairs to Lie-algebra motion
  apply_delta_q(q_curr, dq_lie)   -> ℝ^ambient  reconstructs next absolute q from Lie motion

  SO(3) components use Log/Exp maps; Euclidean components use flat addition/subtraction.
  Importantly, when the diffuser is trained with delta_q, it operates in Lie algebra space
  (lie_dim, all Euclidean), bypassing SO(3) quaternion handling entirely in the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Union

import numpy as np


# ---------------------------------------------------------------------------
# SO(3) primitives (used by SO3Component; also re-exported for rotation_guidance.py)
# ---------------------------------------------------------------------------


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 ⊗ q2, both in (w, x, y, z) convention. Returns (4,)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def batch_quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Batched Hamilton product. Both (N, 4) in wxyz. Returns (N, 4)."""
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return np.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=-1)


def so3_log_batch(
    q_next: np.ndarray, q_curr: np.ndarray, convention: str = "wxyz"
) -> np.ndarray:
    """Vectorised SO(3) Log map: Log(R_next @ R_curr^{-1}).

    Args:
        q_next, q_curr: unit quaternions, shape (N, 4).
        convention: 'wxyz' or 'xyzw'.
    Returns: axis-angle vectors ∈ ℝ³, shape (N, 3).
    """
    if convention == "xyzw":
        q_next = q_next[:, [3, 0, 1, 2]]
        q_curr = q_curr[:, [3, 0, 1, 2]]
    q_next = q_next / np.linalg.norm(q_next, axis=1, keepdims=True).clip(1e-8)
    q_curr = q_curr / np.linalg.norm(q_curr, axis=1, keepdims=True).clip(1e-8)
    # R_rel = R_next @ R_curr^T  ↔  q_rel = q_next ⊗ conj(q_curr)
    q_curr_conj = q_curr * np.array([1.0, -1.0, -1.0, -1.0])
    q_rel = batch_quat_multiply(q_next, q_curr_conj)  # (N, 4) wxyz
    # Log map via atan2 (numerically stable near theta=0 and theta=pi)
    sin_half = np.linalg.norm(q_rel[:, 1:], axis=1).clip(1e-8)  # (N,)
    cos_half = np.clip(q_rel[:, 0], -1.0, 1.0)                  # (N,)
    theta = 2.0 * np.arctan2(sin_half, cos_half)                 # (N,)
    axis = q_rel[:, 1:] / sin_half[:, np.newaxis]                # (N, 3)
    omega = (theta[:, np.newaxis] * axis).astype(np.float32)
    # Near-zero angles: use first-order approximation
    small = theta < 1e-6
    omega[small] = (2.0 * q_rel[small, 1:]).astype(np.float32)
    return omega


def so3_exp_quat(
    q_curr: np.ndarray, omega: np.ndarray, convention: str = "wxyz"
) -> np.ndarray:
    """Apply axis-angle ω ∈ ℝ³ to quaternion q_curr: R_new = Exp(ω) @ R_curr.

    Args:
        q_curr: unit quaternion, shape (4,).
        omega:  axis-angle vector ∈ ℝ³.
        convention: 'wxyz' or 'xyzw'.
    Returns: new unit quaternion in the same convention, shape (4,).
    """
    theta = float(np.linalg.norm(omega))
    if theta < 1e-8:
        return q_curr.copy()
    axis = omega / theta
    q_exp = np.empty(4, dtype=np.float64)
    q_exp[0] = np.cos(theta / 2)
    q_exp[1:] = np.sin(theta / 2) * axis
    if convention == "xyzw":
        q_curr_wxyz = q_curr[[3, 0, 1, 2]]
    else:
        q_curr_wxyz = q_curr
    q_new_wxyz = quat_multiply(q_exp, q_curr_wxyz.astype(np.float64))
    q_new_wxyz /= np.linalg.norm(q_new_wxyz).clip(1e-8)
    if convention == "xyzw":
        return q_new_wxyz[[1, 2, 3, 0]].astype(np.float32)
    return q_new_wxyz.astype(np.float32)


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """(w, x, y, z) unit quaternion -> (3, 3) rotation matrix."""
    q = q / np.linalg.norm(q).clip(1e-8)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def so3_log(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> axis-angle vector in ℝ³ (Lie algebra so(3))."""
    cos_theta = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-6:
        return np.zeros(3)
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]
    )


def so3_error(q_hat: np.ndarray, q_real: np.ndarray, convention: str = "wxyz") -> np.ndarray:
    """Log(R_hat @ R_real^{-1}) ∈ ℝ³.

    Args:
        q_hat, q_real: unit quaternions, shape (4,).
        convention: 'wxyz' (Shadow Hand) or 'xyzw' (Franka Kitchen kettle).
    """
    if convention == "xyzw":
        q_hat = q_hat[[3, 0, 1, 2]]
        q_real = q_real[[3, 0, 1, 2]]
    r_hat = quat_wxyz_to_matrix(q_hat)
    r_real = quat_wxyz_to_matrix(q_real)
    return so3_log(r_hat @ r_real.T)


def quat_push_forward(q_ref: np.ndarray, u_lie: np.ndarray, convention: str = "wxyz") -> np.ndarray:
    """Map a tangent-space correction u_lie ∈ ℝ³ into ambient quaternion coordinates.

    δq = ½ q_ref ⊗ (0, u_lie)  (quaternion kinematics identity: q̇ = ½ q ⊗ ω).
    Returns a (4,) vector in the same convention as the input.
    """
    if convention == "xyzw":
        q_ref = q_ref[[3, 0, 1, 2]]
    w, x, y, z = q_ref
    ox, oy, oz = u_lie
    delta = 0.5 * np.array(
        [
            -x * ox - y * oy - z * oz,   # w component
            w * ox + y * oz - z * oy,    # x component
            w * oy - x * oz + z * ox,    # y component
            w * oz + x * oy - y * ox,    # z component
        ]
    )
    if convention == "xyzw":
        return delta[[1, 2, 3, 0]]
    return delta


def renormalize_quat(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q).clip(1e-8)


# ---------------------------------------------------------------------------
# Component types
# ---------------------------------------------------------------------------


@dataclass
class EuclideanComponent:
    """A contiguous block of Euclidean (ℝ^n) dimensions in the ambient state vector."""

    ambient_slice: slice

    @property
    def lie_dim(self) -> int:
        s = self.ambient_slice
        return (s.stop or 0) - (s.start or 0)

    @property
    def ambient_dim(self) -> int:
        return self.lie_dim

    def error(self, q_hat: np.ndarray, q_real: np.ndarray) -> np.ndarray:
        return q_hat[self.ambient_slice] - q_real[self.ambient_slice]

    def push_forward(self, q_hat_slice: np.ndarray, u_lie: np.ndarray) -> np.ndarray:
        return u_lie  # identity: Lie algebra IS the ambient space

    def renormalize(self, q_slice: np.ndarray) -> np.ndarray:
        return q_slice  # nothing to do


@dataclass
class SO3Component:
    """A quaternion-valued dimension in the ambient state vector.

    Ambient representation: 4 floats (quaternion).
    Lie algebra representation: 3 floats (axis-angle / tangent vector).

    The flat diffuser treats the 4 quaternion values as ordinary ℝ^4 during training.
    At test time this component ensures:
      - error is computed via SO(3) Log map (→ ℝ³, not ℝ⁴)
      - u_PID is pushed forward to ℝ^4 via quaternion kinematics before subtracting
        from epsilon_theta
      - quaternion is renormalized after each guided step
    """

    ambient_slice: slice       # must span exactly 4 indices
    convention: str = "wxyz"  # 'wxyz' (Shadow Hand) or 'xyzw' (Franka Kitchen kettle)

    lie_dim: int = 3    # SO(3) always has 3 DOF
    ambient_dim: int = 4

    def error(self, q_hat: np.ndarray, q_real: np.ndarray) -> np.ndarray:
        return so3_error(q_hat[self.ambient_slice], q_real[self.ambient_slice], self.convention)

    def push_forward(self, q_hat_slice: np.ndarray, u_lie: np.ndarray) -> np.ndarray:
        return quat_push_forward(q_hat_slice, u_lie, self.convention)

    def renormalize(self, q_slice: np.ndarray) -> np.ndarray:
        return renormalize_quat(q_slice)


Component = Union[EuclideanComponent, SO3Component]


# ---------------------------------------------------------------------------
# StateManifold: product manifold
# ---------------------------------------------------------------------------


class StateManifold:
    """Product manifold describing q's geometry.

    Parameters
    ----------
    components:
        Ordered list of EuclideanComponent / SO3Component instances.  Together
        they must partition [0, ambient_dim).

    Attributes
    ----------
    lie_dim:
        Dimension of the Lie algebra (= error / u_PID dimension).
        Euclidean contributes n, SO(3) contributes 3 (not 4).
    ambient_dim:
        Dimension of the ambient vector stored in trajectories and operated on by
        epsilon_theta.  Euclidean contributes n, SO(3) contributes 4.
    """

    def __init__(self, components: List[Component]):
        self.components = components
        self.lie_dim: int = sum(c.lie_dim for c in components)
        self.ambient_dim: int = sum(c.ambient_dim for c in components)

    # --- core three operations ---

    def compute_error(self, q_hat: np.ndarray, q_real: np.ndarray) -> np.ndarray:
        """Mode B/C/D: e(t) ∈ ℝ^lie_dim via SO(3) Log map for rotation components."""
        return np.concatenate([c.error(q_hat, q_real) for c in self.components])

    def compute_error_flat(self, q_hat: np.ndarray, q_real: np.ndarray) -> np.ndarray:
        """Mode A: flat Euclidean subtraction for ALL components.

        For SO(3) components, takes the xyz part of the quaternion difference rather
        than the Log map — same output shape (lie_dim) so PID gains are reusable,
        but geometrically incorrect for rotations.  Exists purely as an ablation
        baseline to isolate the value of manifold-aware error computation.
        """
        parts = []
        for c in self.components:
            if isinstance(c, SO3Component):
                dq = q_hat[c.ambient_slice] - q_real[c.ambient_slice]
                # Extract 3-dim xyz part regardless of convention
                parts.append(dq[1:4] if c.convention == "wxyz" else dq[0:3])
            else:
                parts.append(c.error(q_hat, q_real))
        return np.concatenate(parts)

    def push_forward(self, q_hat: np.ndarray, u_lie: np.ndarray) -> np.ndarray:
        """Maps u_PID ∈ ℝ^lie_dim -> ℝ^ambient_dim for subtraction from epsilon_theta.

        For Euclidean components this is the identity.
        For SO(3) components this is the quaternion-kinematics map
        δq = ½ q_hat ⊗ (0, u_lie).
        """
        out = np.zeros(self.ambient_dim, dtype=np.float32)
        lie_off = 0
        for c in self.components:
            u = u_lie[lie_off : lie_off + c.lie_dim]
            out[c.ambient_slice] = c.push_forward(q_hat[c.ambient_slice], u)
            lie_off += c.lie_dim
        return out

    def renormalize(self, q: np.ndarray) -> np.ndarray:
        """Renormalizes SO(3) slices after guided denoising steps."""
        q = q.copy()
        for c in self.components:
            q[c.ambient_slice] = c.renormalize(q[c.ambient_slice])
        return q

    # --- convenience ---

    @property
    def has_so3(self) -> bool:
        """True when at least one component is SO(3) (ambient_dim > lie_dim)."""
        return any(isinstance(c, SO3Component) for c in self.components)

    # --- delta_q (Lie-algebra motion vector) operations ---

    def compute_delta_q(self, q_next: np.ndarray, q_curr: np.ndarray) -> np.ndarray:
        """Single-pair manifold-aware motion vector in Lie algebra coordinates.

        Euclidean: flat difference q_next − q_curr.
        SO(3):     Log(R_next @ R_curr^{-1}) ∈ ℝ³.
        Returns shape (lie_dim,).
        """
        parts = []
        for c in self.components:
            if isinstance(c, SO3Component):
                parts.append(
                    so3_error(q_next[c.ambient_slice], q_curr[c.ambient_slice], c.convention)
                )
            else:
                parts.append(q_next[c.ambient_slice] - q_curr[c.ambient_slice])
        return np.concatenate(parts).astype(np.float32)

    def compute_delta_q_batch(
        self, q_next: np.ndarray, q_curr: np.ndarray
    ) -> np.ndarray:
        """Vectorised version of compute_delta_q over N timestep pairs.

        Args:
            q_next: (N, ambient_dim) — states at t+1.
            q_curr: (N, ambient_dim) — states at t.
        Returns: (N, lie_dim).
        """
        parts = []
        for c in self.components:
            curr_sl = q_curr[:, c.ambient_slice]  # (N, n)
            next_sl = q_next[:, c.ambient_slice]
            if isinstance(c, SO3Component):
                parts.append(so3_log_batch(next_sl, curr_sl, c.convention))  # (N, 3)
            else:
                parts.append((next_sl - curr_sl).astype(np.float32))
        return np.concatenate(parts, axis=-1)  # (N, lie_dim)

    def apply_delta_q(self, q_curr: np.ndarray, dq_lie: np.ndarray) -> np.ndarray:
        """Apply a Lie-algebra motion vector to an absolute q (ambient output).

        Euclidean: q_new[slice] = q_curr[slice] + dq_lie.
        SO(3):     q_new[slice] = Exp(dq_lie) ⊗ q_curr[slice].

        Inverse of compute_delta_q:
            apply_delta_q(q, compute_delta_q(q2, q)) ≈ q2.

        Args:
            q_curr:  absolute state, shape (ambient_dim,).
            dq_lie:  motion in Lie algebra, shape (lie_dim,).
        Returns: new absolute state, shape (ambient_dim,).
        """
        q_new = q_curr.copy().astype(np.float32)
        lie_off = 0
        for c in self.components:
            u = dq_lie[lie_off : lie_off + c.lie_dim]
            if isinstance(c, SO3Component):
                q_new[c.ambient_slice] = so3_exp_quat(
                    q_curr[c.ambient_slice], u, c.convention
                )
            else:
                q_new[c.ambient_slice] = q_curr[c.ambient_slice] + u
            lie_off += c.lie_dim
        return q_new

    @classmethod
    def euclidean(cls, dim: int) -> "StateManifold":
        """All-Euclidean manifold for Fetch and similar tasks."""
        return cls([EuclideanComponent(slice(0, dim))])
