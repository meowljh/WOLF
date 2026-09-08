"""Core transforms: obs dict → SMPL-like q vector.

All arithmetic uses numpy (float32).  No PyTorch dependency here so the
data-collection pipeline can import this without a CUDA environment.

Quaternion convention: wxyz throughout.
"""

from __future__ import annotations

import numpy as np

from .joint_defs import JointGroup, KinematicsConfig

# Shadow Hand LFJ4 oblique rotation axis (normalised)
_LFJ4_AXIS = np.array([0.571, 0.0, 0.821], dtype=np.float64)
_LFJ4_AXIS /= np.linalg.norm(_LFJ4_AXIS)


# ---------------------------------------------------------------------------
# Primitive helpers
# ---------------------------------------------------------------------------

def hinge_to_quat(angle: float, axis: str) -> np.ndarray:
    """Single hinge DOF → unit quaternion (wxyz).

    Supported axis identifiers:
        "X", "Y", "Z"    — principal axes
        "negZ"           — rotation about −Z (Shadow THJ4)
        "oblique"        — Shadow LFJ4 oblique axis (0.571, 0, 0.821)
    """
    half = float(angle) * 0.5
    c, s = np.cos(half), np.sin(half)
    if axis == "X":
        return np.array([c, s, 0.0, 0.0], dtype=np.float32)
    elif axis == "Y":
        return np.array([c, 0.0, s, 0.0], dtype=np.float32)
    elif axis == "Z":
        return np.array([c, 0.0, 0.0, s], dtype=np.float32)
    elif axis == "negZ":
        return np.array([c, 0.0, 0.0, -s], dtype=np.float32)
    elif axis == "oblique":
        ax, ay, az = _LFJ4_AXIS
        return np.array([c, ax * s, ay * s, az * s], dtype=np.float32)
    else:
        raise ValueError(f"Unknown hinge axis: {axis!r}")


def quat_multiply_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 ⊗ q2 (wxyz convention)."""
    w1, x1, y1, z1 = q1.astype(np.float64)
    w2, x2, y2, z2 = q2.astype(np.float64)
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float32)


def _group_to_quat(joints_scalar: np.ndarray, group: JointGroup) -> np.ndarray:
    """Fuse a 2+-DOF JointGroup into one unit quaternion via sequential composition."""
    q = hinge_to_quat(float(joints_scalar[group.joint_indices[0]]), group.axes[0])
    for idx, ax in zip(group.joint_indices[1:], group.axes[1:]):
        q = quat_multiply_np(q, hinge_to_quat(float(joints_scalar[idx]), ax))
    return q


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def build_smpl_q(obs: dict, config: KinematicsConfig) -> np.ndarray:
    """Convert a Gymnasium obs dict → SMPL-like q (shape: (q_ambient_dim,)).

    Joint groups:
        SO(3) group (is_so3=True)  → fuse into 4-dim unit quaternion (wxyz)
        scalar group (is_so3=False) → copy scalar angle(s) directly

    Extra fields: sliced verbatim from obs["observation"].

    The output q vector is:
        [group_0 | group_1 | ... | extra_field_0 | extra_field_1 | ...]
    """
    o = obs["observation"]
    joints_scalar = np.asarray(o[config.obs_joint_slice], dtype=np.float32)

    parts: list[np.ndarray] = []

    for group in config.groups:
        if group.is_so3:
            parts.append(_group_to_quat(joints_scalar, group))
        else:
            scalars = [float(joints_scalar[i]) for i in group.joint_indices]
            parts.append(np.array(scalars, dtype=np.float32))

    for extra in config.extra_fields:
        parts.append(np.asarray(o[extra.obs_slice], dtype=np.float32))

    return np.concatenate(parts)


def smpl_q_to_joints(smpl_q: np.ndarray, config: KinematicsConfig) -> np.ndarray:
    """Approximate inverse: SMPL q → scalar joint angles.

    Useful for visualisation and debugging.  Only works for axis combinations
    implemented in _inverse_quat_pair; others are left at zero.

    Returns array of shape (obs_joint_slice.stop - obs_joint_slice.start,).
    """
    n_joints = config.obs_joint_slice.stop - config.obs_joint_slice.start
    result = np.zeros(n_joints, dtype=np.float32)

    offset = 0
    for group in config.groups:
        if group.is_so3:
            q_slice = smpl_q[offset: offset + 4]
            angles = _inverse_quat_pair(q_slice, group.axes)
            if angles is not None:
                for joint_idx, angle in zip(group.joint_indices, angles):
                    result[joint_idx] = angle
            offset += 4
        else:
            for i, joint_idx in enumerate(group.joint_indices):
                result[joint_idx] = float(smpl_q[offset + i])
            offset += len(group.joint_indices)
    return result


def _inverse_quat_pair(q: np.ndarray, axes: list[str]) -> list[float] | None:
    """Recover hinge angles from a composed unit quaternion.

    Derivation: for q = R_ax0(θ₀) ⊗ R_ax1(θ₁):
        ["Y","X"]    → θ_Y=2atan2(y,w), θ_X=2atan2(x,w)
        ["negZ","X"] → θ_negZ=2atan2(−z,w), θ_X=2atan2(x,w)
        ["X","Y"]    → θ_X=2atan2(x,w), θ_Y=2atan2(y,w)
    These closed forms are exact when the composed rotation stays within the
    individual joints' ranges (no gimbal), which holds for Shadow Hand limits.
    """
    w, x, y, z = q.astype(np.float64)
    if axes == ["Y", "X"]:
        return [2.0 * np.arctan2(y, w), 2.0 * np.arctan2(x, w)]
    elif axes == ["negZ", "X"]:
        return [2.0 * np.arctan2(-z, w), 2.0 * np.arctan2(x, w)]
    elif axes == ["X", "Y"]:
        return [2.0 * np.arctan2(x, w), 2.0 * np.arctan2(y, w)]
    return None
