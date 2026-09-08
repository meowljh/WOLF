"""Per-task kinematic configurations for SMPL-like per-joint SO(3) observation.

Usage:
    from src.kinematics import build_smpl_q, get_kinematics_config
    config = get_kinematics_config("shadow_manipulate_block")
    q = build_smpl_q(obs, config)   # → np.ndarray (q_ambient_dim,)
"""

from .joint_defs import ExtraField, JointGroup, KinematicsConfig
from .task_registry import TASK_KINEMATICS, get_kinematics_config
from .transforms import build_smpl_q, smpl_q_to_joints

__all__ = [
    "JointGroup",
    "ExtraField",
    "KinematicsConfig",
    "build_smpl_q",
    "smpl_q_to_joints",
    "get_kinematics_config",
    "TASK_KINEMATICS",
]
