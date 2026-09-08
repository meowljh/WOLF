"""Franka Kitchen kinematic configuration.

The Franka Panda arm has 7 revolute joints + 2 prismatic gripper joints.
All 9 arm/gripper joints are 1-DOF and treated as Euclidean scalars.
Kitchen objects (microwave, burners, cabinet, slides) are also scalar hinges/slides.
Only the kettle has a full 3-D rotation (quaternion SO(3)).

SMPL q layout (30-dim — same total as the current flat representation):
  [0]     panda_j1     ℝ¹   joint1 revolute
  [1]     panda_j2     ℝ¹   joint2 revolute
  [2]     panda_j3     ℝ¹   joint3 revolute
  [3]     panda_j4     ℝ¹   joint4 revolute
  [4]     panda_j5     ℝ¹   joint5 revolute
  [5]     panda_j6     ℝ¹   joint6 revolute
  [6]     panda_j7     ℝ¹   joint7 revolute
  [7]     finger_l     ℝ¹   left finger prismatic
  [8]     finger_r     ℝ¹   right finger prismatic
  [9:26]  kitchen_objs ℝ¹⁷  object hinge/slide positions (ExtraField)
  [26:30] kettle_quat  SO(3) kettle orientation (xyzw, ExtraField)

Total: 9 + 17 + 4 = 30  (no change from current scalar q)

The arm joints become individual tokens in JointTokenDiffuser, enabling
per-joint cross-attention: "which arm joint is most active for this task?"

Observation layout (59-dim, Farama docs):
  [0:9]   Franka joint positions (7 arm + 2 gripper)
  [9:18]  joint velocities (not tracked in q)
  [18:35] kitchen object states (microwave, burners, etc. — 17 dims)
  [35:39] kettle quaternion (xyzw convention)
  [39:59] object velocities (not tracked)
"""

from __future__ import annotations

import os

from ..joint_defs import ExtraField, JointGroup, KinematicsConfig

_FRANKA_XML = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..",
    "miniconda3", "envs", "wolf", "Lib", "site-packages",
    "gymnasium_robotics", "envs", "assets", "kitchen_franka",
    "franka_assets", "chain.xml",
)
_FRANKA_XML = os.path.normpath(_FRANKA_XML)

# 9 individual arm/gripper joint groups (1-DOF each = Euclidean scalars)
# Naming follows the franka_config.xml (q0-q6 = revolute, q7-q8 = prismatic)
_FRANKA_ARM_GROUPS: list[JointGroup] = [
    JointGroup("panda_j1", [0], ["Z"], is_so3=False),
    JointGroup("panda_j2", [1], ["Z"], is_so3=False),
    JointGroup("panda_j3", [2], ["Z"], is_so3=False),
    JointGroup("panda_j4", [3], ["Z"], is_so3=False),
    JointGroup("panda_j5", [4], ["Z"], is_so3=False),
    JointGroup("panda_j6", [5], ["Z"], is_so3=False),
    JointGroup("panda_j7", [6], ["Z"], is_so3=False),
    JointGroup("finger_l", [7], ["Y"], is_so3=False),
    JointGroup("finger_r", [8], ["Y"], is_so3=False),
]

FRANKA_KITCHEN_CONFIG = KinematicsConfig(
    task_key="franka_kitchen",
    xml_path=_FRANKA_XML,
    obs_joint_slice=slice(0, 9),   # obs[0:9] = 9 arm/gripper joint positions
    groups=_FRANKA_ARM_GROUPS,
    extra_fields=[
        # Kitchen object state: microwave, burners, light switch, cabinets, kettle pos
        ExtraField("kitchen_objs", obs_slice=slice(18, 35), is_so3=False),
        # Kettle orientation: xyzw quaternion (Franka Kitchen uses xyzw convention)
        ExtraField("kettle_quat",  obs_slice=slice(35, 39), is_so3=True, convention="xyzw"),
    ],
)
