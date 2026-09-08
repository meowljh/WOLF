"""Adroit Dexterous Hand kinematic configurations.

The Adroit hand model (adroit_model.xml) is kinematically identical to the
Shadow Hand: 24 hinge joints with the same names, axes, and anatomical roles.
All four Adroit tasks share the same hand groups; they differ only in:
  - arm joints prepended to the observation (door: 3, hammer: 2, relocate: 6)
  - extra fields encoding object/goal state

SMPL q layout per task
-----------------------
All tasks share the hand core (38 dims = 7×SO(3) + 10×scalar):
  [0:4]   wrist        SO(3)   Ry(WRJ1) ⊗ Rx(WRJ0)
  [4:8]   ff_mcp       SO(3)   Ry(FFJ3) ⊗ Rx(FFJ2)
  [8]     ff_pip       ℝ¹
  [9]     ff_dip       ℝ¹
  [10:14] mf_mcp       SO(3)   Ry(MFJ3) ⊗ Rx(MFJ2)
  [14]    mf_pip       ℝ¹
  [15]    mf_dip       ℝ¹
  [16:20] rf_mcp       SO(3)   Ry(RFJ3) ⊗ Rx(RFJ2)
  [20]    rf_pip       ℝ¹
  [21]    rf_dip       ℝ¹
  [22]    lf_cmc       ℝ¹     (LFJ4 oblique axis, stored as scalar angle)
  [23:27] lf_mcp       SO(3)   Ry(LFJ3) ⊗ Rx(LFJ2)
  [27]    lf_pip       ℝ¹
  [28]    lf_dip       ℝ¹
  [29:33] th_cmc       SO(3)   R_negZ(THJ4) ⊗ Rx(THJ3)
  [33:37] th_mcp       SO(3)   Rx(THJ2) ⊗ Ry(THJ1)
  [37]    th_ip        ℝ¹

Appended extra fields (task-specific):
  adroit_pen      [38:41] pen_pos ℝ³  [41:44] pen_rel_rot ℝ³   → total 44
  adroit_door     [38:41] arm_rot ℝ³  [41:43] door_state ℝ²    → total 43
  adroit_hammer   [38:40] arm_rot ℝ²  [40:43] hammer_pos ℝ³  [43:46] nail_pos ℝ³  → total 46
  adroit_relocate [38:44] arm_joints ℝ⁶  [44:47] ball_to_target ℝ³  → total 47
"""

from __future__ import annotations

import os

from ..joint_defs import ExtraField, JointGroup, KinematicsConfig
from .shadow_hand import SHADOW_HAND_GROUPS

_ADROIT_XML_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..",
    "Robust-Gymnasium", "robust_gymnasium", "envs", "assets", "adroit_hand",
)


# ---------------------------------------------------------------------------
# Pen task: obs_joint_slice = slice(0, 24) — same as Shadow Hand
# Extra: pen_pos at obs[24:27], pen_rel_rot at obs[33:36] (already R³, Euclidean)
# ---------------------------------------------------------------------------

# q_ambient_dim=44: hand(38) + pen_pos(3) + pen_rel_rot(3)
ADROIT_PEN_CONFIG = KinematicsConfig(
    task_key="adroit_pen",
    xml_path=os.path.normpath(os.path.join(_ADROIT_XML_DIR, "adroit_pen.xml")),
    obs_joint_slice=slice(0, 24),
    groups=SHADOW_HAND_GROUPS,
    extra_fields=[
        ExtraField("pen_pos",     obs_slice=slice(24, 27), is_so3=False),
        ExtraField("pen_rel_rot", obs_slice=slice(33, 36), is_so3=False),
    ],
)


# ---------------------------------------------------------------------------
# Door task: obs layout (39-dim):
#   [0:3]  arm_rot  (ARRx, ARRy, ARRz — scalar angles, Euclidean)
#   [3:27] hand joints (WRJ1...THJ0, 24 joints, same order)
#   [27:29] door_state (latch, door_hinge)
# obs_joint_slice = slice(3, 27): joint_indices 0-23 within this slice
# ---------------------------------------------------------------------------

ADROIT_DOOR_CONFIG = KinematicsConfig(
    task_key="adroit_door",
    xml_path=os.path.normpath(os.path.join(_ADROIT_XML_DIR, "adroit_door.xml")),
    obs_joint_slice=slice(3, 27),
    groups=SHADOW_HAND_GROUPS,
    extra_fields=[
        ExtraField("arm_rot",    obs_slice=slice(0, 3),   is_so3=False),
        ExtraField("door_state", obs_slice=slice(27, 29), is_so3=False),
    ],
)


# ---------------------------------------------------------------------------
# Hammer task: obs layout (46-dim):
#   [0:2]  arm_rot  (ARRx, ARRy — scalar angles, Euclidean)
#   [2:26] hand joints (WRJ1...THJ0, 24 joints)
#   [26]   nail_dir (not tracked; not in q)
#   [36:39] hammer_pos  (CoM position)
#   [42:45] nail_pos    (nail target position)
# obs_joint_slice = slice(2, 26): joint_indices 0-23 within this slice
# ---------------------------------------------------------------------------

ADROIT_HAMMER_CONFIG = KinematicsConfig(
    task_key="adroit_hammer",
    xml_path=os.path.normpath(os.path.join(_ADROIT_XML_DIR, "adroit_hammer.xml")),
    obs_joint_slice=slice(2, 26),
    groups=SHADOW_HAND_GROUPS,
    extra_fields=[
        ExtraField("arm_rot",    obs_slice=slice(0, 2),   is_so3=False),
        ExtraField("hammer_pos", obs_slice=slice(36, 39), is_so3=False),
        ExtraField("nail_pos",   obs_slice=slice(42, 45), is_so3=False),
    ],
)


# ---------------------------------------------------------------------------
# Relocate task: obs layout (39-dim):
#   [0:6]  arm_joints (ARTx, ARTy, ARTz slides + ARRx, ARRy, ARRz rotations)
#   [6:30] hand joints (WRJ1...THJ0, 24 joints)
#   [36:39] ball_to_target (positional difference, task error signal)
# obs_joint_slice = slice(6, 30): joint_indices 0-23 within this slice
# ---------------------------------------------------------------------------

ADROIT_RELOCATE_CONFIG = KinematicsConfig(
    task_key="adroit_relocate",
    xml_path=os.path.normpath(os.path.join(_ADROIT_XML_DIR, "adroit_relocate.xml")),
    obs_joint_slice=slice(6, 30),
    groups=SHADOW_HAND_GROUPS,
    extra_fields=[
        ExtraField("arm_joints",     obs_slice=slice(0, 6),   is_so3=False),
        ExtraField("ball_to_target", obs_slice=slice(36, 39), is_so3=False),
    ],
)
