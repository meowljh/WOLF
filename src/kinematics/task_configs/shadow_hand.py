"""Shadow Dexterous Hand kinematic configuration.

Anatomical mapping (verified against robot.xml sensor order):
  obs[0:24] — 24 hinge joint positions (sensor order as below)

Obs index → joint → axis → anatomical role
  0  WRJ1  Y    wrist radial/ulnar deviation
  1  WRJ0  X    wrist flexion/extension
  2  FFJ3  Y    forefinger MCP abduction
  3  FFJ2  X    forefinger MCP flexion
  4  FFJ1  X    forefinger PIP
  5  FFJ0  X    forefinger DIP  (tendon-coupled, sensed but not actuated)
  6  MFJ3  Y    middle finger MCP abduction
  7  MFJ2  X    middle finger MCP flexion
  8  MFJ1  X    middle finger PIP
  9  MFJ0  X    middle finger DIP
 10  RFJ3  Y    ring finger MCP abduction
 11  RFJ2  X    ring finger MCP flexion
 12  RFJ1  X    ring finger PIP
 13  RFJ0  X    ring finger DIP
 14  LFJ4  oblique  little finger CMC spread (oblique axis 0.571,0,0.821)
 15  LFJ3  Y    little finger MCP abduction
 16  LFJ2  X    little finger MCP flexion
 17  LFJ1  X    little finger PIP
 18  LFJ0  X    little finger DIP
 19  THJ4  negZ thumb CMC horizontal (adduction/abduction)
 20  THJ3  X    thumb CMC vertical (flexion)
 21  THJ2  X    thumb MCP lateral
 22  THJ1  Y    thumb MCP flexion/extension
 23  THJ0  Y    thumb IP

SMPL q layout (45-dim):
  [0:4]   wrist        SO(3)  Ry(WRJ1) ⊗ Rx(WRJ0)
  [4:8]   ff_mcp       SO(3)  Ry(FFJ3) ⊗ Rx(FFJ2)
  [8]     ff_pip       ℝ¹
  [9]     ff_dip       ℝ¹
  [10:14] mf_mcp       SO(3)  Ry(MFJ3) ⊗ Rx(MFJ2)
  [14]    mf_pip       ℝ¹
  [15]    mf_dip       ℝ¹
  [16:20] rf_mcp       SO(3)  Ry(RFJ3) ⊗ Rx(RFJ2)
  [20]    rf_pip       ℝ¹
  [21]    rf_dip       ℝ¹
  [22]    lf_cmc       ℝ¹     LFJ4 (oblique axis, stored as angle)
  [23:27] lf_mcp       SO(3)  Ry(LFJ3) ⊗ Rx(LFJ2)
  [27]    lf_pip       ℝ¹
  [28]    lf_dip       ℝ¹
  [29:33] th_cmc       SO(3)  R_negZ(THJ4) ⊗ Rx(THJ3)
  [33:37] th_mcp       SO(3)  Rx(THJ2) ⊗ Ry(THJ1)
  [37]    th_ip        ℝ¹
  [38:41] obj_pos      ℝ³
  [41:45] obj_rot      SO(3)  (already a quaternion in obs[57:61] wxyz)

Total: 7×4 + 10×1 + 3 + 4 = 45
"""

from __future__ import annotations

import os

from ..joint_defs import ExtraField, JointGroup, KinematicsConfig

# Path to robot XML (used for reference / xml_parser)
_HAND_XML = os.path.join(
    os.path.dirname(__file__),
    "..", "..", "..", "..",   # D:/WOLF
    "miniconda3", "envs", "wolf", "Lib", "site-packages",
    "gymnasium_robotics", "envs", "assets", "hand", "robot.xml",
)
_HAND_XML = os.path.normpath(_HAND_XML)

SHADOW_HAND_GROUPS: list[JointGroup] = [
    JointGroup("wrist",  [0, 1],   ["Y", "X"],    is_so3=True),
    JointGroup("ff_mcp", [2, 3],   ["Y", "X"],    is_so3=True),
    JointGroup("ff_pip", [4],      ["X"],         is_so3=False),
    JointGroup("ff_dip", [5],      ["X"],         is_so3=False),
    JointGroup("mf_mcp", [6, 7],   ["Y", "X"],    is_so3=True),
    JointGroup("mf_pip", [8],      ["X"],         is_so3=False),
    JointGroup("mf_dip", [9],      ["X"],         is_so3=False),
    JointGroup("rf_mcp", [10, 11], ["Y", "X"],    is_so3=True),
    JointGroup("rf_pip", [12],     ["X"],         is_so3=False),
    JointGroup("rf_dip", [13],     ["X"],         is_so3=False),
    JointGroup("lf_cmc", [14],     ["oblique"],   is_so3=False),
    JointGroup("lf_mcp", [15, 16], ["Y", "X"],    is_so3=True),
    JointGroup("lf_pip", [17],     ["X"],         is_so3=False),
    JointGroup("lf_dip", [18],     ["X"],         is_so3=False),
    JointGroup("th_cmc", [19, 20], ["negZ", "X"], is_so3=True),
    JointGroup("th_mcp", [21, 22], ["X", "Y"],    is_so3=True),
    JointGroup("th_ip",  [23],     ["Y"],         is_so3=False),
]

SHADOW_HAND_EXTRA: list[ExtraField] = [
    ExtraField("obj_pos", obs_slice=slice(54, 57), is_so3=False),
    ExtraField("obj_rot", obs_slice=slice(57, 61), is_so3=True, convention="wxyz"),
]

# Manipulate tasks (block / egg / pen): 61-dim observation
SHADOW_MANIPULATE_CONFIG = KinematicsConfig(
    task_key="shadow_manipulate",
    xml_path=_HAND_XML,
    obs_joint_slice=slice(0, 24),
    groups=SHADOW_HAND_GROUPS,
    extra_fields=SHADOW_HAND_EXTRA,
)
