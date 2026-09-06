"""Action-space residual correction — used by ErrorMode.ACTION and ErrorMode.COMBINED.

Maps e(t) ∈ ℝ^lie_dim → Δa ∈ ℝ^action_dim via a per-task projection matrix Q.

    Δa = kp_action · Q · e(t)
    a_executed = a_diffuser + Δa

For tasks where q-space and action-space share the same physical coordinates (joint
position control, end-effector delta commands), Q is an identity block.  For
tendon-driven hands the mapping is approximate.  Tasks where the relevant state
dimensions have no direct action counterpart (object position, door hinge) leave
those columns zero.

kp_action is intentionally small (default 0.1) — the diffuser's nominal action
already carries the trajectory plan; this term only adds a reactive residual.
Tune separately from the diffusion guidance gain w and the PID gains Kp/Ki/Kd.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ActionCorrector:
    """Per-task Q matrix and gain for action-space residual correction."""

    q_to_a: np.ndarray    # (action_dim, lie_dim) projection matrix
    kp_action: float = 0.1

    def apply(self, e_lie: np.ndarray) -> np.ndarray:
        """Returns Δa = kp_action · Q · e(t) ∈ ℝ^action_dim."""
        return self.kp_action * (self.q_to_a @ e_lie)


def build_action_corrector(task_key: str, lie_dim: int, action_dim: int) -> ActionCorrector:
    """Construct the Q projection matrix for a given task.

    The mapping is derived from the physical relationship between the q components
    (as defined in task_specs.py) and the action space.  No learning required.
    """
    Q = _build_q_to_a(task_key, lie_dim, action_dim)
    return ActionCorrector(q_to_a=Q)


def _build_q_to_a(task_key: str, lie_dim: int, action_dim: int) -> np.ndarray:
    # -----------------------------------------------------------------------
    # Fetch family  (action = [dx, dy, dz, gripper_ctrl])
    # -----------------------------------------------------------------------
    if task_key == "fetch_reach":
        # lie layout: grip_pos(0:3), gripper_state(3:5)
        Q = np.array([
            [1, 0, 0,   0,   0 ],
            [0, 1, 0,   0,   0 ],
            [0, 0, 1,   0,   0 ],
            [0, 0, 0, 0.5, 0.5],   # gripper: mean of finger errors
        ], dtype=np.float32)
        return Q

    if task_key in ("fetch_push", "fetch_slide", "fetch_pick_and_place"):
        # lie layout: grip_pos(0:3), object_pos(3:6), gripper_state(6:8)
        # dx/dy/dz: blend grip error and object error equally so the hand
        # chases both the gripper goal and the object goal simultaneously.
        Q = np.array([
            [0.5, 0,   0,   0.5, 0,   0,   0,   0  ],
            [0,   0.5, 0,   0,   0.5, 0,   0,   0  ],
            [0,   0,   0.5, 0,   0,   0.5, 0,   0  ],
            [0,   0,   0,   0,   0,   0,   0.5, 0.5],
        ], dtype=np.float32)
        return Q

    # -----------------------------------------------------------------------
    # Shadow Dexterous Hand
    # -----------------------------------------------------------------------
    if task_key in ("shadow_manipulate_block", "shadow_manipulate_egg", "shadow_manipulate_pen"):
        # lie layout: joints(0:24), obj_pos(24:27), obj_rot_lie(27:30)
        # action: 20 tendon commands.  Map first 20 joint errors → tendons.
        # This is an approximation — exact tendon-joint Jacobian not used here.
        Q = np.zeros((20, 30), dtype=np.float32)
        Q[:20, :20] = np.eye(20)
        return Q

    if task_key == "shadow_reach":
        # lie layout: 5 fingertip positions (0:15)
        # action: 20 tendons.  No clean analytical mapping without full Jacobian.
        return np.zeros((20, 15), dtype=np.float32)

    # -----------------------------------------------------------------------
    # Adroit Hand
    # -----------------------------------------------------------------------
    if task_key == "adroit_pen":
        # lie layout: joints(0:24), pen_pos(24:27), rel_rot(27:30); action_dim=24
        Q = np.zeros((24, 30), dtype=np.float32)
        Q[:24, :24] = np.eye(24)
        return Q

    if task_key == "adroit_door":
        # lie layout: joints(0:27), latch(27), hinge(28); action_dim=28
        # Latch and hinge states have no direct action counterpart — left at 0.
        Q = np.zeros((28, 29), dtype=np.float32)
        Q[:27, :27] = np.eye(27)
        return Q

    if task_key == "adroit_hammer":
        # lie layout: joints(0:26), hammer_pos(26:29), nail_pos(29:32); action_dim=26
        Q = np.zeros((26, 32), dtype=np.float32)
        Q[:26, :26] = np.eye(26)
        return Q

    if task_key == "adroit_relocate":
        # lie layout: joints(0:30), ball_to_target(30:33); action_dim=30
        Q = np.zeros((30, 33), dtype=np.float32)
        Q[:30, :30] = np.eye(30)
        return Q

    # -----------------------------------------------------------------------
    # Franka Kitchen  (action = 9 joint position commands)
    # -----------------------------------------------------------------------
    if task_key == "franka_kitchen":
        # lie layout: robot_joints(0:9), kitchen_objs(9:26), kettle_rot_lie(26:29)
        # Only robot joint errors map directly to joint commands.
        Q = np.zeros((9, 29), dtype=np.float32)
        Q[:9, :9] = np.eye(9)
        return Q

    # Fallback for unknown tasks
    return np.zeros((action_dim, lie_dim), dtype=np.float32)
