"""Task-specific manifold training configurations.

Describes which slices of the flat trajectory step vector (q || action) are
SO(3) quaternion components that require manifold-aware treatment during
training (FM slerp / IGSO(3) geometric noise).

All other dimensions are treated as ordinary Euclidean ℝ^n.

step_dim breakdown per task
---------------------------
  Fetch{Reach,Push,Slide,PickAndPlace}:
    q_ambient_dim=5  (grip_pos=3, gripper_state=2)
    action_dim=4     (dx, dy, dz, gripper_ctrl)
    step_dim=9       — all Euclidean, no SO(3) components

  Shadow Hand (4 tasks) — SMPL-like per-joint SO(3):
    q_ambient_dim=45  (7 SO(3) quats + 10 scalars + obj_pos(3) + obj_quat(4))
    action_dim=20     (joint torques)
    step_dim=65
    SO(3) slices (8 total):
      step[0:4]   wrist       SO(3)
      step[4:8]   ff_mcp      SO(3)
      step[10:14] mf_mcp      SO(3)
      step[16:20] rf_mcp      SO(3)
      step[23:27] lf_mcp      SO(3)
      step[29:33] th_cmc      SO(3)
      step[33:37] th_mcp      SO(3)
      step[41:45] obj_rot     SO(3)

  Adroit hand tasks — SMPL-like per-joint SO(3) (same hand groups as Shadow Hand):
    All Adroit tasks share the same 7 hand SO(3) slices at step[0:4..33:37].
    No object quaternion (pen uses relative rotation ℝ³; door/hammer/relocate
    have Euclidean object positions/goals only).
    q_ambient_dim: pen=44, door=43, hammer=46, relocate=47
    action_dim:    pen=24, door=28, hammer=26, relocate=30
    step_dim:      pen=68, door=71, hammer=72, relocate=77

  Franka Kitchen — kettle quaternion only:
    q_ambient_dim=30  (arm(9) + kitchen_objs(17) + kettle_quat(4))
    action_dim=9
    step_dim=39
    SO(3) slices (1): step[26:30] kettle_quat (xyzw)
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SO3Slice:
    """One quaternion component in the step vector (step_dim = q_ambient + action)."""

    start: int              # start index in step_dim
    stop: int               # stop index (exclusive); span must be exactly 4
    convention: str = "wxyz"

    @property
    def step_slice(self) -> slice:
        return slice(self.start, self.stop)

    def __post_init__(self) -> None:
        if self.stop - self.start != 4:
            raise ValueError(f"SO3Slice span must be 4, got {self.stop - self.start}")


@dataclass
class ManifoldTrainingConfig:
    """Manifold configuration used during diffuser TRAINING.

    so3_slices: quaternion components within step_dim (wxyz, span=4 each).
    Empty list = all-Euclidean (Fetch, Adroit, plain Franka Kitchen).
    """

    so3_slices: list[SO3Slice] = field(default_factory=list)

    @classmethod
    def euclidean(cls) -> "ManifoldTrainingConfig":
        return cls(so3_slices=[])

    @property
    def has_so3(self) -> bool:
        return bool(self.so3_slices)


# ---------------------------------------------------------------------------
# Per-task registry
# ---------------------------------------------------------------------------

_FETCH_CFG = ManifoldTrainingConfig.euclidean()

# Shadow Hand — SMPL-like per-joint SO(3) representation
# q_ambient_dim=45, action_dim=20, step_dim=65
# 8 SO(3) quaternion tokens (wxyz) at the following step positions:
_SHADOW_HAND_CFG = ManifoldTrainingConfig(so3_slices=[
    SO3Slice(start=0,  stop=4,  convention="wxyz"),  # wrist
    SO3Slice(start=4,  stop=8,  convention="wxyz"),  # ff_mcp
    SO3Slice(start=10, stop=14, convention="wxyz"),  # mf_mcp
    SO3Slice(start=16, stop=20, convention="wxyz"),  # rf_mcp
    SO3Slice(start=23, stop=27, convention="wxyz"),  # lf_mcp
    SO3Slice(start=29, stop=33, convention="wxyz"),  # th_cmc
    SO3Slice(start=33, stop=37, convention="wxyz"),  # th_mcp
    SO3Slice(start=41, stop=45, convention="wxyz"),  # obj_rot
])

# Franka Kitchen: q = [robot(9) | objects(17) | kettle_quat(4)], action=9
# step_dim=39; kettle_quat at q[26:30] = step[26:30], convention xyzw
_FRANKA_CFG = ManifoldTrainingConfig(
    so3_slices=[SO3Slice(start=26, stop=30, convention="xyzw")]
)

# Adroit: all 4 tasks share the same 7 hand SO(3) slices (wrist + 6 MCP/CMC joints).
# No object quaternion in any Adroit task q (pen: rel_rot ℝ³; others: Euclidean goals).
# The 7 SO(3) slices are identical for all Adroit tasks:
#   step[0:4] wrist, step[4:8] ff_mcp, step[10:14] mf_mcp, step[16:20] rf_mcp,
#   step[23:27] lf_mcp, step[29:33] th_cmc, step[33:37] th_mcp
_ADROIT_HAND_SO3 = [
    SO3Slice(start=0,  stop=4,  convention="wxyz"),  # wrist
    SO3Slice(start=4,  stop=8,  convention="wxyz"),  # ff_mcp
    SO3Slice(start=10, stop=14, convention="wxyz"),  # mf_mcp
    SO3Slice(start=16, stop=20, convention="wxyz"),  # rf_mcp
    SO3Slice(start=23, stop=27, convention="wxyz"),  # lf_mcp
    SO3Slice(start=29, stop=33, convention="wxyz"),  # th_cmc
    SO3Slice(start=33, stop=37, convention="wxyz"),  # th_mcp
]
_ADROIT_CFG = ManifoldTrainingConfig(so3_slices=_ADROIT_HAND_SO3)

TASK_MANIFOLDS: dict[str, ManifoldTrainingConfig] = {
    # Fetch — all Euclidean
    "fetch_reach":              _FETCH_CFG,
    "fetch_push":               _FETCH_CFG,
    "fetch_slide":              _FETCH_CFG,
    "fetch_pick_and_place":     _FETCH_CFG,
    # Shadow Hand manipulation — object quaternion at step[27:31]
    "shadow_manipulate_block":  _SHADOW_HAND_CFG,
    "shadow_manipulate_egg":    _SHADOW_HAND_CFG,
    "shadow_manipulate_pen":    _SHADOW_HAND_CFG,
    # Pen comparison variants
    "shadow_manipulate_pen_kin": _SHADOW_HAND_CFG,          # 45-dim SO(3), same slices
    "shadow_manipulate_pen_euc": ManifoldTrainingConfig.euclidean(),  # 31-dim flat
    # Shadow reach — fingertip positions only, all Euclidean
    "shadow_reach":             ManifoldTrainingConfig.euclidean(),
    # Franka Kitchen — kettle quaternion at step[26:30]
    "franka_kitchen":           _FRANKA_CFG,
    # Adroit — 7 SO(3) hand slices (same for all 4 tasks; no object quaternion)
    "adroit_pen":               _ADROIT_CFG,
    "adroit_door":              _ADROIT_CFG,
    "adroit_hammer":            _ADROIT_CFG,
    "adroit_relocate":          _ADROIT_CFG,
}


def get_manifold_config(task: str) -> ManifoldTrainingConfig:
    """Returns the ManifoldTrainingConfig for task.  Falls back to all-Euclidean."""
    return TASK_MANIFOLDS.get(task, ManifoldTrainingConfig.euclidean())
