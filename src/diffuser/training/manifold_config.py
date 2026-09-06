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

  Shadow Hand (4 tasks):
    q_ambient_dim=31  (joints=24, obj_pos=3, obj_quat=4)
    action_dim=20     (joint torques)
    step_dim=51       — obj_quat at step[27:31] is SO(3)

  Franka Kitchen / Adroit: all Euclidean (quaternion-in-q TBD per task spec).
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

# Shadow Hand: q = [joints(24) | obj_pos(3) | obj_quat(4)], action = torques(20)
# step_dim=51; obj_quat occupies q[27:31] = step[27:31]
_SHADOW_HAND_CFG = ManifoldTrainingConfig(
    so3_slices=[SO3Slice(start=27, stop=31, convention="wxyz")]
)

# Franka Kitchen and Adroit: quaternion components not yet confirmed.
# TODO: fill once envs/task_specs.py finalises the ambient layout.
_FRANKA_CFG = ManifoldTrainingConfig.euclidean()
_ADROIT_CFG = ManifoldTrainingConfig.euclidean()

TASK_MANIFOLDS: dict[str, ManifoldTrainingConfig] = {
    "fetch_reach":            _FETCH_CFG,
    "fetch_push":             _FETCH_CFG,
    "fetch_slide":            _FETCH_CFG,
    "fetch_pick_and_place":   _FETCH_CFG,
    "shadow_hand_block_lift": _SHADOW_HAND_CFG,
    "shadow_hand_door":       _SHADOW_HAND_CFG,
    "shadow_hand_egg":        _SHADOW_HAND_CFG,
    "shadow_hand_pen":        _SHADOW_HAND_CFG,
    "franka_kitchen":         _FRANKA_CFG,
    "adroit_pen":             _ADROIT_CFG,
    "adroit_door":            _ADROIT_CFG,
    "adroit_hammer":          _ADROIT_CFG,
    "adroit_relocate":        _ADROIT_CFG,
}


def get_manifold_config(task: str) -> ManifoldTrainingConfig:
    """Returns the ManifoldTrainingConfig for task.  Falls back to all-Euclidean."""
    return TASK_MANIFOLDS.get(task, ManifoldTrainingConfig.euclidean())
