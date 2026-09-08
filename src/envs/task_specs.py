"""Per-task specifications for WOLF's three task families.

Each TaskSpec bundles everything that varies between tasks:
  - manifold:     StateManifold describing q's geometry (Euclidean vs SO(3) components)
  - q_ambient_dim: dimension of q as stored in trajectories / output by the diffuser
  - action_dim:   dimension of the action vector
  - obs_to_q:     extracts q from a gymnasium obs dict (ambient representation)
  - obs_to_z:     builds the adaLN conditioning vector z_t
  - env_id:       Gymnasium environment id string
  - paths:        ArtifactPaths — standardised storage locations for this task

Storage layout (relative to a configurable root, default "./artifacts"):
  <root>/<task_key>/
    expert_policy/   - SAC+HER checkpoint (.zip)
    dataset/         - diffuser training dataset (.h5)
    diffuser/        - trained diffuser weights + config
    evaluation/      - eval result CSVs / plots

Observation-space indices are verified against:
  - Fetch:        gymnasium_robotics/envs/fetch/fetch_env.py
  - Shadow Hand:  robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block/
  - Adroit Pen:   robotics.farama.org/envs/adroit_hand/adroit_pen/
  - Franka Kitchen: robotics.farama.org/envs/franka_kitchen/franka_kitchen/
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict

import numpy as np

from src.correction.manifold import EuclideanComponent, SO3Component, StateManifold
from src.kinematics import build_smpl_q, get_kinematics_config

# ---------------------------------------------------------------------------
# Storage paths
# ---------------------------------------------------------------------------

_DEFAULT_ARTIFACT_ROOT = os.environ.get("WOLF_ARTIFACT_ROOT", "./artifacts")


@dataclass
class ArtifactPaths:
    """Standardised on-disk locations for one task's artifacts."""

    root: str  # e.g.  ./artifacts/fetch_reach

    @property
    def expert_policy_dir(self) -> str:
        return os.path.join(self.root, "expert_policy")

    @property
    def expert_policy_checkpoint(self) -> str:
        return os.path.join(self.expert_policy_dir, "sac_her_final.pt")

    @property
    def dataset_dir(self) -> str:
        return os.path.join(self.root, "dataset")

    @property
    def dataset_h5(self) -> str:
        return os.path.join(self.dataset_dir, "diffuser_train.h5")

    @property
    def dataset_meta_csv(self) -> str:
        return os.path.join(self.dataset_dir, "diffuser_train_meta.csv")

    @property
    def diffuser_dir(self) -> str:
        return os.path.join(self.root, "diffuser")

    @property
    def diffuser_checkpoint(self) -> str:
        return os.path.join(self.diffuser_dir, "model.pt")

    @property
    def diffuser_config(self) -> str:
        return os.path.join(self.diffuser_dir, "config.yaml")

    @property
    def evaluation_dir(self) -> str:
        return os.path.join(self.root, "evaluation")

    def makedirs(self) -> None:
        for d in (
            self.expert_policy_dir,
            self.dataset_dir,
            self.diffuser_dir,
            self.evaluation_dir,
        ):
            os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# TaskSpec
# ---------------------------------------------------------------------------


@dataclass
class TaskSpec:
    """Everything that varies per task."""

    key: str                                    # e.g. "fetch_reach"
    env_id: str                                 # Gymnasium environment id
    manifold: StateManifold
    action_dim: int
    obs_to_q: Callable[[dict], np.ndarray]      # obs dict -> q (ambient)
    obs_to_z: Callable[[dict], np.ndarray]      # obs dict -> z (adaLN conditioning)
    obs_to_z_relative: Callable[[dict], np.ndarray] | None = None  # goal as (desired - achieved); None for non-GoalEnv
    task_family: str = ""                       # e.g. "Fetch", "MuJoCo", "RoboSuite"
    artifact_root: str = _DEFAULT_ARTIFACT_ROOT
    is_goal_env: bool = True                    # GoalEnv: obs has desired_goal/achieved_goal
    reward_threshold: float = float("inf")      # min episode return for dataset inclusion
                                                # (locomotion only; GoalEnv tasks use is_success)
    obs_to_sim_state: Callable[..., tuple] | None = None
    # (q_obs, x=0.0, y=0.0) -> (qpos, qvel) for env.unwrapped.set_state()
    # Only set for locomotion tasks; None for GoalEnv tasks.

    @property
    def q_ambient_dim(self) -> int:
        return self.manifold.ambient_dim

    @property
    def q_lie_dim(self) -> int:
        return self.manifold.lie_dim

    @property
    def paths(self) -> ArtifactPaths:
        if self.task_family:
            root = os.path.join(self.artifact_root, self.task_family, self.key)
        else:
            root = os.path.join(self.artifact_root, self.key)
        return ArtifactPaths(root)

    def flatten_obs(self, obs) -> np.ndarray:
        """Flatten env observation to a 1-D float32 array for the SAC policy.

        GoalEnv:     concat([obs['observation'], flatten(obs['desired_goal'])])
        Non-GoalEnv: obs['observation']  (or obs directly if flat array)
        """
        if self.is_goal_env:
            return np.concatenate(
                [np.asarray(obs["observation"]).ravel(),
                 _flatten_goal(obs["desired_goal"])]
            ).astype(np.float32)
        if isinstance(obs, dict):
            return obs["observation"].astype(np.float32)
        return np.asarray(obs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Fetch (4 tasks) — all Euclidean
# ---------------------------------------------------------------------------

def _fetch_obs_to_q(has_object: bool) -> Callable[[dict], np.ndarray]:
    def _extract(obs: dict) -> np.ndarray:
        o = obs["observation"]
        # Observation layout (Farama docs):
        #   has_object=False (FetchReach, 10-dim):
        #     [0:3] grip_pos, [3:5] gripper_state, [5:10] velocities
        #   has_object=True (FetchPush/Slide/PickAndPlace, 25-dim):
        #     [0:3] grip_pos, [3:6] object_pos, [6:9] object_rel_pos,
        #     [9:11] gripper_state, [11:13] object_rot(euler), [13:25] velocities
        if has_object:
            grip_pos      = o[0:3]
            object_pos    = o[3:6]    # object/puck/block position — must track
            gripper_state = o[9:11]
            return np.concatenate([grip_pos, object_pos, gripper_state]).astype(np.float32)
        else:
            grip_pos      = o[0:3]
            gripper_state = o[3:5]
            return np.concatenate([grip_pos, gripper_state]).astype(np.float32)
    return _extract


def _fetch_obs_to_z(obs: dict) -> np.ndarray:
    return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)


def _fetch_obs_to_z_relative(obs: dict) -> np.ndarray:
    goal_delta = obs["desired_goal"] - obs["achieved_goal"]
    return np.concatenate([obs["observation"], goal_delta]).astype(np.float32)


def _make_fetch(key: str, env_id: str, has_object: bool) -> TaskSpec:
    if has_object:
        # grip_pos(3) + object_pos(3) + gripper_state(2) = 8-dim, all Euclidean
        manifold = StateManifold.euclidean(8)
    else:
        # grip_pos(3) + gripper_state(2) = 5-dim, all Euclidean
        manifold = StateManifold.euclidean(5)
    return TaskSpec(
        key=key,
        env_id=env_id,
        manifold=manifold,
        action_dim=4,   # dx, dy, dz, gripper_ctrl
        obs_to_q=_fetch_obs_to_q(has_object),
        obs_to_z=_fetch_obs_to_z,
        obs_to_z_relative=_fetch_obs_to_z_relative,
        task_family="Fetch",
    )


# ---------------------------------------------------------------------------
# Shadow Dexterous Hand — manipulation tasks have SO(3) object orientation
# ---------------------------------------------------------------------------

def _shadow_manipulate_obs_to_q(obs: dict) -> np.ndarray:
    """SMPL-like q (45-dim): anatomical SO(3) joint tokens + object pose.

    7 SO(3) hand joints (quaternion) + 10 scalar DOFs + obj_pos(3) + obj_quat(4).
    See src/kinematics/task_configs/shadow_hand.py for full layout.
    """
    _cfg = get_kinematics_config("shadow_manipulate_block")
    return build_smpl_q(obs, _cfg)


def _shadow_manipulate_obs_to_z(obs: dict) -> np.ndarray:
    return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)


def _shadow_manipulate_obs_to_z_relative(obs: dict) -> np.ndarray:
    goal_delta = obs["desired_goal"] - obs["achieved_goal"]
    return np.concatenate([obs["observation"], goal_delta]).astype(np.float32)


def _shadow_reach_obs_to_q(obs: dict) -> np.ndarray:
    """HandReach: q = fingertip positions (5 tips × ℝ³ = ℝ¹⁵).

    Observation layout (63-dim, Farama docs):
      [0:24]  joint angular positions
      [24:48] joint angular velocities
      [48:63] fingertip positions: FF(3), MF(3), RF(3), LF(3), Th(3)
    desired_goal is also 15-dim fingertip targets — same layout.
    """
    o = obs["observation"]
    return o[48:63].astype(np.float32)


def _make_shadow_manipulate(key: str, env_id: str) -> TaskSpec:
    # 45-dim SMPL q: 7 SO(3) quats + 10 scalars + obj_pos(3) + obj_quat(4)
    # Layout (matches src/kinematics/task_configs/shadow_hand.py):
    #   [0:4]   wrist SO(3)   [4:8]  ff_mcp SO(3)  [8]  ff_pip  [9]  ff_dip
    #   [10:14] mf_mcp SO(3)  [14] mf_pip [15] mf_dip
    #   [16:20] rf_mcp SO(3)  [20] rf_pip [21] rf_dip  [22] lf_cmc
    #   [23:27] lf_mcp SO(3)  [27] lf_pip [28] lf_dip
    #   [29:33] th_cmc SO(3)  [33:37] th_mcp SO(3)  [37] th_ip
    #   [38:41] obj_pos  [41:45] obj_rot SO(3)
    manifold = StateManifold(
        [
            SO3Component(slice(0,  4),  convention="wxyz"),  # wrist
            SO3Component(slice(4,  8),  convention="wxyz"),  # ff_mcp
            EuclideanComponent(slice(8,  10)),                # ff_pip, ff_dip
            SO3Component(slice(10, 14), convention="wxyz"),  # mf_mcp
            EuclideanComponent(slice(14, 16)),                # mf_pip, mf_dip
            SO3Component(slice(16, 20), convention="wxyz"),  # rf_mcp
            EuclideanComponent(slice(20, 23)),                # rf_pip, rf_dip, lf_cmc
            SO3Component(slice(23, 27), convention="wxyz"),  # lf_mcp
            EuclideanComponent(slice(27, 29)),                # lf_pip, lf_dip
            SO3Component(slice(29, 33), convention="wxyz"),  # th_cmc
            SO3Component(slice(33, 37), convention="wxyz"),  # th_mcp
            EuclideanComponent(slice(37, 41)),                # th_ip + obj_pos
            SO3Component(slice(41, 45), convention="wxyz"),  # obj_rot
        ]
    )
    return TaskSpec(
        key=key,
        env_id=env_id,
        manifold=manifold,
        action_dim=20,
        obs_to_q=_shadow_manipulate_obs_to_q,
        obs_to_z=_shadow_manipulate_obs_to_z,
        obs_to_z_relative=_shadow_manipulate_obs_to_z_relative,
        task_family="Shadow",
    )


# ---------------------------------------------------------------------------
# Shadow Hand Pen — Kinematic / Euclidean comparison variants
# ---------------------------------------------------------------------------

_SHADOW_PEN_ENV_ID = "HandManipulatePenRotateDense-v1"

# Euclidean (31-dim) obs_to_q: raw joints(24) + obj_pos(3) + obj_quat_wxyz(4)
def _shadow_pen_euc_obs_to_q(obs: dict) -> np.ndarray:
    o = obs["observation"]
    return np.concatenate([o[0:24], o[54:57], o[57:61]]).astype(np.float32)


def make_shadow_pen_spec(obs_variant: str) -> TaskSpec:
    """Factory for shadow_manipulate_pen comparison variants.

    obs_variant="kinematic" → 45-dim SMPL (7 SO(3) hand + obj_rot)
    obs_variant="euclidean"  → 31-dim flat scalar (joints + obj_pos + obj_quat)

    Both share env_id, obs_to_z, and the same expert checkpoint directory
    (artifacts/Shadow/shadow_manipulate_pen/expert/).  Datasets and diffusers
    are stored in separate sub-trees under shadow_manipulate_pen_{kin,euc}/.
    """
    if obs_variant == "kinematic":
        key = "shadow_manipulate_pen_kin"
        manifold = StateManifold([
            SO3Component(slice(0,  4),  convention="wxyz"),  # wrist
            SO3Component(slice(4,  8),  convention="wxyz"),  # ff_mcp
            EuclideanComponent(slice(8,  10)),                # ff_pip, ff_dip
            SO3Component(slice(10, 14), convention="wxyz"),  # mf_mcp
            EuclideanComponent(slice(14, 16)),                # mf_pip, mf_dip
            SO3Component(slice(16, 20), convention="wxyz"),  # rf_mcp
            EuclideanComponent(slice(20, 23)),                # rf_pip, rf_dip, lf_cmc
            SO3Component(slice(23, 27), convention="wxyz"),  # lf_mcp
            EuclideanComponent(slice(27, 29)),                # lf_pip, lf_dip
            SO3Component(slice(29, 33), convention="wxyz"),  # th_cmc
            SO3Component(slice(33, 37), convention="wxyz"),  # th_mcp
            EuclideanComponent(slice(37, 41)),                # th_ip + obj_pos
            SO3Component(slice(41, 45), convention="wxyz"),  # obj_rot
        ])
        obs_to_q = _shadow_manipulate_obs_to_q
    elif obs_variant == "euclidean":
        key = "shadow_manipulate_pen_euc"
        manifold = StateManifold.euclidean(31)
        obs_to_q = _shadow_pen_euc_obs_to_q
    else:
        raise ValueError(f"obs_variant must be 'kinematic' or 'euclidean', got {obs_variant!r}")

    return TaskSpec(
        key=key,
        env_id=_SHADOW_PEN_ENV_ID,
        manifold=manifold,
        action_dim=20,
        obs_to_q=obs_to_q,
        obs_to_z=_shadow_manipulate_obs_to_z,
        obs_to_z_relative=_shadow_manipulate_obs_to_z_relative,
        task_family="Shadow",
    )


def _make_shadow_reach(key: str, env_id: str) -> TaskSpec:
    def _obs_to_z(obs: dict) -> np.ndarray:
        return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)

    def _obs_to_z_relative(obs: dict) -> np.ndarray:
        goal_delta = obs["desired_goal"] - obs["achieved_goal"]
        return np.concatenate([obs["observation"], goal_delta]).astype(np.float32)

    return TaskSpec(
        key=key,
        env_id=env_id,
        manifold=StateManifold.euclidean(15),   # 5 fingertip positions × ℝ³, all Euclidean
        action_dim=20,
        obs_to_q=_shadow_reach_obs_to_q,
        obs_to_z=_obs_to_z,
        obs_to_z_relative=_obs_to_z_relative,
        task_family="Shadow",
    )


# ---------------------------------------------------------------------------
# Adroit Hand — pen task has relative rotation (already ℝ³); others Euclidean
# ---------------------------------------------------------------------------

def _adroit_pen_obs_to_q(obs: dict) -> np.ndarray:
    """SMPL-like q (44-dim): anatomical hand SO(3) tokens + pen pose.

    Layout: hand(38) + pen_pos(3) + pen_rel_rot(3, ℝ³ Euclidean).
    See src/kinematics/task_configs/adroit.py for full spec.
    """
    _cfg = get_kinematics_config("adroit_pen")
    return build_smpl_q(obs, _cfg)


def _adroit_obs_to_z(obs: dict) -> np.ndarray:
    return obs["observation"].astype(np.float32)   # Adroit uses flat obs, no goal dict


def _make_adroit_pen() -> TaskSpec:
    # 44-dim SMPL q: 7 SO(3) hand quats + 10 scalars + pen_pos(3) + pen_rel_rot(3)
    # Same hand SO(3) layout as Shadow Hand: [0:38] hand, [38:44] pen pose
    manifold = StateManifold([
        SO3Component(slice(0,  4),  convention="wxyz"),  # wrist
        SO3Component(slice(4,  8),  convention="wxyz"),  # ff_mcp
        EuclideanComponent(slice(8,  10)),               # ff_pip, ff_dip
        SO3Component(slice(10, 14), convention="wxyz"),  # mf_mcp
        EuclideanComponent(slice(14, 16)),               # mf_pip, mf_dip
        SO3Component(slice(16, 20), convention="wxyz"),  # rf_mcp
        EuclideanComponent(slice(20, 23)),               # rf_pip, rf_dip, lf_cmc
        SO3Component(slice(23, 27), convention="wxyz"),  # lf_mcp
        EuclideanComponent(slice(27, 29)),               # lf_pip, lf_dip
        SO3Component(slice(29, 33), convention="wxyz"),  # th_cmc
        SO3Component(slice(33, 37), convention="wxyz"),  # th_mcp
        EuclideanComponent(slice(37, 44)),               # th_ip + pen_pos(3) + pen_rel_rot(3)
    ])
    return TaskSpec(
        key="adroit_pen",
        env_id="AdroitHandPen-v1",
        manifold=manifold,
        action_dim=24,
        obs_to_q=_adroit_pen_obs_to_q,
        obs_to_z=_adroit_obs_to_z,
        is_goal_env=False,
        task_family="Adroit",
    )


def _adroit_door_obs_to_q(obs: dict) -> np.ndarray:
    """SMPL-like q (43-dim): anatomical hand SO(3) tokens + arm + door state.

    Layout: hand(38) + arm_rot(3) + door_state(2).
    See src/kinematics/task_configs/adroit.py for full spec.
    """
    _cfg = get_kinematics_config("adroit_door")
    return build_smpl_q(obs, _cfg)


def _adroit_hammer_obs_to_q(obs: dict) -> np.ndarray:
    """SMPL-like q (46-dim): anatomical hand SO(3) tokens + arm + object pose.

    Layout: hand(38) + arm_rot(2) + hammer_pos(3) + nail_pos(3).
    See src/kinematics/task_configs/adroit.py for full spec.
    """
    _cfg = get_kinematics_config("adroit_hammer")
    return build_smpl_q(obs, _cfg)


def _adroit_relocate_obs_to_q(obs: dict) -> np.ndarray:
    """SMPL-like q (47-dim): anatomical hand SO(3) tokens + arm + goal difference.

    Layout: hand(38) + arm_joints(6) + ball_to_target(3).
    See src/kinematics/task_configs/adroit.py for full spec.
    """
    _cfg = get_kinematics_config("adroit_relocate")
    return build_smpl_q(obs, _cfg)


def _make_adroit_door() -> TaskSpec:
    # 43-dim SMPL q: 7 SO(3) hand quats + 10 scalars + arm_rot(3) + door_state(2)
    manifold = StateManifold([
        SO3Component(slice(0,  4),  convention="wxyz"),  # wrist
        SO3Component(slice(4,  8),  convention="wxyz"),  # ff_mcp
        EuclideanComponent(slice(8,  10)),               # ff_pip, ff_dip
        SO3Component(slice(10, 14), convention="wxyz"),  # mf_mcp
        EuclideanComponent(slice(14, 16)),               # mf_pip, mf_dip
        SO3Component(slice(16, 20), convention="wxyz"),  # rf_mcp
        EuclideanComponent(slice(20, 23)),               # rf_pip, rf_dip, lf_cmc
        SO3Component(slice(23, 27), convention="wxyz"),  # lf_mcp
        EuclideanComponent(slice(27, 29)),               # lf_pip, lf_dip
        SO3Component(slice(29, 33), convention="wxyz"),  # th_cmc
        SO3Component(slice(33, 37), convention="wxyz"),  # th_mcp
        EuclideanComponent(slice(37, 43)),               # th_ip + arm_rot(3) + door_state(2)
    ])
    return TaskSpec(
        key="adroit_door",
        env_id="AdroitHandDoor-v1",
        manifold=manifold,
        action_dim=28,
        obs_to_q=_adroit_door_obs_to_q,
        obs_to_z=_adroit_obs_to_z,
        is_goal_env=False,
        task_family="Adroit",
    )


def _make_adroit_hammer() -> TaskSpec:
    # 46-dim SMPL q: 7 SO(3) hand quats + 10 scalars + arm_rot(2) + hammer_pos(3) + nail_pos(3)
    manifold = StateManifold([
        SO3Component(slice(0,  4),  convention="wxyz"),  # wrist
        SO3Component(slice(4,  8),  convention="wxyz"),  # ff_mcp
        EuclideanComponent(slice(8,  10)),               # ff_pip, ff_dip
        SO3Component(slice(10, 14), convention="wxyz"),  # mf_mcp
        EuclideanComponent(slice(14, 16)),               # mf_pip, mf_dip
        SO3Component(slice(16, 20), convention="wxyz"),  # rf_mcp
        EuclideanComponent(slice(20, 23)),               # rf_pip, rf_dip, lf_cmc
        SO3Component(slice(23, 27), convention="wxyz"),  # lf_mcp
        EuclideanComponent(slice(27, 29)),               # lf_pip, lf_dip
        SO3Component(slice(29, 33), convention="wxyz"),  # th_cmc
        SO3Component(slice(33, 37), convention="wxyz"),  # th_mcp
        EuclideanComponent(slice(37, 46)),               # th_ip + arm_rot(2) + hammer_pos + nail_pos
    ])
    return TaskSpec(
        key="adroit_hammer",
        env_id="AdroitHandHammer-v1",
        manifold=manifold,
        action_dim=26,
        obs_to_q=_adroit_hammer_obs_to_q,
        obs_to_z=_adroit_obs_to_z,
        is_goal_env=False,
        task_family="Adroit",
    )


def _make_adroit_relocate() -> TaskSpec:
    # 47-dim SMPL q: 7 SO(3) hand quats + 10 scalars + arm_joints(6) + ball_to_target(3)
    manifold = StateManifold([
        SO3Component(slice(0,  4),  convention="wxyz"),  # wrist
        SO3Component(slice(4,  8),  convention="wxyz"),  # ff_mcp
        EuclideanComponent(slice(8,  10)),               # ff_pip, ff_dip
        SO3Component(slice(10, 14), convention="wxyz"),  # mf_mcp
        EuclideanComponent(slice(14, 16)),               # mf_pip, mf_dip
        SO3Component(slice(16, 20), convention="wxyz"),  # rf_mcp
        EuclideanComponent(slice(20, 23)),               # rf_pip, rf_dip, lf_cmc
        SO3Component(slice(23, 27), convention="wxyz"),  # lf_mcp
        EuclideanComponent(slice(27, 29)),               # lf_pip, lf_dip
        SO3Component(slice(29, 33), convention="wxyz"),  # th_cmc
        SO3Component(slice(33, 37), convention="wxyz"),  # th_mcp
        EuclideanComponent(slice(37, 47)),               # th_ip + arm_joints(6) + ball_to_target(3)
    ])
    return TaskSpec(
        key="adroit_relocate",
        env_id="AdroitHandRelocate-v1",
        manifold=manifold,
        action_dim=30,
        obs_to_q=_adroit_relocate_obs_to_q,
        obs_to_z=_adroit_obs_to_z,
        is_goal_env=False,
        task_family="Adroit",
    )


# ---------------------------------------------------------------------------
# Franka Kitchen — mostly Euclidean; kettle has full SO(3) orientation
# ---------------------------------------------------------------------------

def _franka_kitchen_obs_to_q(obs: dict) -> np.ndarray:
    """SMPL-like q (30-dim): 9 arm/gripper joints + kitchen objects + kettle SO(3).

    q layout: [0:9] joints (1 token each), [9:26] kitchen_objs, [26:30] kettle_quat.
    Same total dims as before; arm joints now individually tokenised for JointTokenDiffuser.
    See src/kinematics/task_configs/franka_kitchen.py for full spec.
    """
    _cfg = get_kinematics_config("franka_kitchen")
    return build_smpl_q(obs, _cfg)


def _flatten_goal(goal) -> np.ndarray:
    """Flatten a goal that may be a flat ndarray or a nested dict (FrankaKitchen).

    Dict goals are concatenated in sorted-key order so the layout is deterministic
    across env.reset() calls and Minari episode loading.
    """
    if isinstance(goal, dict):
        return np.concatenate([np.asarray(goal[k]).ravel() for k in sorted(goal.keys())])
    return np.asarray(goal).ravel()


def _franka_obs_to_z(obs: dict) -> np.ndarray:
    return np.concatenate([obs["observation"], _flatten_goal(obs["desired_goal"])]).astype(np.float32)


def _franka_obs_to_z_relative(obs: dict) -> np.ndarray:
    ag_flat = _flatten_goal(obs["achieved_goal"])
    dg_flat = _flatten_goal(obs["desired_goal"])
    return np.concatenate([obs["observation"], dg_flat - ag_flat]).astype(np.float32)


def _make_franka_kitchen() -> TaskSpec:
    # q ambient: 9 (robot joints) + 17 (object states) + 4 (kettle quat) = 30
    # q lie:     9 + 17 + 3 = 29
    manifold = StateManifold(
        [
            EuclideanComponent(slice(0, 9)),    # Franka joint positions ℝ⁹
            EuclideanComponent(slice(9, 26)),   # kitchen objects(14) + kettle_pos(3) = ℝ¹⁷
            SO3Component(slice(26, 30), convention="xyzw"),  # kettle quaternion SO(3)
        ]
    )
    return TaskSpec(
        key="franka_kitchen",
        env_id="FrankaKitchen-v1",
        manifold=manifold,
        action_dim=9,   # Franka arm joint torques/positions
        obs_to_q=_franka_kitchen_obs_to_q,
        obs_to_z=_franka_obs_to_z,
        obs_to_z_relative=_franka_obs_to_z_relative,
        task_family="Franka",
    )


# ---------------------------------------------------------------------------
# Locomotion (MuJoCo continuous control) — all Euclidean, no goal conditioning
# ---------------------------------------------------------------------------
#
# obs_to_q:  full flat observation = qpos (x/y excluded) + qvel.
#            Guidance acts on the complete kinematic state so velocity error
#            is included alongside position error.
#            Dimensions verified:
#              Hopper-v4       obs[0:11]  = qpos(5)  + qvel(6)
#              HalfCheetah-v4  obs[0:17]  = qpos(8)  + qvel(9)
#              Walker2d-v4     obs[0:17]  = qpos(8)  + qvel(9)
#              Ant-v4          obs[0:27]  = qpos(13) + qvel(14)
#
# obs_to_z:  same as obs_to_q for locomotion (full flat observation).
#
# Both callables accept either a dict {"observation": ndarray, ...} (from
# RobustEnv / test_diffuser) or a raw flat ndarray (from gymnasium directly
# in train/collect scripts).


def _loco_obs_array(obs) -> np.ndarray:
    """Extract the flat obs array from dict or raw ndarray."""
    if isinstance(obs, dict):
        return obs["observation"]
    return np.asarray(obs)


def _make_ant() -> TaskSpec:
    """Ant-v4: full kinematic state (qpos + qvel) for guidance.

    qpos layout (13 dims, x/y excluded):
      [0]    z_height          ℝ
      [1:5]  body quaternion   SO(3)  MuJoCo wxyz convention
      [5:13] 8 joint angles    ℝ⁸
    qvel layout (14 dims):
      [13:16] linear velocity  ℝ³
      [16:19] angular velocity ℝ³  (already Lie algebra element — no SO(3) wrapping needed)
      [19:27] 8 joint velocities ℝ⁸
    """
    manifold = StateManifold([
        EuclideanComponent(slice(0, 1)),               # z height
        SO3Component(slice(1, 5), convention="wxyz"),  # body orientation quaternion
        EuclideanComponent(slice(5, 13)),              # 8 joint angles
        EuclideanComponent(slice(13, 27)),             # 14 velocity dims (all Euclidean)
    ])

    def obs_to_q(obs) -> np.ndarray:
        return _loco_obs_array(obs)[:27].astype(np.float32)

    def obs_to_z(obs) -> np.ndarray:
        return _loco_obs_array(obs).astype(np.float32)

    def obs_to_sim_state(q_obs: np.ndarray, x: float = 0.0, y: float = 0.0):
        """(q_obs[27], x, y) -> (qpos[15], qvel[14]) for env.unwrapped.set_state().
        Ant qpos[0:2] = x,y root (excluded from obs); qpos[2:15] = obs[:13].
        """
        qpos = np.concatenate([[x, y], q_obs[:13]]).astype(np.float64)
        qvel = q_obs[13:27].astype(np.float64)
        return qpos, qvel

    return TaskSpec(
        key="ant_walk",
        env_id="Ant-v4",
        manifold=manifold,
        action_dim=8,
        obs_to_q=obs_to_q,
        obs_to_z=obs_to_z,
        obs_to_sim_state=obs_to_sim_state,
        is_goal_env=False,
        reward_threshold=4000.0,
        task_family="MuJoCo",
    )


def _make_locomotion(
    key: str,
    env_id: str,
    obs_dim: int,
    action_dim: int,
    n_pos: int,
    reward_threshold: float,
) -> TaskSpec:
    """Factory for MuJoCo locomotion tasks (Hopper, HalfCheetah, Walker2d).

    q = full obs = qpos (x excluded) + qvel (obs_dim total, all Euclidean).
    Guidance acts on both position and velocity error.
    n_pos: number of qpos dims (excluding root x); used to split obs into qpos/qvel
           for env.unwrapped.set_state() in visualization.
    """
    manifold = StateManifold.euclidean(obs_dim)

    def obs_to_q(obs) -> np.ndarray:
        return _loco_obs_array(obs)[:obs_dim].astype(np.float32)

    def obs_to_z(obs) -> np.ndarray:
        return _loco_obs_array(obs).astype(np.float32)

    def obs_to_sim_state(q_obs: np.ndarray, x: float = 0.0, y: float = 0.0):
        """(q_obs[obs_dim], x) -> (qpos[n_pos+1], qvel[obs_dim-n_pos]) for set_state().
        qpos[0] = root x (excluded from obs); qpos[1:] = obs[:n_pos].
        """
        qpos = np.concatenate([[x], q_obs[:n_pos]]).astype(np.float64)
        qvel = q_obs[n_pos:obs_dim].astype(np.float64)
        return qpos, qvel

    return TaskSpec(
        key=key,
        env_id=env_id,
        manifold=manifold,
        action_dim=action_dim,
        obs_to_q=obs_to_q,
        obs_to_z=obs_to_z,
        obs_to_sim_state=obs_to_sim_state,
        is_goal_env=False,
        reward_threshold=reward_threshold,
        task_family="MuJoCo",
    )


# ---------------------------------------------------------------------------
# RoboSuite (Lift, PickPlaceCan) — wraps RoboSuiteGoalEnv
# ---------------------------------------------------------------------------
#
# Observation layout (RoboSuiteGoalEnv, 30-dim):
#   [0:3]   eef_pos       robot0_eef_pos
#   [3:7]   eef_quat      robot0_eef_quat
#   [7:9]   gripper_qpos  robot0_gripper_qpos
#   [9:16]  joint_pos     robot0_joint_pos
#   [16:23] joint_vel     robot0_joint_vel
#   [23:26] obj_pos       task-specific object position
#   [26:30] obj_quat      task-specific object quaternion
#
# obs_to_q:  eef_pos(3)[0:3] + gripper_qpos(2)[7:9] + obj_pos(3)[23:26] = 8-dim
# obs_to_z:  flat obs(33) = state(30) + goal_pos(3) — goal_pos at [30:33]


def _robosuite_obs_to_q(obs: np.ndarray) -> np.ndarray:
    # eef_pos(3) + gripper_qpos(2) + obj_pos(3) = 8-dim
    return np.concatenate([obs[0:3], obs[7:9], obs[23:26]]).astype(np.float32)


def _robosuite_obs_to_z(obs: np.ndarray) -> np.ndarray:
    return obs.astype(np.float32)


def _make_robosuite(key: str, env_id: str) -> TaskSpec:
    """q = eef_pos(3) + gripper(2) + obj_pos(3) = 8-dim, all Euclidean."""
    return TaskSpec(
        key=key,
        env_id=env_id,
        manifold=StateManifold.euclidean(8),
        action_dim=7,    # OSC delta_pos(3) + delta_rot(3) + gripper(1)
        obs_to_q=_robosuite_obs_to_q,
        obs_to_z=_robosuite_obs_to_z,
        task_family="RoboSuite",
        is_goal_env=False,
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def _build_registry() -> Dict[str, TaskSpec]:
    specs = [
        _make_fetch("fetch_reach",          "FetchReach-v4",         has_object=False),
        _make_fetch("fetch_push",           "FetchPush-v4",          has_object=True),
        _make_fetch("fetch_slide",          "FetchSlide-v4",         has_object=True),
        _make_fetch("fetch_pick_and_place", "FetchPickAndPlace-v4",  has_object=True),

        _make_shadow_manipulate("shadow_manipulate_block", "HandManipulateBlockRotateZDense-v1"),
        _make_shadow_manipulate("shadow_manipulate_egg",   "HandManipulateEggRotateDense-v1"),
        _make_shadow_manipulate("shadow_manipulate_pen",   "HandManipulatePenRotateDense-v1"),
        make_shadow_pen_spec("kinematic"),   # shadow_manipulate_pen_kin  (45-dim SO(3))
        make_shadow_pen_spec("euclidean"),   # shadow_manipulate_pen_euc  (31-dim flat)
        _make_shadow_reach(     "shadow_reach",            "HandReach-v3"),

        _make_adroit_pen(),
        _make_adroit_door(),
        _make_adroit_hammer(),
        _make_adroit_relocate(),

        _make_franka_kitchen(),

        # --- Locomotion ---
        # obs=11,  act=3,  n_pos=5  (z + 4 joint angles)
        _make_locomotion("hopper_walk",  "Hopper-v4",      11,  3,  5,  reward_threshold=2000.0),
        # obs=17,  act=6,  n_pos=8  (torso angle + 6 joint angles)
        _make_locomotion("half_cheetah", "HalfCheetah-v4", 17,  6,  8,  reward_threshold=6000.0),
        # obs=17,  act=6,  n_pos=8  (z + torso angle + 6 joint angles)
        _make_locomotion("walker_walk",  "Walker2d-v4",    17,  6,  8,  reward_threshold=3000.0),
        # obs=27,  act=8,  n_pos=13 (z + quat(4) + 8 joint angles)
        # Ant body orientation is a quaternion → SO(3); other dims Euclidean.
        _make_ant(),

        # --- RoboSuite ---
        _make_robosuite("robosuite_lift",          "robosuite/Lift"),
        _make_robosuite("robosuite_pick_place_can", "robosuite/PickPlaceCan"),
    ]
    return {s.key: s for s in specs}


TASK_SPECS: Dict[str, TaskSpec] = _build_registry()


def get_task_spec(key: str, artifact_root: str = _DEFAULT_ARTIFACT_ROOT) -> TaskSpec:
    """Fetch a TaskSpec by key, optionally overriding the artifact root."""
    if key not in TASK_SPECS:
        raise KeyError(
            f"Unknown task key {key!r}. Available: {sorted(TASK_SPECS)}"
        )
    spec = TASK_SPECS[key]
    if artifact_root != _DEFAULT_ARTIFACT_ROOT:
        from dataclasses import replace
        spec = replace(spec, artifact_root=artifact_root)
    return spec
