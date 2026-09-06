"""Plain gymnasium.Env wrapper for RoboSuite manipulation tasks.

Uses robosuite's native staged dense reward (reward_shaping=True) directly.
No GoalEnv interface — plain SAC training without HER.

Observation layout — 33-dim flat array:
  [0:3]   eef_pos          robot0_eef_pos
  [3:7]   eef_quat         robot0_eef_quat
  [7:9]   gripper_qpos     robot0_gripper_qpos
  [9:16]  joint_pos        robot0_joint_pos
  [16:23] joint_vel        robot0_joint_vel
  [23:26] obj_pos          task-specific object position
  [26:30] obj_quat         task-specific object quaternion
  [30:33] goal_pos         target object position (sampled at reset)

Goal sampling per task:
  Lift        — cube_initial_pos + Uniform(0.15, 0.30) upward (z only)
  PickPlace*  — random bin from fixed bin layout

TaskSpec integration:
  obs_to_q  →  eef_pos(3)[0:3] + gripper_qpos(2)[7:9] + obj_pos(3)[23:26] = 8-dim
  obs_to_z  →  full 33-dim obs (goal_pos included, diffuser is goal-conditioned)
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# -----------------------------------------------------------------
# Per-task object observation keys (robosuite obs dict keys)
# -----------------------------------------------------------------
_OBJ_KEYS: dict[str, tuple[str, str]] = {
    "Lift":          ("cube_pos",  "cube_quat"),
    "PickPlaceCan":  ("Can_pos",   "Can_quat"),
    "PickPlaceMilk": ("Milk_pos",  "Milk_quat"),
    "PickPlaceBread":("Bread_pos", "Bread_quat"),
    "Stack":         ("cubeB_pos", "cubeB_quat"),
}

# Target bin positions for PickPlace tasks (x, y, z in world frame)
_PICK_PLACE_BINS = np.array([
    [-0.10,  0.25, 0.82],
    [ 0.10,  0.25, 0.82],
    [-0.10,  0.45, 0.82],
    [ 0.10,  0.45, 0.82],
], dtype=np.float32)

# Height range above initial object z for Lift-type goal sampling
_LIFT_DELTA_Z = (0.15, 0.30)

STATE_DIM = 30   # robot + object state
GOAL_DIM  = 3    # target object position
OBS_DIM   = STATE_DIM + GOAL_DIM  # 33


class RoboSuiteEnv(gym.Env):
    """Gymnasium wrapper around a robosuite task using native dense reward.

    Appends goal_pos (3-dim) to the 30-dim state obs so the diffuser is
    goal-conditioned, matching the implicit goal encoding in Adroit tasks.

    robosuite step() returns 4 values (obs, reward, done, info);
    this wrapper converts to the 5-value gymnasium convention
    (obs, reward, terminated, truncated, info).
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        task_name: str = "Lift",
        robots: str = "Panda",
        max_episode_steps: int = 500,
        render_mode: str | None = None,
        control_freq: int = 20,
        **_ignored,
    ):
        super().__init__()
        if task_name not in _OBJ_KEYS:
            raise ValueError(
                f"Unknown robosuite task: {task_name!r}. Supported: {sorted(_OBJ_KEYS)}"
            )

        self.task_name = task_name
        self.robots = robots
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        self._obj_pos_key, self._obj_quat_key = _OBJ_KEYS[task_name]

        has_offscreen = render_mode == "rgb_array"
        import robosuite as suite
        self._rs_env = suite.make(
            env_name=task_name,
            robots=robots,
            has_renderer=False,
            has_offscreen_renderer=has_offscreen,
            use_camera_obs=has_offscreen,
            camera_names="agentview" if has_offscreen else None,
            camera_heights=128,
            camera_widths=128,
            use_object_obs=True,
            reward_shaping=True,
            horizon=max_episode_steps,
            control_freq=control_freq,
        )
        self._has_offscreen = has_offscreen
        self._step_count = 0
        self._goal_pos: np.ndarray = np.zeros(GOAL_DIM, dtype=np.float32)
        self.np_random = np.random.default_rng()

        low, high = self._rs_env.action_spec
        self.action_space = spaces.Box(
            low.astype(np.float32), high.astype(np.float32), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (OBS_DIM,), dtype=np.float32
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_state(self, rs_obs: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return (state[30], obj_pos[3])."""
        state = np.concatenate([
            rs_obs["robot0_eef_pos"],        # [0:3]
            rs_obs["robot0_eef_quat"],       # [3:7]
            rs_obs["robot0_gripper_qpos"],   # [7:9]
            rs_obs["robot0_joint_pos"],      # [9:16]
            rs_obs["robot0_joint_vel"],      # [16:23]
            rs_obs[self._obj_pos_key],       # [23:26]
            rs_obs[self._obj_quat_key],      # [26:30]
        ], dtype=np.float32)
        obj_pos = rs_obs[self._obj_pos_key].astype(np.float32)
        return state, obj_pos

    def _make_obs(self, state: np.ndarray) -> np.ndarray:
        """Concatenate state + goal_pos → 33-dim observation."""
        return np.concatenate([state, self._goal_pos], dtype=np.float32)

    def _sample_goal(self, obj_pos: np.ndarray) -> np.ndarray:
        """Sample a task-appropriate goal position at episode start."""
        if self.task_name == "Lift":
            delta_z = float(self.np_random.uniform(*_LIFT_DELTA_Z))
            goal = obj_pos.copy()
            goal[2] += delta_z
            return goal

        if self.task_name.startswith("PickPlace"):
            idx = int(self.np_random.integers(0, len(_PICK_PLACE_BINS)))
            return _PICK_PLACE_BINS[idx].copy()

        # Fallback
        goal = obj_pos.copy()
        goal[2] += 0.20
        return goal

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
            np.random.seed(seed)

        rs_obs = self._rs_env.reset()
        self._step_count = 0
        state, obj_pos = self._extract_state(rs_obs)
        self._goal_pos = self._sample_goal(obj_pos)
        return self._make_obs(state), {}

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        rs_obs, reward, done, info = self._rs_env.step(action)
        self._step_count += 1

        state, _ = self._extract_state(rs_obs)
        obs = self._make_obs(state)
        is_success = bool(self._rs_env._check_success())
        truncated  = self._step_count >= self.max_episode_steps
        terminated = is_success
        info["is_success"] = is_success
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if not self._has_offscreen:
            return None
        try:
            return self._rs_env.render()
        except Exception:
            return None

    def close(self):
        self._rs_env.close()
