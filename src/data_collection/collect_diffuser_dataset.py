"""Rolls out a converged SAC+HER expert policy in the clean Fetch environment and
writes successful episodes as the diffuser's training dataset (WOLF README Section 4).

Filtering to successful episodes only is not optional - see the README section this
docstring is named after ("Collection: No Pre-Existing Expert Dataset Exists for
Fetch - Build One via SAC+HER", point 3): the diffuser's predicted state $\\hat q$
is used directly as the PID reference (Section 3.2), so training on failed episodes
risks generating plausible-looking but unsuccessful references.
"""

from __future__ import annotations

import argparse

import numpy as np
from stable_baselines3 import SAC

from src.data_collection.writer import TrajectoryWriter
from src.envs.nominal_env import FETCH_TASK_IDS, has_object_for, make_nominal_env


def obs_to_q(obs: dict, has_object: bool) -> np.ndarray:
    """Extracts q = (grip_pos, gripper_state) from a Fetch observation dict.

    `generate_mujoco_observations` in
    `Gymnasium-Robotics/gymnasium_robotics/envs/fetch/fetch_env.py` concatenates
    (grip_pos, object_pos, object_rel_pos, gripper_state, object_rot, ...). When
    `has_object` is True, object_pos/object_rel_pos (3 each) sit *between* grip_pos
    and gripper_state, so gripper_state is at [9:11], not [3:5] - verified against
    the actual observation dims (10 for FetchReach, 25 for Push/Slide/PickAndPlace).
    """
    o = obs["observation"]
    grip_pos = o[0:3]
    gripper_state = o[9:11] if has_object else o[3:5]
    return np.asarray(np.concatenate([grip_pos, gripper_state]), dtype=np.float32)


def obs_to_z(obs: dict) -> np.ndarray:
    """Builds the adaLN conditioning vector z_t - must exactly match
    `correction/controller.py::TestTimeController._encode`, since the diffuser is
    trained on this and queried with that at test time."""
    return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)


def z_dim_for(task: str) -> int:
    env = make_nominal_env(task)
    obs, _ = env.reset()
    dim = obs_to_z(obs).shape[0]
    env.close()
    return dim


def collect(task: str, expert_checkpoint: str, output_h5: str, n_episodes: int) -> None:
    env = make_nominal_env(task)
    has_object = has_object_for(task)
    model = SAC.load(expert_checkpoint)
    writer = TrajectoryWriter(output_h5, z_dim=obs_to_z(env.observation_space.sample()).shape[0])

    n_success = 0
    for ep in range(n_episodes):
        obs, info = env.reset()
        q_buf, z_buf, a_buf = [obs_to_q(obs, has_object)], [obs_to_z(obs)], []
        done = truncated = False
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            q_buf.append(obs_to_q(obs, has_object))
            z_buf.append(obs_to_z(obs))
            a_buf.append(np.asarray(action, dtype=np.float32))

        success = bool(info.get("is_success", False))
        if success:
            writer.append_episode(
                q=np.stack(q_buf[:-1]),  # align with actions (T steps, not T+1 states)
                z=np.stack(z_buf[:-1]),
                actions=np.stack(a_buf),
                success=True,
                episode_id=ep,
            )
            n_success += 1

        if (ep + 1) % 100 == 0:
            print(f"[{task}] {ep + 1}/{n_episodes} episodes, {n_success} successful so far")

    env.close()
    print(f"[{task}] done: {n_success}/{n_episodes} successful episodes written to {output_h5}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, choices=list(FETCH_TASK_IDS))
    parser.add_argument("--expert_checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=20_000)
    args = parser.parse_args()
    output = args.output or f"./datasets/diffuser_{args.task}.h5"
    collect(args.task, args.expert_checkpoint, output, args.episodes)
