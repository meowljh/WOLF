"""Trains a SAC+HER expert policy per Fetch task, in the clean environment
(WOLF README Section 4, "Collection: No Pre-Existing Expert Dataset Exists for
Fetch - Build One via SAC+HER").

This policy is NOT the deployed policy - it exists only to be rolled out afterward
(`data_collection/collect_diffuser_dataset.py`) to build the diffuser's training
dataset. Off-the-shelf, unmodified SAC+HER (Andrychowicz et al., 2017) - deliberately
the least novel step in the whole pipeline. Never touches Robust-Gymnasium.
"""

from __future__ import annotations

import argparse
import os

from stable_baselines3 import SAC
from stable_baselines3.her import HerReplayBuffer

from src.envs.nominal_env import FETCH_TASK_IDS, make_nominal_env


def train_expert(task: str, total_timesteps: int, output_dir: str) -> str:
    """Train SAC+HER to convergence on one clean Fetch task.

    Returns:
        Path to the saved SB3 checkpoint (`.zip`).
    """
    os.makedirs(output_dir, exist_ok=True)
    env = make_nominal_env(task)
    model = SAC(
        "MultiInputPolicy",
        env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        verbose=1,
    )
    model.learn(total_timesteps=total_timesteps)
    model_path = os.path.join(output_dir, f"expert_{task}")
    model.save(model_path)
    return model_path + ".zip"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, choices=list(FETCH_TASK_IDS))
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--output_dir", type=str, default="./checkpoints/expert_policy")
    args = parser.parse_args()
    train_expert(args.task, args.timesteps, args.output_dir)
