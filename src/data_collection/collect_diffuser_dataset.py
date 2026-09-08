"""Rolls out a converged SAC+HER (or equivalent) expert policy in the clean environment
and writes successful episodes as the diffuser's training dataset (README Section 4).

Filtering to successful episodes only is not optional (README Section 4, point 3):
the diffuser's predicted q is used directly as the PID reference, so training on
failed episodes risks generating plausible-looking but unsuccessful references.

Usage:
    python -m src.data_collection.collect_diffuser_dataset \\
        --task fetch_reach \\
        --expert_checkpoint <path>.zip \\
        --episodes 20000

The output path and all other task-specific details are derived from the task key
via envs/task_specs.py (TaskSpec.paths.dataset_h5).  Override with --output.
"""

from __future__ import annotations

import argparse

import numpy as np

from src.data_collection.writer import EpisodeMetaWriter, TrajectoryWriter
from src.envs.task_specs import TASK_SPECS, TaskSpec, get_task_spec


def _load_expert(checkpoint: str, algo: str = "sac"):
    """Load expert policy agent by algorithm name."""
    algo = algo.lower()
    if algo == "sac":
        from src.expert_policy.sac.agent import SACAgent
        return SACAgent.load(checkpoint)
    elif algo == "ddpg":
        from src.expert_policy.ddpg.agent import DDPGAgent
        return DDPGAgent.load(checkpoint)
    elif algo == "tqc":
        from src.expert_policy.tqc.agent import TQCAgent
        return TQCAgent.load(checkpoint)
    else:
        raise ValueError(f"Unknown algo for loading: {algo!r}. Choose sac/ddpg/tqc.")


def _z_dim(spec: TaskSpec) -> int:
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401
    env = gym.make(spec.env_id)
    obs, _ = env.reset()
    dim = spec.obs_to_z(obs).shape[0]
    env.close()
    return dim


def collect(
    spec: TaskSpec,
    expert_checkpoint: str,
    output_h5: str,
    meta_csv: str,
    n_episodes: int,
    deterministic: bool = False,
    episode_id_offset: int = 0,
    use_relative_goal: bool = False,
    algo: str = "sac",
) -> None:
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401  registers Fetch/Shadow/Adroit envs
    env = gym.make(spec.env_id)

    # Choose obs_to_z function: relative (desired-achieved) or absolute
    if use_relative_goal and spec.obs_to_z_relative is not None:
        obs_to_z_fn = spec.obs_to_z_relative
        print(f"[{spec.key}] using relative goal conditioning (desired_goal - achieved_goal)")
    else:
        obs_to_z_fn = spec.obs_to_z
        if use_relative_goal:
            print(f"[{spec.key}] --relative_goal requested but task has no obs_to_z_relative; using absolute")

    z_dim = obs_to_z_fn(env.reset()[0]).shape[0]

    spec.paths.makedirs()
    append_mode = episode_id_offset > 0
    writer = TrajectoryWriter(
        output_h5,
        z_dim=z_dim,
        q_ambient_dim=spec.q_ambient_dim,
        action_dim=spec.action_dim,
        append=append_mode,
        use_relative_goal=use_relative_goal and spec.obs_to_z_relative is not None,
    )
    meta = EpisodeMetaWriter(meta_csv, q_ambient_dim=spec.q_ambient_dim, append=append_mode)
    model = _load_expert(expert_checkpoint, algo)

    n_success = 0
    try:
        for ep in range(n_episodes):
            obs, info = env.reset()
            init_q = spec.obs_to_q(obs)

            # Capture full MuJoCo initial state for faithful visualization replay
            try:
                init_qpos = env.unwrapped.data.qpos.copy()
                init_qvel = env.unwrapped.data.qvel.copy()
            except AttributeError:
                init_qpos = init_qvel = None

            q_buf = [init_q]
            z_buf = [obs_to_z_fn(obs)]
            a_buf = []
            r_buf = []
            done = truncated = success = False
            while not (done or truncated):
                action, _ = model.predict(spec.flatten_obs(obs), deterministic=deterministic)
                obs, reward, done, truncated, info = env.step(action)
                q_buf.append(spec.obs_to_q(obs))
                z_buf.append(obs_to_z_fn(obs))
                a_buf.append(np.asarray(action, dtype=np.float32))
                r_buf.append(float(reward))
                if info.get("is_success", False):
                    success = True
                    break  # stop at first success — exclude post-goal wandering

            # Fetch minimum-length filter: reject episodes shorter than the diffuser
            # horizon H=8 — they cannot contribute any training windows.
            # Also guards against lucky spawns (object coincidentally near goal).
            if success and spec.key in ("fetch_push", "fetch_pick_and_place", "fetch_slide"):
                MIN_STEPS = 8
                if len(a_buf) < MIN_STEPS:
                    success = False

            ep_id = ep + episode_id_offset

            meta.write(
                episode_id=ep_id,
                success=success,
                episode_length=len(a_buf),
                total_reward=float(np.sum(r_buf)),
                init_q=init_q,
            )

            if success:
                writer.append_episode(
                    q=np.stack(q_buf[:-1]),    # align with actions (T steps, not T+1 states)
                    z=np.stack(z_buf[:-1]),
                    actions=np.stack(a_buf),
                    success=True,
                    episode_id=ep_id,
                    init_qpos=init_qpos,
                    init_qvel=init_qvel,
                )
                n_success += 1

            if (ep + 1) % 100 == 0:
                print(f"[{spec.key}] {ep + 1}/{n_episodes} episodes, "
                      f"{n_success} successful ({100*n_success/(ep+1):.1f}%)")
    finally:
        meta.close()

    env.close()
    print(f"[{spec.key}] done: {n_success}/{n_episodes} successful episodes -> {output_h5}")
    print(f"[{spec.key}] metadata -> {meta_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sorted(TASK_SPECS),
                        help="Task key (e.g. fetch_reach, shadow_manipulate_block)")
    parser.add_argument("--expert_checkpoint", required=True)
    parser.add_argument("--output", default=None,
                        help="Override output .h5 path (default: TaskSpec.paths.dataset_h5)")
    parser.add_argument("--episodes", type=int, default=20_000)
    parser.add_argument("--deterministic", action="store_true",
                        help="Use deterministic policy (default: stochastic for multi-modal coverage)")
    parser.add_argument("--episode_id_offset", type=int, default=0,
                        help="Add this offset to episode IDs (use when appending to an existing dataset)")
    parser.add_argument("--relative_goal", action="store_true", default=False,
                        help="Store goal as (desired_goal - achieved_goal) in z instead of absolute desired_goal. "
                             "Correlated obs/goal noise cancels in delta representation. "
                             "GoalEnv tasks only; ignored for locomotion/Adroit.")
    parser.add_argument("--artifact_root", default=None,
                        help="Override artifact root directory")
    parser.add_argument(
        "--algo", choices=["sac", "ddpg", "tqc"], default="sac",
        help="Expert policy algorithm used to produce the checkpoint (default: sac)"
    )
    args = parser.parse_args()

    spec = get_task_spec(args.task, **({} if args.artifact_root is None
                                       else {"artifact_root": args.artifact_root}))
    output = args.output or spec.paths.dataset_h5
    meta_csv = output.replace(".h5", "_meta.csv")
    collect(spec, args.expert_checkpoint, output, meta_csv, args.episodes,
            deterministic=args.deterministic,
            episode_id_offset=args.episode_id_offset,
            use_relative_goal=args.relative_goal,
            algo=args.algo)
