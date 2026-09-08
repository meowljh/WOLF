"""Collect diffuser training dataset from a converged SAC locomotion policy.

Locomotion-specific differences from collect_diffuser_dataset.py:
  - No goal conditioning: obs is flat ndarray (or single-key dict from RobustEnv)
  - No is_success flag: filter by cumulative reward >= spec.reward_threshold
  - spec.flatten_obs handles both dict and flat ndarray automatically
  - Episode q / z are aligned as T steps (no trim needed for goal prefix)

The reward_threshold is a soft quality filter: episodes below it are usually
degenerate (agent falls early). Default threshold comes from TaskSpec but can
be overridden per-run with --reward_threshold.

Usage:
    python -m src.data_collection.collect_locomotion_dataset \\
        --task hopper_walk \\
        --expert_checkpoint artifacts/hopper_walk/expert_policy/sac_best.pt \\
        --episodes 10000
"""

from __future__ import annotations

import argparse

import numpy as np

from src.data_collection.writer import EpisodeMetaWriter, TrajectoryWriter
from src.envs.task_specs import TaskSpec, get_task_spec
from src.expert_policy.sac.agent import SACAgent


_LOCOMOTION_TASKS = {"hopper_walk", "half_cheetah", "walker_walk", "ant_walk"}


def _z_dim(spec: TaskSpec) -> int:
    import gymnasium as gym
    env = gym.make(spec.env_id)
    obs, _ = env.reset()
    dim = spec.obs_to_z(obs).shape[0]
    env.close()
    return dim


class LowSuccessRateError(RuntimeError):
    """Raised when the abort gate triggers during collection."""
    def __init__(self, n_kept: int, n_attempted: int):
        self.n_kept = n_kept
        self.n_attempted = n_attempted
        rate = 100 * n_kept / max(n_attempted, 1)
        super().__init__(
            f"Aborting: success rate {rate:.1f}% ({n_kept}/{n_attempted}) "
            f"is below the 20% abort threshold. "
            f"Expert policy likely not converged — retrain with more steps."
        )


def collect(
    spec: TaskSpec,
    expert_checkpoint: str,
    output_h5: str,
    meta_csv: str,
    n_episodes: int,
    reward_threshold: float,
    n_success: int | None = None,
    deterministic: bool = True,
    episode_id_offset: int = 0,
    abort_min_success_rate: float = 0.20,
    abort_after_attempts: int = 500,
) -> tuple[int, int]:
    """Collect locomotion dataset.

    If n_success is given, loop until that many successful episodes are written
    (stopping early instead of running n_episodes total attempts).
    n_episodes acts as a hard upper-bound on attempts.

    Returns (n_kept, n_attempted).
    Raises LowSuccessRateError if success rate falls below abort_min_success_rate
    after abort_after_attempts attempts.
    """
    import gymnasium as gym
    env = gym.make(spec.env_id)
    z_dim = _z_dim(spec)

    spec.paths.makedirs()
    append_mode = episode_id_offset > 0
    writer = TrajectoryWriter(
        output_h5,
        z_dim=z_dim,
        q_ambient_dim=spec.q_ambient_dim,
        action_dim=spec.action_dim,
        append=append_mode,
    )
    meta = EpisodeMetaWriter(meta_csv, q_ambient_dim=spec.q_ambient_dim, append=append_mode)
    model = SACAgent.load(expert_checkpoint)

    target_success = n_success if n_success is not None else n_episodes
    max_attempts   = n_episodes

    n_kept = 0
    n_attempted = 0
    try:
        while n_kept < target_success and n_attempted < max_attempts:
            obs, info = env.reset()
            init_q = spec.obs_to_q(obs)

            try:
                init_qpos = env.unwrapped.data.qpos.copy()
                init_qvel = env.unwrapped.data.qvel.copy()
            except AttributeError:
                init_qpos = init_qvel = None

            q_buf = [init_q]
            z_buf = [spec.obs_to_z(obs)]
            a_buf = []
            r_buf = []
            done = truncated = False

            while not (done or truncated):
                action, _ = model.predict(spec.flatten_obs(obs), deterministic=deterministic)
                obs, reward, done, truncated, info = env.step(action)
                q_buf.append(spec.obs_to_q(obs))
                z_buf.append(spec.obs_to_z(obs))
                a_buf.append(np.asarray(action, dtype=np.float32))
                r_buf.append(float(reward))

            ep_return   = float(np.sum(r_buf))
            ep_id       = n_attempted + episode_id_offset
            keep        = ep_return >= reward_threshold
            n_attempted += 1

            meta.write(
                episode_id=ep_id,
                success=keep,
                episode_length=len(a_buf),
                total_reward=ep_return,
                init_q=init_q,
            )

            if keep:
                writer.append_episode(
                    q=np.stack(q_buf[:-1]),   # T × q_dim  (align with actions)
                    z=np.stack(z_buf[:-1]),   # T × z_dim
                    actions=np.stack(a_buf),  # T × action_dim
                    success=True,
                    episode_id=ep_id,
                    init_qpos=init_qpos,
                    init_qvel=init_qvel,
                )
                n_kept += 1

            if n_attempted % 100 == 0:
                rate = 100 * n_kept / n_attempted
                remaining = target_success - n_kept
                print(
                    f"[{spec.key}] attempt {n_attempted}  "
                    f"kept {n_kept}/{target_success}  "
                    f"success_rate={rate:.1f}%  "
                    f"last_return={ep_return:.1f}  "
                    f"remaining={remaining}"
                )
                # Abort gate: too many attempts with too few successes
                if n_attempted >= abort_after_attempts and rate < abort_min_success_rate * 100:
                    raise LowSuccessRateError(n_kept, n_attempted)

    finally:
        meta.close()

    env.close()
    final_rate = 100 * n_kept / max(n_attempted, 1)
    print(
        f"[{spec.key}] done: {n_kept}/{n_attempted} attempts "
        f"(success_rate={final_rate:.1f}%) -> {output_h5}"
    )
    print(f"[{spec.key}] metadata -> {meta_csv}")
    return n_kept, n_attempted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect locomotion diffuser dataset from a trained SAC policy"
    )
    parser.add_argument("--task", required=True,
                        choices=sorted(_LOCOMOTION_TASKS))
    parser.add_argument("--expert_checkpoint", required=True,
                        help="Path to sac_best.pt produced by train_sac_locomotion.py")
    parser.add_argument("--output", default=None,
                        help="Override output .h5 path (default: TaskSpec.paths.dataset_h5)")
    parser.add_argument("--episodes", type=int, default=10_000,
                        help="Max total attempts (hard upper bound)")
    parser.add_argument("--n_success", type=int, default=None,
                        help="Target number of successful episodes. "
                             "If set, collection stops as soon as this many successes are saved "
                             "(--episodes is still the attempt cap).")
    parser.add_argument("--reward_threshold", type=float, default=None,
                        help="Min cumulative reward to keep an episode. "
                             "Defaults to TaskSpec.reward_threshold.")
    parser.add_argument("--deterministic", action="store_true", default=True,
                        help="Deterministic policy (default: True for locomotion)")
    parser.add_argument("--stochastic", dest="deterministic", action="store_false",
                        help="Use stochastic policy")
    parser.add_argument("--episode_id_offset", type=int, default=0)
    parser.add_argument("--artifact_root", default=None)
    args = parser.parse_args()

    if args.artifact_root:
        import os
        os.environ["WOLF_ARTIFACT_ROOT"] = args.artifact_root

    spec = get_task_spec(args.task)
    threshold = args.reward_threshold if args.reward_threshold is not None else spec.reward_threshold
    output    = args.output or spec.paths.dataset_h5
    meta_csv  = output.replace(".h5", "_meta.csv")

    collect(
        spec,
        args.expert_checkpoint,
        output,
        meta_csv,
        n_episodes=args.episodes,
        reward_threshold=threshold,
        n_success=args.n_success,
        deterministic=args.deterministic,
        episode_id_offset=args.episode_id_offset,
    )
