"""Train SAC (+HER for GoalEnv tasks) expert policy for all 13 WOLF tasks.

Policy type:
  gmm      (default)  K-component Gaussian Mixture — better for multi-modal trajectories
  gaussian             Standard diagonal Gaussian — faster, simpler

Buffer type:
  GoalEnv  tasks (Fetch ×4, Shadow Hand ×4, Franka Kitchen): SAC + HER (future strategy)
  Non-Goal tasks (Adroit ×4):                                 SAC, plain replay buffer

Checkpoint saved to: artifacts/<task_key>/expert_policy/sac_her_final.pt
Intermediate saves:  artifacts/<task_key>/expert_policy/sac_<step>.pt

Usage:
    python -m src.expert_policy.train_sac_her \\
        --task fetch_reach \\
        --policy_type gmm \\
        --total_timesteps 500000
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time

import numpy as np
import torch

from src.envs.nominal_env import make_nominal_env  # perturb가 전혀 없는 디폴트 gymnasium-robotics 환경을 사용함.
from src.envs.task_specs import TASK_SPECS, get_task_spec
from src.expert_policy.sac.agent import SACAgent
from src.expert_policy.sac.her_replay_buffer import HERReplayBuffer
from src.expert_policy.sac.replay_buffer import Episode, ReplayBuffer

# Fixed seeds for all evaluation runs — same initial conditions at every checkpoint.
# This makes success_rate / mean_return curves directly comparable across checkpoints.
_EVAL_SEEDS = list(range(20))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    agent: SACAgent,
    spec,
    env,
    n_episodes: int = 20,
    render_env=None,
    gif_dir: str | None = None,
    gif_seeds: list[int] | None = None,
    step: int | None = None,
) -> tuple[float, float]:
    """Deterministic rollout on fixed seeds.

    Returns:
        (success_rate, mean_episode_return)
    render_env: separate env created with render_mode='rgb_array'.
    gif_dir:    directory to write GIFs into (one file per seed in gif_seeds).
    gif_seeds:  subset of eval seeds to render; None = no GIFs saved.
    step:       current training step, used in GIF filenames.
    """
    successes = 0
    total_return = 0.0

    render_seeds = set(gif_seeds) if gif_seeds else set()
    seed_frames: dict[int, list] = {s: [] for s in render_seeds}

    seeds = _EVAL_SEEDS[:n_episodes]
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        ep_return = 0.0
        done = truncated = False
        rendering = render_env is not None and seed in render_seeds

        if rendering:
            render_env.reset(seed=seed)

        while not (done or truncated):
            action = agent.select_action(spec.flatten_obs(obs), deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_return += float(reward)

            if rendering:
                frame = render_env.render()
                if frame is not None:
                    seed_frames[seed].append(frame)
                render_env.step(action)

        if info.get("is_success", False):
            successes += 1
        total_return += ep_return

    if gif_dir and gif_seeds:
        try:
            import imageio
            os.makedirs(gif_dir, exist_ok=True)
            step_tag = f"step_{step:08d}" if step is not None else "step_final"
            for s in gif_seeds:
                frames = seed_frames.get(s, [])
                if frames:
                    path = os.path.join(gif_dir, f"{step_tag}_seed{s:02d}.gif")
                    imageio.mimsave(path, frames, fps=25)
        except ImportError:
            print("  [GIF] imageio not installed — skipping (pip install imageio)")

    return successes / n_episodes, total_return / n_episodes


def _open_csv(path: str) -> csv.writer:
    existed = os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.writer(f)
    if not existed:
        w.writerow(["step", "success_rate", "mean_return", "elapsed_s"])
    return w, f


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    # --- Setup ---
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    spec = get_task_spec(args.task)
    spec.paths.makedirs()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    env_kwargs: dict = {}
    if args.reward_type != "sparse":
        env_kwargs["reward_type"] = args.reward_type

    env = make_nominal_env(args.task, **env_kwargs)
    eval_env = make_nominal_env(args.task, **env_kwargs)
    render_env = make_nominal_env(args.task, render_mode="rgb_array", **env_kwargs) if args.save_gif else None

    # Probe obs/action dims
    obs, _ = env.reset(seed=args.seed)
    flat_obs = spec.flatten_obs(obs)
    obs_dim = flat_obs.shape[0]
    action_dim = env.action_space.shape[0]

    print(
        f"[{spec.key}] obs_dim={obs_dim}  action_dim={action_dim}  "
        f"is_goal_env={spec.is_goal_env}  policy={args.policy_type}  device={device}"
    )

    agent = SACAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        policy_type=args.policy_type,
        hidden_dim=args.hidden_dim,
        n_components=args.n_components,
        lr=args.lr,
        gamma=args.gamma,
        tau=args.tau,
        device=device,
    )

    # Replay buffer
    if spec.is_goal_env:
        goal_dim = obs["desired_goal"].shape[0]
        base_dim = obs["observation"].shape[0]
        buffer: ReplayBuffer | HERReplayBuffer = HERReplayBuffer(
            capacity=args.buffer_size,
            obs_base_dim=base_dim,
            goal_dim=goal_dim,
            action_dim=action_dim,
            env=env,
            n_sampled_goals=args.n_sampled_goals,
            strategy=args.her_strategy,
        )
    else:
        buffer = ReplayBuffer(
            capacity=args.buffer_size,
            obs_dim=obs_dim,
            action_dim=action_dim,
        )

    # --- Training loop ---
    episode = Episode(is_goal_env=spec.is_goal_env)
    obs, _ = env.reset()
    ep_return = 0.0
    ep_steps = 0
    ep_count = 0
    t_start = time.time()

    eval_csv_path = os.path.join(spec.paths.expert_policy_dir, "eval_log.csv")
    csv_writer, csv_file = _open_csv(eval_csv_path)

    early_stop_best = 0.0   # best success_rate seen so far
    early_stop_counter = 0  # evals without improvement >= min_delta
    best_sr = 0.0           # overall best success_rate (for sac_best.pt)

    for step in range(1, args.total_timesteps + 1):
        # Action selection
        if step <= args.warmup_steps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(spec.flatten_obs(obs), deterministic=False)

        next_obs, reward, done, truncated, info = env.step(action)
        ep_done = done or truncated
        ep_return += float(reward)
        ep_steps += 1

        # Store transition
        # For Q-learning: done=True only on genuine termination (not time-limit truncation)
        episode.add(obs, action, reward, next_obs, done, info)

        if not spec.is_goal_env:
            buffer.add(                                  # type: ignore[union-attr]
                spec.flatten_obs(obs),
                action,
                reward,
                spec.flatten_obs(next_obs),
                done,
            )

        obs = next_obs

        if ep_done:
            if spec.is_goal_env:
                buffer.add_episode(episode)              # type: ignore[union-attr]
            episode = Episode(is_goal_env=spec.is_goal_env)
            obs, _ = env.reset()
            ep_count += 1
            if ep_count % 50 == 0:
                elapsed = time.time() - t_start
                print(
                    f"  step={step:>8d}  ep={ep_count:>6d}  "
                    f"return={ep_return:.2f}  ep_len={ep_steps}  "
                    f"buf={len(buffer):>8d}  elapsed={elapsed:.0f}s"
                )
            ep_return = 0.0
            ep_steps = 0

        # Gradient step(s)
        if step > args.warmup_steps and len(buffer) >= args.batch_size:
            for _ in range(args.gradient_steps):
                batch = buffer.sample(args.batch_size, device=device)
                agent.update(batch)

        # Periodic evaluation (fixed seeds → curves are directly comparable)
        if step % args.eval_freq == 0:
            elapsed = time.time() - t_start
            gif_dir = gif_seeds = None
            if args.save_gif and step % args.gif_save_freq == 0:
                gif_dir = os.path.join(spec.paths.expert_policy_dir, "eval_gifs")
                # Pick evenly-spaced seeds: first / middle / last (up to gif_n_seeds)
                n = min(args.gif_n_seeds, args.eval_episodes)
                indices = [round(i * (args.eval_episodes - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
                gif_seeds = [_EVAL_SEEDS[i] for i in indices]
            sr, mean_ret = evaluate(
                agent, spec, eval_env,
                n_episodes=args.eval_episodes,
                render_env=render_env,
                gif_dir=gif_dir,
                gif_seeds=gif_seeds,
                step=step,
            )
            print(
                f"  [EVAL] step={step:>8d}  success_rate={sr:.3f}  "
                f"mean_return={mean_ret:.2f}  elapsed={elapsed:.0f}s"
            )
            csv_writer.writerow([step, f"{sr:.4f}", f"{mean_ret:.4f}", f"{elapsed:.1f}"])
            csv_file.flush()

            # Best-checkpoint: overwrite sac_best.pt whenever success_rate improves.
            if sr > best_sr:
                best_sr = sr
                best_ckpt = os.path.join(spec.paths.expert_policy_dir, "sac_best.pt")
                agent.save(best_ckpt)
                print(f"  [BEST] success_rate={sr:.3f}  → saved {best_ckpt}")

            # Gumbel-Softmax temperature annealing (no-op for Gaussian policy).
            if args.policy_type == "gmm":
                frac = min(1.0, step / args.total_timesteps)
                tau = args.gumbel_tau_start + (args.gumbel_tau_end - args.gumbel_tau_start) * frac
                agent.set_gumbel_tau(tau)

            # Early stopping: triggers only when BOTH conditions hold:
            #   1. success_rate >= early_stop_min_success_rate  (policy is good enough)
            #   2. no improvement >= min_delta for `patience` consecutive evals
            # When below the floor, counter is reset — policy is still learning.
            if args.early_stop_patience > 0:
                if sr >= args.early_stop_min_success_rate:
                    if sr >= early_stop_best + args.early_stop_min_delta:
                        early_stop_best = sr
                        early_stop_counter = 0
                    else:
                        early_stop_counter += 1
                    if early_stop_counter >= args.early_stop_patience:
                        print(
                            f"  [EARLY STOP] success_rate={sr:.3f} >= floor={args.early_stop_min_success_rate}, "
                            f"no improvement >= {args.early_stop_min_delta} "
                            f"for {args.early_stop_patience} evals "
                            f"(best={early_stop_best:.3f}) — stopping."
                        )
                        break
                else:
                    early_stop_counter = 0  # below floor — still learning, reset counter

        # Periodic checkpoint
        if step % args.save_freq == 0:
            ckpt = os.path.join(spec.paths.expert_policy_dir, f"sac_{step}.pt")
            agent.save(ckpt)
            print(f"  [CKPT] saved {ckpt}")

    # Final checkpoint + final GIF (always saved regardless of gif_save_freq)
    agent.save(spec.paths.expert_policy_checkpoint)
    print(f"[{spec.key}] done — final checkpoint: {spec.paths.expert_policy_checkpoint}")
    print(f"[{spec.key}] eval log: {eval_csv_path}")

    if args.save_gif and render_env is not None:
        gif_dir = os.path.join(spec.paths.expert_policy_dir, "eval_gifs")
        n = min(args.gif_n_seeds, args.eval_episodes)
        indices = [round(i * (args.eval_episodes - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
        gif_seeds = [_EVAL_SEEDS[i] for i in indices]
        evaluate(
            agent, spec, eval_env,
            n_episodes=args.eval_episodes,
            render_env=render_env,
            gif_dir=gif_dir,
            gif_seeds=gif_seeds,
            step=step,
        )
        print(f"[{spec.key}] final GIFs saved → {gif_dir}/")

    csv_file.close()
    env.close()
    eval_env.close()
    if render_env is not None:
        render_env.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAC(+HER) expert policy for WOLF tasks")
    parser.add_argument("--task", required=True, choices=sorted(TASK_SPECS),
                        help="Task key, e.g. fetch_reach, shadow_manipulate_block")
    parser.add_argument("--policy_type", choices=["gmm", "gaussian"], default="gmm",
                        help="Policy architecture (default: gmm)")
    parser.add_argument("--total_timesteps", type=int, default=1_000_000)
    parser.add_argument("--buffer_size", type=int, default=1_000_000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--warmup_steps", type=int, default=1_000,
                        help="Random action steps before training begins")
    parser.add_argument("--gradient_steps", type=int, default=1,
                        help="Gradient steps per env step")
    parser.add_argument("--eval_freq", type=int, default=10_000)
    parser.add_argument("--eval_episodes", type=int, default=20)
    parser.add_argument("--save_freq", type=int, default=100_000)
    # HER
    parser.add_argument("--n_sampled_goals", type=int, default=4)
    parser.add_argument("--her_strategy", choices=["future", "final"], default="future")
    # Network
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--n_components", type=int, default=4,
                        help="GMM components (only used when policy_type=gmm)")
    # Optimizer / SAC
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    # Misc
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None,
                        help="cuda / cpu (auto-detected if not set)")
    parser.add_argument("--early_stop_patience", type=int, default=5,
                        help="Stop when success_rate has not improved by min_delta for this many "
                             "consecutive evals. 0 = disabled. (default: 5)")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.02,
                        help="Minimum improvement in success_rate to count as progress (default: 0.02)")
    parser.add_argument("--early_stop_min_success_rate", type=float, default=0.0,
                        help="Early stopping only activates when success_rate >= this floor. "
                             "Prevents stopping while policy is still learning from a bad plateau. "
                             "(default: 0.0 = no floor)")
    parser.add_argument("--reward_type", choices=["sparse", "dense"], default="sparse",
                        help="Reward type passed to gym.make (default: sparse). "
                             "Use 'dense' for hard-to-explore tasks like FetchSlide.")
    parser.add_argument("--gumbel_tau_start", type=float, default=1.0,
                        help="Initial Gumbel-Softmax temperature for GMMPolicy (default: 1.0)")
    parser.add_argument("--gumbel_tau_end", type=float, default=0.3,
                        help="Final Gumbel-Softmax temperature after annealing (default: 0.3)")
    parser.add_argument("--save_gif", action="store_true",
                        help="Save eval GIFs (requires imageio)")
    parser.add_argument("--gif_save_freq", type=int, default=None,
                        help="How often (steps) to save GIFs; defaults to save_freq if not set")
    parser.add_argument("--gif_n_seeds", type=int, default=3,
                        help="Number of seeds to render per GIF checkpoint (evenly spaced, default: 3)")
    parser.add_argument("--artifact_root", type=str, default=None)
    args = parser.parse_args()

    # gif_save_freq defaults to save_freq (checkpoint interval)
    if args.gif_save_freq is None:
        args.gif_save_freq = args.save_freq

    # Allow artifact_root override (e.g. for cluster runs)
    if args.artifact_root:
        os.environ["WOLF_ARTIFACT_ROOT"] = args.artifact_root

    train(args)


if __name__ == "__main__":
    main()
