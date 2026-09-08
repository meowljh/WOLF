"""Unified expert-policy trainer for all WOLF tasks.

Algorithms (--algo flag):
  sac    — SAC + HER (GoalEnv) or plain SAC (non-GoalEnv).  Default.
  ddpg   — TD3-style DDPG + HER (GoalEnv) or plain DDPG.
  tqc    — TQC (Truncated Quantile Critics) + HER or plain.
  dapg   — BC pretraining + SAC fine-tuning + demo replay (Adroit only).

Buffer:
  GoalEnv tasks  (Fetch, Shadow, Franka): HERReplayBuffer  (future strategy)
  Non-GoalEnv    (Adroit):                ReplayBuffer
  dapg only:     ReplayBuffer pre-filled with D4RL human demos

Checkpoints saved to: artifacts/<task>/expert_policy/
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time

import numpy as np
import torch

from src.envs.nominal_env import make_nominal_env
from src.envs.task_specs import TASK_SPECS, get_task_spec
from src.expert_policy.sac.agent import SACAgent
from src.expert_policy.sac.her_replay_buffer import HERReplayBuffer
from src.expert_policy.sac.replay_buffer import Episode, ReplayBuffer

_EVAL_SEEDS = list(range(20))


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def _make_agent(args: argparse.Namespace, obs_dim: int, action_dim: int):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.algo == "sac":
        return SACAgent(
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

    elif args.algo == "ddpg":
        from src.expert_policy.ddpg.agent import DDPGAgent
        return DDPGAgent(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=args.hidden_dim,
            lr_actor=args.lr,
            lr_critic=args.lr,
            gamma=args.gamma,
            tau=args.tau,
            noise_sigma=args.noise_sigma,
            noise_clip=args.noise_clip,
            policy_delay=args.policy_delay,
            device=device,
        )

    elif args.algo == "tqc":
        from src.expert_policy.tqc.agent import TQCAgent
        return TQCAgent(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=args.hidden_dim,
            n_critics=args.tqc_n_critics,
            n_quantiles=args.tqc_n_quantiles,
            top_quantiles_to_drop=args.tqc_top_quantiles_to_drop,
            lr=args.lr,
            gamma=args.gamma,
            tau=args.tau,
            device=device,
        )

    elif args.algo == "dapg":
        from src.expert_policy.dapg.agent import DAPGAgent
        return DAPGAgent(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=args.hidden_dim,
            lr=args.lr,
            gamma=args.gamma,
            tau=args.tau,
            device=device,
            task=args.task,
            bc_steps=args.bc_steps,
            bc_lr=args.bc_lr,
            bc_batch_size=args.batch_size,
        )

    else:
        raise ValueError(f"Unknown algo: {args.algo}")


# ---------------------------------------------------------------------------
# Evaluation (identical to train_sac_her.py)
# ---------------------------------------------------------------------------

def evaluate(
    agent,
    spec,
    env,
    n_episodes: int = 20,
    render_env=None,
    gif_dir: str | None = None,
    gif_seeds: list[int] | None = None,
    step: int | None = None,
) -> tuple[float, float]:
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
            print("  [GIF] imageio not installed — skipping")

    return successes / n_episodes, total_return / n_episodes


def _open_csv(path: str) -> tuple[csv.writer, object]:
    existed = os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.writer(f)
    if not existed:
        w.writerow(["step", "success_rate", "mean_return", "elapsed_s"])
    return w, f


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    spec = get_task_spec(args.task)
    spec.paths.makedirs()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # reward_type is only a valid kwarg for GoalEnv tasks (Fetch, Shadow, Franka).
    # Locomotion envs (Hopper, HalfCheetah, etc.) don't accept it.
    env_kwargs: dict = {}
    if spec.is_goal_env and args.reward_type != "sparse":
        env_kwargs["reward_type"] = args.reward_type

    env = make_nominal_env(args.task, **env_kwargs)
    eval_env = make_nominal_env(args.task, **env_kwargs)
    render_env = (
        make_nominal_env(args.task, render_mode="rgb_array", **env_kwargs)
        if args.save_gif else None
    )

    obs, _ = env.reset(seed=args.seed)
    flat_obs = spec.flatten_obs(obs)
    obs_dim = flat_obs.shape[0]
    action_dim = env.action_space.shape[0]

    print(
        f"[{spec.key}] algo={args.algo}  obs_dim={obs_dim}  action_dim={action_dim}  "
        f"is_goal_env={spec.is_goal_env}  reward={args.reward_type}  device={device}"
    )

    agent = _make_agent(args, obs_dim, action_dim)

    # DAPG: BC pretraining + demo prefill before RL starts
    if args.algo == "dapg":
        if args.bc_steps > 0:
            agent.bc_pretrain()
        # Pre-fill replay buffer: will be done after buffer is created below

    # Replay buffer
    # HER is only useful with sparse rewards: it relabels failed trajectories as successes
    # for different goals, but with dense rewards the relabeled trajectory produces
    # non-monotonic reward signals that destabilise Q-learning.
    use_her = (
        spec.is_goal_env
        and args.algo not in ("dapg",)
        and args.reward_type == "sparse"
    )
    if use_her:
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

    if args.algo == "dapg":
        agent.prefill_replay(buffer)

    # --- Training loop ---
    episode = Episode(is_goal_env=use_her)
    obs, _ = env.reset()
    ep_return = 0.0
    ep_steps = 0
    ep_count = 0
    t_start = time.time()

    eval_csv_path = os.path.join(spec.paths.expert_policy_dir, "eval_log.csv")
    csv_writer, csv_file = _open_csv(eval_csv_path)

    early_stop_best = 0.0
    early_stop_counter = 0
    best_metric = 0.0
    # For non-GoalEnv tasks (locomotion, RoboSuite) with reward_threshold set,
    # use mean_return as the primary metric instead of success_rate.
    use_return_metric = (not spec.is_goal_env) and (args.reward_threshold > 0)

    is_her = use_her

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

        episode.add(obs, action, reward, next_obs, done, info)

        if not is_her:
            buffer.add(
                spec.flatten_obs(obs),
                action,
                reward,
                spec.flatten_obs(next_obs),
                done,
            )

        obs = next_obs

        if ep_done:
            if is_her:
                buffer.add_episode(episode)
            episode = Episode(is_goal_env=is_her)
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

        # Evaluation
        if step % args.eval_freq == 0:
            elapsed = time.time() - t_start
            gif_dir_step = gif_seeds = None
            if args.save_gif and step % args.gif_save_freq == 0:
                gif_dir_step = os.path.join(spec.paths.expert_policy_dir, "eval_gifs")
                n_avail = min(args.eval_episodes, len(_EVAL_SEEDS))
                n = min(args.gif_n_seeds, n_avail)
                indices = (
                    [round(i * (n_avail - 1) / (n - 1)) for i in range(n)]
                    if n > 1 else [0]
                )
                gif_seeds = [_EVAL_SEEDS[i] for i in indices]

            sr, mean_ret = evaluate(
                agent, spec, eval_env,
                n_episodes=args.eval_episodes,
                render_env=render_env,
                gif_dir=gif_dir_step,
                gif_seeds=gif_seeds,
                step=step,
            )
            print(
                f"  [EVAL] step={step:>8d}  success_rate={sr:.3f}  "
                f"mean_return={mean_ret:.2f}  elapsed={elapsed:.0f}s"
            )
            csv_writer.writerow([step, f"{sr:.4f}", f"{mean_ret:.4f}", f"{elapsed:.1f}"])
            csv_file.flush()

            metric = mean_ret if use_return_metric else sr
            metric_name = "mean_return" if use_return_metric else "success_rate"
            if metric > best_metric:
                best_metric = metric
                best_ckpt = os.path.join(spec.paths.expert_policy_dir, "best.pt")
                agent.save(best_ckpt)
                print(f"  [BEST] {metric_name}={metric:.3f}  → saved {best_ckpt}")

            # Gumbel-Softmax annealing (SAC + GMM only)
            if args.algo == "sac" and args.policy_type == "gmm":
                frac = min(1.0, step / args.total_timesteps)
                tau = args.gumbel_tau_start + (args.gumbel_tau_end - args.gumbel_tau_start) * frac
                agent.set_gumbel_tau(tau)

            # Early stopping
            if args.early_stop_patience > 0:
                threshold_met = (
                    (mean_ret >= args.reward_threshold)
                    if use_return_metric
                    else (sr >= args.early_stop_min_success_rate)
                )
                if threshold_met:
                    if metric >= early_stop_best + args.early_stop_min_delta:
                        early_stop_best = metric
                        early_stop_counter = 0
                    else:
                        early_stop_counter += 1
                    if early_stop_counter >= args.early_stop_patience:
                        print(
                            f"  [EARLY STOP] {metric_name}={metric:.3f} — stopping "
                            f"(no improvement for {args.early_stop_patience} evals)"
                        )
                        break
                else:
                    early_stop_counter = 0

        # Periodic checkpoint
        if step % args.save_freq == 0:
            ckpt = os.path.join(spec.paths.expert_policy_dir, f"{args.algo}_{step}.pt")
            agent.save(ckpt)
            print(f"  [CKPT] saved {ckpt}")

    # Final checkpoint
    final_ckpt = spec.paths.expert_policy_checkpoint
    agent.save(final_ckpt)
    print(f"[{spec.key}] done -> {final_ckpt}")

    if args.save_gif and render_env is not None:
        gif_dir_final = os.path.join(spec.paths.expert_policy_dir, "eval_gifs")
        n_avail = min(args.eval_episodes, len(_EVAL_SEEDS))
        n = min(args.gif_n_seeds, n_avail)
        indices = (
            [round(i * (n_avail - 1) / (n - 1)) for i in range(n)]
            if n > 1 else [0]
        )
        evaluate(
            agent, spec, eval_env, n_episodes=args.eval_episodes,
            render_env=render_env, gif_dir=gif_dir_final,
            gif_seeds=[_EVAL_SEEDS[i] for i in indices], step=step,
        )

    csv_file.close()
    env.close()
    eval_env.close()
    if render_env is not None:
        render_env.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train expert policy (DDPG/TQC/DAPG/SAC) for WOLF tasks"
    )
    parser.add_argument("--task", required=True, choices=sorted(TASK_SPECS))
    parser.add_argument(
        "--algo", choices=["sac", "ddpg", "tqc", "dapg"], default="sac",
        help="RL algorithm (default: sac)"
    )

    # --- Shared hyperparams ---
    parser.add_argument("--total_timesteps", type=int, default=1_000_000)
    parser.add_argument("--buffer_size", type=int, default=1_000_000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--warmup_steps", type=int, default=1_000)
    parser.add_argument("--gradient_steps", type=int, default=1)
    parser.add_argument("--eval_freq", type=int, default=10_000)
    parser.add_argument("--eval_episodes", type=int, default=20)
    parser.add_argument("--save_freq", type=int, default=100_000)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--reward_type", choices=["sparse", "dense"], default="sparse",
        help="Reward type (default: sparse). GoalEnv + HER works best with sparse."
    )

    # --- HER ---
    parser.add_argument("--n_sampled_goals", type=int, default=4)
    parser.add_argument("--her_strategy", choices=["future", "final"], default="future")

    # --- SAC-specific ---
    parser.add_argument("--policy_type", choices=["gmm", "gaussian"], default="gaussian")
    parser.add_argument("--n_components", type=int, default=4)
    parser.add_argument("--gumbel_tau_start", type=float, default=1.0)
    parser.add_argument("--gumbel_tau_end", type=float, default=0.3)

    # --- DDPG/TD3-specific ---
    parser.add_argument("--noise_sigma", type=float, default=0.1,
                        help="Exploration noise std (DDPG/TD3, default: 0.1)")
    parser.add_argument("--noise_clip", type=float, default=0.5,
                        help="Target policy noise clip (TD3, default: 0.5)")
    parser.add_argument("--policy_delay", type=int, default=2,
                        help="Actor update delay (TD3: 2, pure DDPG: 1, default: 2)")

    # --- TQC-specific ---
    parser.add_argument("--tqc_n_critics", type=int, default=2)
    parser.add_argument("--tqc_n_quantiles", type=int, default=25)
    parser.add_argument("--tqc_top_quantiles_to_drop", type=int, default=2,
                        help="Quantiles to drop per critic (default: 2)")

    # --- DAPG-specific ---
    parser.add_argument("--bc_steps", type=int, default=50_000,
                        help="BC pretraining steps for DAPG (default: 50000; 0 = skip)")
    parser.add_argument("--bc_lr", type=float, default=1e-3,
                        help="BC pretraining learning rate (default: 1e-3)")

    # --- GIF / Logging ---
    parser.add_argument("--save_gif", action="store_true")
    parser.add_argument("--gif_save_freq", type=int, default=None)
    parser.add_argument("--gif_n_seeds", type=int, default=3)

    # --- Early stopping ---
    parser.add_argument("--early_stop_patience", type=int, default=5)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.02)
    parser.add_argument("--early_stop_min_success_rate", type=float, default=0.0)
    parser.add_argument(
        "--reward_threshold", type=float, default=0.0,
        help="For non-GoalEnv tasks: stop early when mean_return >= threshold. "
             "Set to task-specific value (e.g. 2000 for Hopper). 0 = disabled.",
    )

    parser.add_argument("--artifact_root", type=str, default=None)

    args = parser.parse_args()

    if args.gif_save_freq is None:
        args.gif_save_freq = args.save_freq

    if args.artifact_root:
        os.environ["WOLF_ARTIFACT_ROOT"] = args.artifact_root

    train(args)


if __name__ == "__main__":
    main()
