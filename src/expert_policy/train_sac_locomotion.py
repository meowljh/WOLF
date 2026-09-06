"""Train SAC expert policy for MuJoCo locomotion tasks (Hopper, HalfCheetah, Walker2d, Ant).

Key differences from train_sac_her.py:
  - No HER — standard replay buffer only (flat obs, no goal relabelling)
  - Evaluation metric: mean_return (no is_success for locomotion)
  - Early stopping and best-checkpoint saving use mean_return instead of success_rate
  - Default timesteps / warmup tuned for locomotion convergence speeds

Usage:
    python -m src.expert_policy.train_sac_locomotion \\
        --task hopper_walk \\
        --total_timesteps 2_000_000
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
from src.expert_policy.sac.replay_buffer import ReplayBuffer

_LOCOMOTION_TASKS = {"hopper_walk", "half_cheetah", "walker_walk", "ant_walk"}
_EVAL_SEEDS = list(range(10))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    agent: SACAgent,
    spec,
    env,
    n_episodes: int = 10,
    render_env=None,
    gif_dir: str | None = None,
    gif_seeds: list[int] | None = None,
    step: int | None = None,
) -> float:
    """Deterministic rollout on fixed seeds.  Returns mean episode return."""
    total_return = 0.0
    render_seeds = set(gif_seeds) if gif_seeds else set()
    seed_frames: dict[int, list] = {s: [] for s in render_seeds}

    for seed in _EVAL_SEEDS[:n_episodes]:
        obs, _ = env.reset(seed=seed)
        ep_return = 0.0
        done = truncated = False
        rendering = render_env is not None and seed in render_seeds
        if rendering:
            render_env.reset(seed=seed)

        while not (done or truncated):
            action = agent.select_action(spec.flatten_obs(obs), deterministic=True)
            obs, reward, done, truncated, _ = env.step(action)
            ep_return += float(reward)
            if rendering:
                frame = render_env.render()
                if frame is not None:
                    seed_frames[seed].append(frame)
                render_env.step(action)

        total_return += ep_return

    if gif_dir and gif_seeds:
        try:
            import imageio
            os.makedirs(gif_dir, exist_ok=True)
            step_tag = f"step_{step:08d}" if step is not None else "step_final"
            for s in gif_seeds:
                frames = seed_frames.get(s, [])
                if frames:
                    imageio.mimsave(
                        os.path.join(gif_dir, f"{step_tag}_seed{s:02d}.gif"),
                        frames, fps=25,
                    )
        except ImportError:
            pass

    return total_return / n_episodes


def _open_csv(path: str):
    existed = os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.writer(f)
    if not existed:
        w.writerow(["step", "mean_return", "elapsed_s"])
    return w, f


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    spec = get_task_spec(args.task)
    if spec.key not in _LOCOMOTION_TASKS:
        raise ValueError(
            f"train_sac_locomotion is for locomotion tasks only. "
            f"Got {spec.key!r}. Use train_sac_her for GoalEnv tasks."
        )
    spec.paths.makedirs()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    env      = make_nominal_env(args.task)
    eval_env = make_nominal_env(args.task)
    render_env = make_nominal_env(args.task, render_mode="rgb_array") if args.save_gif else None

    obs, _ = env.reset(seed=args.seed)
    obs_dim    = spec.flatten_obs(obs).shape[0]
    action_dim = env.action_space.shape[0]

    print(
        f"[{spec.key}] obs_dim={obs_dim}  action_dim={action_dim}  "
        f"policy={args.policy_type}  device={device}"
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
    buffer = ReplayBuffer(
        capacity=args.buffer_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
    )

    obs, _ = env.reset()
    ep_return = 0.0
    ep_steps  = 0
    ep_count  = 0
    t_start   = time.time()

    eval_csv_path = os.path.join(spec.paths.expert_policy_dir, "eval_log.csv")
    csv_writer, csv_file = _open_csv(eval_csv_path)

    best_return    = -float("inf")
    es_best        = -float("inf")
    es_counter     = 0

    for step in range(1, args.total_timesteps + 1):
        if step <= args.warmup_steps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(spec.flatten_obs(obs), deterministic=False)

        next_obs, reward, done, truncated, _ = env.step(action)
        ep_done = done or truncated
        ep_return += float(reward)
        ep_steps  += 1

        buffer.add(
            spec.flatten_obs(obs),
            action,
            reward,
            spec.flatten_obs(next_obs),
            done,
        )
        obs = next_obs

        if ep_done:
            obs, _ = env.reset()
            ep_count += 1
            if ep_count % 50 == 0:
                print(
                    f"  step={step:>9d}  ep={ep_count:>6d}  "
                    f"return={ep_return:8.1f}  ep_len={ep_steps:3d}  "
                    f"buf={len(buffer):>8d}  elapsed={time.time()-t_start:.0f}s"
                )
            ep_return = 0.0
            ep_steps  = 0

        if step > args.warmup_steps and len(buffer) >= args.batch_size:
            for _ in range(args.gradient_steps):
                agent.update(buffer.sample(args.batch_size, device=device))

        if step % args.eval_freq == 0:
            elapsed = time.time() - t_start
            gif_dir = gif_seeds = None
            if args.save_gif and step % args.gif_save_freq == 0:
                gif_dir = os.path.join(spec.paths.expert_policy_dir, "eval_gifs")
                n_eval_seeds = min(args.eval_episodes, len(_EVAL_SEEDS))
                n = min(args.gif_n_seeds, n_eval_seeds)
                idxs = [round(i * (n_eval_seeds - 1) / max(n - 1, 1)) for i in range(n)]
                gif_seeds = [_EVAL_SEEDS[i] for i in idxs]

            mean_ret = evaluate(
                agent, spec, eval_env,
                n_episodes=args.eval_episodes,
                render_env=render_env,
                gif_dir=gif_dir,
                gif_seeds=gif_seeds,
                step=step,
            )
            print(
                f"  [EVAL] step={step:>9d}  mean_return={mean_ret:8.1f}  elapsed={elapsed:.0f}s"
            )
            csv_writer.writerow([step, f"{mean_ret:.2f}", f"{elapsed:.1f}"])
            csv_file.flush()

            if mean_ret > best_return:
                best_return = mean_ret
                best_ckpt = os.path.join(spec.paths.expert_policy_dir, "sac_best.pt")
                agent.save(best_ckpt)
                print(f"  [BEST] mean_return={mean_ret:.1f}  → {best_ckpt}")

            if args.policy_type == "gmm":
                frac = min(1.0, step / args.total_timesteps)
                tau  = args.gumbel_tau_start + (args.gumbel_tau_end - args.gumbel_tau_start) * frac
                agent.set_gumbel_tau(tau)

            if args.early_stop_patience > 0:
                if mean_ret >= es_best + args.early_stop_min_delta:
                    es_best    = mean_ret
                    es_counter = 0
                elif step >= args.early_stop_burnin_steps:
                    es_counter += 1
                if step >= args.early_stop_burnin_steps and es_counter >= args.early_stop_patience:
                    print(
                        f"  [EARLY STOP] mean_return={mean_ret:.1f}  no improvement >= "
                        f"{args.early_stop_min_delta} for {args.early_stop_patience} evals "
                        f"(best={es_best:.1f}  burnin={args.early_stop_burnin_steps}) — stopping."
                    )
                    break

        if step % args.save_freq == 0:
            ckpt = os.path.join(spec.paths.expert_policy_dir, f"sac_{step}.pt")
            agent.save(ckpt)
            print(f"  [CKPT] saved {ckpt}")

    final_ckpt = os.path.join(spec.paths.expert_policy_dir, "sac_final.pt")
    agent.save(final_ckpt)
    print(f"[{spec.key}] final checkpoint: {final_ckpt}")
    print(f"[{spec.key}] eval log: {eval_csv_path}")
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
        description="Train SAC expert policy for WOLF locomotion tasks"
    )
    parser.add_argument("--task", required=True, choices=sorted(_LOCOMOTION_TASKS))
    parser.add_argument("--policy_type", choices=["gmm", "gaussian"], default="gaussian",
                        help="Policy architecture (default: gaussian for locomotion)")
    parser.add_argument("--total_timesteps", type=int, default=2_000_000)
    parser.add_argument("--buffer_size",     type=int, default=1_000_000)
    parser.add_argument("--batch_size",      type=int, default=256)
    parser.add_argument("--warmup_steps",    type=int, default=10_000)
    parser.add_argument("--gradient_steps",  type=int, default=1)
    parser.add_argument("--eval_freq",       type=int, default=10_000)
    parser.add_argument("--eval_episodes",   type=int, default=10)
    parser.add_argument("--save_freq",       type=int, default=200_000)
    parser.add_argument("--hidden_dim",      type=int, default=256)
    parser.add_argument("--n_components",    type=int, default=4)
    parser.add_argument("--lr",              type=float, default=3e-4)
    parser.add_argument("--gamma",           type=float, default=0.99)
    parser.add_argument("--tau",             type=float, default=0.005)
    parser.add_argument("--seed",            type=int,   default=0)
    parser.add_argument("--device",          type=str,   default=None)
    parser.add_argument("--early_stop_patience",  type=int,   default=10)
    parser.add_argument("--early_stop_min_delta", type=float, default=50.0,
                        help="Minimum return improvement to count as progress (default: 50)")
    parser.add_argument("--early_stop_burnin_steps", type=int, default=0,
                        help="Steps before patience counter starts — evals before this only "
                             "update es_best but never increment the no-improvement counter. "
                             "Use e.g. 500000 for Ant to avoid early stop on warm-up noise.")
    parser.add_argument("--gumbel_tau_start", type=float, default=1.0)
    parser.add_argument("--gumbel_tau_end",   type=float, default=0.3)
    parser.add_argument("--save_gif",     action="store_true")
    parser.add_argument("--gif_save_freq", type=int, default=None)
    parser.add_argument("--gif_n_seeds",   type=int, default=3)
    parser.add_argument("--artifact_root", type=str, default=None)
    args = parser.parse_args()

    if args.gif_save_freq is None:
        args.gif_save_freq = args.save_freq
    if args.artifact_root:
        os.environ["WOLF_ARTIFACT_ROOT"] = args.artifact_root

    train(args)


if __name__ == "__main__":
    main()
