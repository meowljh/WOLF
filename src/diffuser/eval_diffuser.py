"""Evaluate a trained diffuser in the clean (unperturbed) environment.

Distinct from test_diffuser.py (disruption grid + RobustEnv).
This script uses the plain gymnasium env — no perturbation, no guidance —
to establish the baseline: "does the diffuser perform the task at all?"

Usage
-----
python -m src.diffuser.eval_diffuser --task fetch_reach --episodes 50
python -m src.diffuser.eval_diffuser --task fetch_reach --checkpoint artifacts/fetch_reach/diffuser/ddpm/best.pt --episodes 50 --save_gif
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch

from src.diffuser.train_diffuser import load_diffuser
from src.envs.task_specs import get_task_spec



def evaluate(args: argparse.Namespace) -> None:
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = args.checkpoint or os.path.join(
        "artifacts", args.task, "diffuser", args.variant, "best.pt"
    )
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    # Output directories resolved early so per-episode GIFs can be saved inline.
    ckpt_folder = os.path.basename(os.path.dirname(checkpoint))
    run_tag = f"k{args.k_exec}"
    if args.out_dir:
        out_dir = os.path.join(args.out_dir, ckpt_folder, run_tag)
    else:
        out_dir = os.path.join("artifacts", args.task, "evaluation", ckpt_folder, run_tag)
    gif_dir = os.path.join(out_dir, "gifs")
    os.makedirs(out_dir, exist_ok=True)
    if args.save_gif:
        os.makedirs(gif_dir, exist_ok=True)
        try:
            import imageio as _imageio
        except ImportError:
            print("[GIF] imageio not installed — GIF saving disabled")
            args.save_gif = False

    model, schedule, variant, norm_mean, norm_std, so3_norms, z_input_norm_mean, z_input_norm_std, prediction_type = load_diffuser(
        checkpoint, device=device, return_variant=True, return_normalizer=True
    )
    spec = get_task_spec(args.task)
    print(
        f"[eval_diffuser] task={args.task}  variant={variant}  "
        f"episodes={args.episodes}  device={device}"
    )

    if variant == "flow_matching":
        from src.correction.guided_sampler import guided_flow_sample
        from src.diffuser.training.manifold_config import get_manifold_config
        manifold_cfg = get_manifold_config(args.task)
    else:
        from src.correction.guided_sampler import guided_sample

    lie_zeros = np.zeros(spec.manifold.lie_dim, dtype=np.float32)
    env = gym.make(spec.env_id, render_mode="rgb_array" if args.save_gif else None)

    # Pre-compute z normalizer tensors once.
    z_mean_t = (
        torch.as_tensor(z_input_norm_mean, dtype=torch.float32, device=device)
        if z_input_norm_mean is not None else None
    )
    z_std_t = (
        torch.as_tensor(z_input_norm_std, dtype=torch.float32, device=device)
        if z_input_norm_std is not None else None
    )

    def _make_z(obs_dict) -> torch.Tensor:
        z_raw = torch.as_tensor(
            spec.obs_to_z(obs_dict), dtype=torch.float32, device=device
        ).unsqueeze(0)
        if z_mean_t is not None:
            return (z_raw - z_mean_t) / z_std_t
        return z_raw

    n_success = 0
    returns: list[float] = []

    model.eval()
    with torch.no_grad():
        for ep in range(args.episodes):
            obs, _ = env.reset()
            z = _make_z(obs)
            q_hat_prev = None
            done = truncated = False
            ep_reward = 0.0
            ep_frames: list = []
            success = False

            while not (done or truncated):
                if variant == "flow_matching":
                    x = guided_flow_sample(
                        model, z, lie_zeros, spec.manifold, manifold_cfg, q_hat_prev,
                        w=0.0, gamma=0.99,
                        num_steps=100,
                        num_timesteps=schedule.num_timesteps,
                        normalizer_mean=norm_mean,
                        normalizer_std=norm_std,
                        so3_normalizers=so3_norms,
                    )
                else:
                    x = guided_sample(
                        model, schedule, z,
                        lie_zeros, spec.manifold, q_hat_prev,
                        w=0.0, gamma=0.99,
                        num_inference_steps=args.ddim_steps,
                        normalizer_mean=norm_mean,
                        normalizer_std=norm_std,
                        so3_normalizers=so3_norms,
                        prediction_type=prediction_type,
                    )

                q_hat, actions = model.split(x)
                k_exec = min(args.k_exec, actions.shape[1])
                for k in range(k_exec):
                    if done or truncated:
                        break
                    if args.save_gif:
                        frame = env.render()
                        if frame is not None:
                            ep_frames.append(frame)
                    action = actions[0, k].cpu().numpy()
                    obs, reward, done, truncated, info = env.step(action)
                    ep_reward += float(reward)
                    if info.get("is_success", False):
                        success = True
                        done = True  # stop executing once goal achieved
                    z = _make_z(obs)
                q_hat_prev = q_hat[0, k_exec - 1].cpu().numpy()

            n_success += int(success)
            returns.append(ep_reward)

            if args.save_gif and ep_frames:
                label = "success" if success else "fail"
                gif_path = os.path.join(gif_dir, f"ep_{ep:03d}_{label}.gif")
                _imageio.mimsave(gif_path, ep_frames, fps=25)

            if (ep + 1) % 10 == 0 or (ep + 1) == args.episodes:
                print(
                    f"  ep {ep+1:>3}/{args.episodes}  "
                    f"running success={n_success/(ep+1):.3f}"
                )

    env.close()

    success_rate = n_success / args.episodes
    mean_return = float(np.mean(returns))
    print(f"\n[eval_diffuser] success_rate={success_rate:.3f}  mean_return={mean_return:.3f}")

    # -- save results --
    csv_path = os.path.join(out_dir, "clean_eval.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "variant", "episodes", "success_rate", "mean_return"])
        writer.writeheader()
        writer.writerow({
            "task": args.task,
            "variant": variant,
            "episodes": args.episodes,
            "success_rate": f"{success_rate:.4f}",
            "mean_return": f"{mean_return:.4f}",
        })
    print(f"Results → {csv_path}")
    if args.save_gif:
        print(f"GIFs    → {gif_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean-environment diffuser baseline eval")
    parser.add_argument("--task", required=True, help="Task key, e.g. fetch_reach")
    parser.add_argument("--variant", default="ddpm", choices=["ddpm", "flow_matching", "igso3"],
                        help="Diffuser variant — sets default checkpoint path (default: ddpm)")
    parser.add_argument("--checkpoint", default=None, help="Path to .pt checkpoint")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--ddim_steps", type=int, default=50,
                        help="DDIM inference steps (ddpm/igso3 only)")
    parser.add_argument("--save_gif", action="store_true", default=True)
    parser.add_argument("--no_gif", dest="save_gif", action="store_false")
    parser.add_argument("--k_exec", type=int, default=8,
                        help="Actions to execute per plan before replanning (default 8 = H/2 for horizon=16)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", default=None, help="Override output directory for results and GIFs")
    args = parser.parse_args()
    evaluate(args)
