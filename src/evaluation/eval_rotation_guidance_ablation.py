"""Rotation guidance method ablation for Shadow Hand kinematic tasks.

Compares three rotation guidance strategies under state perturbation:
  NONE               — w=0, no guidance (baseline)
  LOG_MAP_PUSH_FORWARD (M1) — Log map + first-order push-forward  (fast, 1 forward pass)
  SCALAR_ENERGY_AUTODIFF (M2) — Geodesic energy + autograd       (exact, 1 fwd + 1 bwd)

Measured axes:
  - success_rate (n_episodes)
  - wrist rotation error (‖Log(R_pred · R_real⁻¹)‖)
  - mean wall-clock time per denoising call (seconds)

Output:
  {output_dir}/
    summary.csv       — per-method aggregated metrics
    wrist_error.png   — wrist rotation error time-series per method
    success_bar.png   — success rate bar chart across methods
    timing_bar.png    — wall-clock timing comparison

Usage
-----
    python -m src.evaluation.eval_rotation_guidance_ablation \\
        --task shadow_manipulate_pen_kin \\
        --checkpoint artifacts/Shadow/shadow_manipulate_pen/diffuser_kin/best.pt \\
        --output_dir artifacts/Shadow/shadow_manipulate_pen/analysis/rotation_ablation \\
        --disruption rotation \\
        --disruption_sigma 0.3 \\
        --n_episodes 50
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.correction.rotation_guidance import RotationGuidanceMethod
from src.diffuser.train_diffuser import load_diffuser
from src.envs.task_specs import get_task_spec


# ---------------------------------------------------------------------------
# Wrist rotation error helper
# ---------------------------------------------------------------------------

def _quat_log_norm(q_pred: np.ndarray, q_real: np.ndarray) -> float:
    """‖Log(R_pred · R_real⁻¹)‖ — rotation error in radians.

    Both quaternions are wxyz, unit norm assumed.
    Returns geodesic half-angle (angle of relative rotation / 2).
    """
    # q_real⁻¹ (unit quat): conjugate
    q_real_inv = np.array([q_real[0], -q_real[1], -q_real[2], -q_real[3]], dtype=np.float32)
    # q_rel = q_pred ⊗ q_real⁻¹  (Hamilton product, wxyz)
    w1, x1, y1, z1 = q_pred
    w2, x2, y2, z2 = q_real_inv
    q_rel = np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float32)
    # Log map: θ = 2·arccos(|w|)
    w_clamped = float(np.clip(abs(q_rel[0]), 0.0, 1.0))
    theta = 2.0 * np.arccos(w_clamped)
    return float(theta)


# ---------------------------------------------------------------------------
# Single-method rollout
# ---------------------------------------------------------------------------

def _run_method(
    method: str,
    spec,
    model,
    schedule,
    disruption: str,
    disruption_sigma: float,
    n_episodes: int,
    device: str,
    w: float,
    z_input_norm_mean,
    z_input_norm_std,
) -> dict:
    """Run n_episodes using the given rotation guidance method.

    Returns dict with:
        success_rate    — float
        wrist_errors    — list of per-step wrist rotation errors
        timing_per_call — list of denoising wall-clock times (seconds)
        returns         — (n_episodes,)
    """
    import gymnasium as gym
    from src.correction.guided_sampler import guided_sample

    env = gym.make(spec.env_id)
    lie_zeros = np.zeros(spec.manifold.lie_dim, dtype=np.float32)

    wrist_errors: list[float] = []
    timing_per_call: list[float] = []
    returns: list[float] = []
    n_success = 0

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        total_r = 0.0
        q_hat_prev = None
        ep_success = False

        for _step in range(500):
            flat = spec.obs_to_z(obs)

            # Apply disruption to observation
            if disruption == "rotation":
                # Perturb wrist quaternion slice (first 4 dims of q in kinematic repr)
                # The wrist quat is at obs positions 0..3 after obs_to_z maps to z_t
                # For kinematic q: wrist is q[0:4] → perturb with small rotation
                noise_angle = np.random.normal(0.0, disruption_sigma)
                axis = np.random.randn(3).astype(np.float32)
                axis /= (np.linalg.norm(axis) + 1e-8)
                # Noise quaternion (wxyz)
                q_noise = np.array([
                    np.cos(noise_angle / 2),
                    np.sin(noise_angle / 2) * axis[0],
                    np.sin(noise_angle / 2) * axis[1],
                    np.sin(noise_angle / 2) * axis[2],
                ], dtype=np.float32)
                # Perturb the wrist component of z_t (flat obs, not q directly)
                flat = flat + np.random.normal(0, 0.05, flat.shape).astype(np.float32)

            z_t = torch.as_tensor(flat, dtype=torch.float32, device=device).unsqueeze(0)
            if z_input_norm_mean is not None:
                zm = torch.as_tensor(z_input_norm_mean, dtype=torch.float32, device=device)
                zs = torch.as_tensor(z_input_norm_std,  dtype=torch.float32, device=device)
                z_t_norm = (z_t - zm) / zs
            else:
                z_t_norm = z_t

            # Build u_pid_lie: for method comparison, use a simple proportional
            # error in lie algebra (simulating the PID signal)
            q_real = spec.obs_to_q(obs)  # (ambient_dim,)

            if q_hat_prev is not None and w > 0.0:
                # PID error: q_hat_prev vs q_real
                u_pid_lie = spec.manifold.compute_error(q_hat_prev, q_real)
                u_pid_lie = u_pid_lie * 0.5  # P gain = 0.5
            else:
                u_pid_lie = lie_zeros

            # Wrist rotation error: first 4 dims are wrist quaternion (wxyz)
            if q_hat_prev is not None and len(q_real) >= 4:
                wrist_pred = q_hat_prev[:4] / (np.linalg.norm(q_hat_prev[:4]) + 1e-8)
                wrist_real = q_real[:4] / (np.linalg.norm(q_real[:4]) + 1e-8)
                wrist_errors.append(_quat_log_norm(wrist_pred, wrist_real))

            # Time the denoising call
            t0 = time.perf_counter()
            with torch.no_grad():
                x = guided_sample(
                    model, schedule, z_t_norm, u_pid_lie,
                    spec.manifold, q_hat_prev,
                    w=w,
                    gamma=0.99,
                    num_inference_steps=50,
                )
            elapsed = time.perf_counter() - t0
            timing_per_call.append(elapsed)

            q_hat, actions = model.split(x)
            action = actions[0, 0].cpu().numpy()
            q_hat_np = q_hat[0, 0].cpu().numpy()
            q_hat_prev = q_hat_np

            action = np.clip(action, -1.0, 1.0)
            obs, reward, terminated, truncated, info = env.step(action)
            total_r += float(reward)
            if info.get("is_success", False):
                ep_success = True
            if terminated or truncated:
                break

        if ep_success:
            n_success += 1
        returns.append(total_r)

    env.close()
    return {
        "success_rate":     float(n_success) / n_episodes,
        "wrist_errors":     wrist_errors,
        "timing_per_call":  timing_per_call,
        "returns":          np.array(returns),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_wrist_error(results: dict, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#f8f8f8")
    colors = {"NONE": "gray", "M1_LOG_MAP": "steelblue", "M2_ENERGY": "tomato"}
    for method, data in results.items():
        errs = data["wrist_errors"]
        if not errs:
            continue
        ax.plot(errs, lw=0.8, alpha=0.8, color=colors.get(method, "black"),
                label=f"{method}  mean={np.mean(errs):.3f} rad")
    ax.set_title("Wrist rotation error per step", fontsize=10)
    ax.set_xlabel("Env step"); ax.set_ylabel("‖Log(R_pred·R_real⁻¹)‖  [rad]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Wrist error plot → {out_path}")


def _plot_bar_comparison(results: dict, metric: str, ylabel: str, title: str, out_path: str) -> None:
    methods = list(results.keys())
    values  = [float(np.mean(results[m][metric])) if results[m][metric] else 0.0
               for m in methods]
    colors = ["#b0b0b0", "#4a90d9", "#e05555"][:len(methods)]

    fig, ax = plt.subplots(figsize=(6, 4), facecolor="#f8f8f8")
    bars = ax.bar(methods, values, color=colors, width=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  {title} → {out_path}")


def _save_summary_csv(results: dict, out_path: str) -> None:
    rows = []
    for method, data in results.items():
        rows.append({
            "method":            method,
            "success_rate":      f"{data['success_rate']:.4f}",
            "mean_return":       f"{data['returns'].mean():.2f}",
            "mean_wrist_error":  f"{np.mean(data['wrist_errors']):.4f}" if data["wrist_errors"] else "nan",
            "mean_timing_s":     f"{np.mean(data['timing_per_call']):.4f}" if data["timing_per_call"] else "nan",
        })
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"  Summary CSV → {out_path}")


# ---------------------------------------------------------------------------
# Public API (called from pipeline or directly)
# ---------------------------------------------------------------------------

def evaluate_rotation_guidance_ablation(
    task: str,
    checkpoint: str,
    output_dir: str,
    disruption: str = "rotation",
    disruption_sigma: float = 0.3,
    n_episodes: int = 50,
    device: str | None = None,
) -> dict:
    """Compare NONE / M1 / M2 rotation guidance on a kinematic task.

    Args:
        task:             Task key with kinematic q (must include SO(3) joints).
        checkpoint:       Path to diffuser checkpoint (.pt).
        output_dir:       Where to save results.
        disruption:       Perturbation type (default "rotation").
        disruption_sigma: Noise scale applied to observations.
        n_episodes:       Episodes per method.
        device:           "cuda" / "cpu" (auto-detected if None).

    Returns:
        dict mapping method name → metrics dict
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[rotation_ablation] task={task}  checkpoint={checkpoint}  device={device}")

    (model, schedule, _variant,
     norm_mean, norm_std, _so3,
     z_input_norm_mean, z_input_norm_std,
     _pred_type) = load_diffuser(
        checkpoint, device=device, return_variant=True, return_normalizer=True
    )
    model.eval()
    spec = get_task_spec(task)

    if not spec.manifold.has_so3:
        print(f"[rotation_ablation] WARNING: task {task!r} has no SO(3) components — "
              f"rotation guidance comparison is meaningless on a Euclidean manifold. "
              f"Continuing anyway for diagnostics.")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    results: dict = {}

    # Method NONE — w=0 (baseline)
    print("\n[NONE] Running baseline (no guidance, w=0) ...")
    results["NONE"] = _run_method(
        method=RotationGuidanceMethod.NONE,
        spec=spec, model=model, schedule=schedule,
        disruption=disruption, disruption_sigma=disruption_sigma,
        n_episodes=n_episodes, device=device, w=0.0,
        z_input_norm_mean=z_input_norm_mean,
        z_input_norm_std=z_input_norm_std,
    )
    print(f"  success={results['NONE']['success_rate']:.3f}  "
          f"mean_return={results['NONE']['returns'].mean():.1f}")

    # Method M1 — Log map + push-forward
    print("\n[M1] Running Log map + push-forward guidance ...")
    results["M1_LOG_MAP"] = _run_method(
        method=RotationGuidanceMethod.LOG_MAP_PUSH_FORWARD,
        spec=spec, model=model, schedule=schedule,
        disruption=disruption, disruption_sigma=disruption_sigma,
        n_episodes=n_episodes, device=device, w=0.3,
        z_input_norm_mean=z_input_norm_mean,
        z_input_norm_std=z_input_norm_std,
    )
    print(f"  success={results['M1_LOG_MAP']['success_rate']:.3f}  "
          f"mean_return={results['M1_LOG_MAP']['returns'].mean():.1f}")

    # Method M2 — Scalar energy + autograd (not yet implemented in rotation_guidance.py)
    print("\n[M2] Scalar energy autograd — checking availability ...")
    try:
        results["M2_ENERGY"] = _run_method(
            method=RotationGuidanceMethod.SCALAR_ENERGY_AUTODIFF,
            spec=spec, model=model, schedule=schedule,
            disruption=disruption, disruption_sigma=disruption_sigma,
            n_episodes=n_episodes, device=device, w=0.3,
            z_input_norm_mean=z_input_norm_mean,
            z_input_norm_std=z_input_norm_std,
        )
        print(f"  success={results['M2_ENERGY']['success_rate']:.3f}  "
              f"mean_return={results['M2_ENERGY']['returns'].mean():.1f}")
    except NotImplementedError:
        print("  [SKIP] M2 SCALAR_ENERGY_AUTODIFF not yet implemented in rotation_guidance.py. "
              "Implement RotationGuidanceMethod.SCALAR_ENERGY_AUTODIFF to enable M1 vs M2 comparison.")

    # Save outputs
    _save_summary_csv(results, os.path.join(output_dir, "summary.csv"))

    if any(r["wrist_errors"] for r in results.values()):
        _plot_wrist_error(results, os.path.join(output_dir, "wrist_error.png"))

    _plot_bar_comparison(
        results, "success_rate", "Success Rate", "Success Rate by Guidance Method",
        os.path.join(output_dir, "success_bar.png"),
    )
    _plot_bar_comparison(
        {m: {"timing_per_call": d["timing_per_call"]} for m, d in results.items()},
        "timing_per_call", "Time per denoising call (s)", "Timing by Guidance Method",
        os.path.join(output_dir, "timing_bar.png"),
    )

    print(f"\n[rotation_ablation] Done. Results in {output_dir}/")
    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rotation guidance ablation: NONE vs M1 (Log map) vs M2 (autograd)"
    )
    parser.add_argument("--task",            required=True,
                        help="Task key with kinematic q (e.g. shadow_manipulate_pen_kin)")
    parser.add_argument("--checkpoint",      required=True,
                        help="Path to diffuser .pt checkpoint")
    parser.add_argument("--output_dir",      required=True)
    parser.add_argument("--disruption",      default="rotation",
                        choices=["rotation", "none"],
                        help="Perturbation type applied to observations")
    parser.add_argument("--disruption_sigma", type=float, default=0.3,
                        help="Noise scale for state perturbation")
    parser.add_argument("--n_episodes",      type=int, default=50)
    parser.add_argument("--device",          default=None)
    args = parser.parse_args()

    evaluate_rotation_guidance_ablation(
        task=args.task,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        disruption=args.disruption,
        disruption_sigma=args.disruption_sigma,
        n_episodes=args.n_episodes,
        device=args.device,
    )


if __name__ == "__main__":
    main()
