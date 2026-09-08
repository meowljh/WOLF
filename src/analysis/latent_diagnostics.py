"""Latent-space diagnostics for WOLF Hopper perturbation analysis.

Answers three questions:
  1. OOD shift — how far does perturbed z_t move from the training distribution?
  2. Prediction collapse — does diffuser uncertainty spike under perturbation?
  3. Error accumulation — how does the prediction-reality gap grow over an episode?

Usage
-----
python -m src.analysis.latent_diagnostics \\
    --task       hopper_walk \\
    --checkpoint artifacts/hopper_walk/diffuser/ddpm/best.pt \\
    --sigmas     0.0 0.05 0.10 0.20 0.50 \\
    --episodes   5 \\
    --out_dir    artifacts/hopper_walk/analysis

# PCA reference is now the σ=0 rollout's last-DiT-block hidden states (h),
# not z_t from the training HDF5.  --dataset is optional/legacy.
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import h5py
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.diffuser.train_diffuser import load_diffuser
from src.envs.task_specs import get_task_spec
from src.correction.lora_normalizer import UncertaintyMonitor


# ---------------------------------------------------------------------------
# Attention capture
# ---------------------------------------------------------------------------

class AttentionCapture:
    """Forward hook on each block's self_attn to extract attention weights.

    Works with the prepend mode (use_cross_attn=False):
        sequence = [obs_token_0 .. obs_token_{n-1} | traj_0 .. traj_{H-1}]
    The slice attn[:, :, n_obs:, :n_obs] gives traj→obs attention.
    """

    def __init__(self):
        self._weights: dict[int, list[np.ndarray]] = {}
        self._handles: list = []
        self._busy = False  # prevent recursive hook re-entry

    def register(self, model: nn.Module) -> "AttentionCapture":
        for i, block in enumerate(model.blocks):
            self._weights[i] = []
            handle = block.self_attn.register_forward_hook(self._make_hook(i))
            self._handles.append(handle)
        return self

    def _make_hook(self, block_idx: int):
        capture = self

        def hook(module, inp, output):
            if capture._busy:
                return
            capture._busy = True
            try:
                q, k, v = inp[0], inp[1], inp[2]
                with torch.no_grad():
                    _, w = module(q, k, v, need_weights=True, average_attn_weights=False)
                if w is not None:
                    # w: (batch, num_heads, seq, seq)
                    capture._weights[block_idx].append(w.float().cpu().numpy())
            finally:
                capture._busy = False

        return hook

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def mean_weights(self, block_idx: int) -> Optional[np.ndarray]:
        """Mean attention over all captured steps. Shape: (num_heads, seq, seq)."""
        steps = self._weights.get(block_idx, [])
        if not steps:
            return None
        arr = np.concatenate(steps, axis=0)  # (N, heads, seq, seq)
        return arr.mean(axis=0)  # (heads, seq, seq)

    def clear(self) -> None:
        for k in self._weights:
            self._weights[k] = []


# ---------------------------------------------------------------------------
# Hidden-state capture  (last DiT block output → latent representation)
# ---------------------------------------------------------------------------

class HiddenStateCapture:
    """Forward hook on the last DiT block to collect h ∈ ℝ^(seq × hidden_dim).

    Usage pattern (per control step):
        capture.clear()               # discard any h from earlier denoising steps
        model(x_clean, tau_zero, z)   # single forward pass at τ=0 with clean x
        h_vec = capture.pop()         # (hidden_dim,) mean-pooled over seq tokens
    """

    def __init__(self, model: nn.Module) -> None:
        self._buf: list[torch.Tensor] = []
        self._handle = model.blocks[-1].register_forward_hook(
            lambda m, inp, out: self._buf.append(out.detach().cpu())
        )

    def clear(self) -> None:
        self._buf.clear()

    def pop(self) -> Optional[np.ndarray]:
        """Return mean-pooled last capture as (hidden_dim,) float32, then clear buffer."""
        if not self._buf:
            return None
        h = self._buf[-1]   # (B, seq_len, hidden_dim)
        self._buf.clear()
        return h[0].mean(dim=0).numpy().astype(np.float32)  # (hidden_dim,)

    def remove(self) -> None:
        self._handle.remove()
        self._buf.clear()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_training_z(dataset_path: str, max_steps: int = 50_000) -> np.ndarray:
    """Sample z vectors from the training HDF5 for reference distribution."""
    with h5py.File(dataset_path, "r") as f:
        z = f["z_observations"][:]          # (N_steps, z_dim)
    idx = np.random.choice(len(z), min(len(z), max_steps), replace=False)
    return z[idx].astype(np.float32)


def _rollout(
    spec,
    model,
    schedule,
    sigma: float,
    noise_factor: str,
    n_episodes: int,
    device: str,
    z_input_norm_mean,
    z_input_norm_std,
    collect_hidden: bool = False,
) -> dict:
    """Roll out the diffuser (unguided, w=0) under perturbation.

    Returns dict with:
      z_traj      — (T_total, z_dim) raw z at each step
      h_traj      — (T_total, hidden_dim) last-DiT-block hidden state at τ=0
                    (only when collect_hidden=True and model has .blocks)
      q_pred      — (T_total, q_dim) diffuser Tweedie q prediction
      q_real      — (T_total, q_dim) actual q from env
      pred_errors — (T_total,) ‖q_pred − q_real‖
      uncertainties — (T_total,) inter-sample variance at each step (expensive)
      returns     — (n_episodes,) cumulative reward per episode
    """
    import gymnasium as gym
    from src.correction.guided_sampler import guided_sample

    env = gym.make(spec.env_id)
    monitor = UncertaintyMonitor(n_samples=5, tau_eval=250)

    # Set up hidden-state capture if requested and model supports it
    h_capture: Optional[HiddenStateCapture] = None
    if collect_hidden and hasattr(model, "blocks"):
        h_capture = HiddenStateCapture(model)
    tau_zero = torch.zeros(1, dtype=torch.long, device=device)

    z_traj, h_traj = [], []
    q_pred_all, q_real_all, pred_errors, uncertainties, returns = [], [], [], [], []

    lie_zeros = np.zeros(spec.manifold.lie_dim, dtype=np.float32)

    for _ in range(n_episodes):
        obs, _ = env.reset(seed=0)
        total_r = 0.0
        q_hat_prev = None

        for _step in range(500):
            # Encode z
            flat = spec.obs_to_z(obs)
            if noise_factor == "state":
                flat = flat + np.random.normal(0, sigma, size=flat.shape).astype(np.float32)
            elif noise_factor == "action":
                pass   # applied at step time

            z_t = torch.as_tensor(flat, dtype=torch.float32, device=device).unsqueeze(0)
            if z_input_norm_mean is not None:
                zm = torch.as_tensor(z_input_norm_mean, dtype=torch.float32, device=device)
                zs = torch.as_tensor(z_input_norm_std,  dtype=torch.float32, device=device)
                z_t_norm = (z_t - zm) / zs
            else:
                z_t_norm = z_t

            z_traj.append(flat.copy())

            # Uncertainty
            unc = monitor.measure(model, schedule, z_t_norm)
            uncertainties.append(unc)

            # Unguided sample
            with torch.no_grad():
                x = guided_sample(
                    model, schedule, z_t_norm, lie_zeros,
                    spec.manifold, q_hat_prev, w=0.0, gamma=0.99,
                    num_inference_steps=50,
                    delta_q_model=True,
                )

                # Capture hidden state at τ=0 with clean x (1 extra forward pass).
                # guided_sample fires the hook 50 times internally — we discard those
                # and keep only this explicit τ=0 pass which reflects the model's
                # final committed representation.
                if h_capture is not None:
                    h_capture.clear()
                    model(x, tau_zero, z_t_norm)
                    h_vec = h_capture.pop()
                    if h_vec is not None:
                        h_traj.append(h_vec)

            q_hat_all_h, actions_all = model.split(x)
            action = actions_all[0, 0].cpu().numpy()
            q_hat = q_hat_all_h[0, 0].cpu().numpy()   # predicted Δq or q

            q_real = spec.obs_to_q(obs)
            pred_err = float(np.linalg.norm(q_hat - q_real))
            pred_errors.append(pred_err)
            q_pred_all.append(q_hat.copy())
            q_real_all.append(q_real.copy())

            q_hat_prev = q_hat

            if noise_factor == "action":
                action = action + np.random.normal(0, sigma, size=action.shape).astype(np.float32)
            action = np.clip(action, -1.0, 1.0)

            obs, reward, terminated, truncated, _ = env.step(action)
            total_r += float(reward)
            if terminated or truncated:
                break

        returns.append(total_r)

    if h_capture is not None:
        h_capture.remove()
    env.close()

    result = {
        "z_traj":       np.array(z_traj),
        "q_pred":       np.array(q_pred_all),
        "q_real":       np.array(q_real_all),
        "pred_errors":  np.array(pred_errors),
        "uncertainties":np.array(uncertainties),
        "returns":      np.array(returns),
    }
    if h_traj:
        result["h_traj"] = np.array(h_traj, dtype=np.float32)
    return result


def _rollout_with_attn(
    spec,
    model,
    schedule,
    sigma: float,
    noise_factor: str,
    n_episodes: int,
    device: str,
    z_input_norm_mean,
    z_input_norm_std,
) -> dict:
    """Like _rollout() but also captures per-block self-attention weights.

    Extra key in returned dict:
        attn_weights — {block_idx: np.ndarray (num_heads, seq, seq)}
                       mean over all timesteps × episodes
    """
    import gymnasium as gym
    from src.correction.guided_sampler import guided_sample

    env = gym.make(spec.env_id)
    capture = AttentionCapture().register(model)

    z_traj, pred_errors, returns = [], [], []
    lie_zeros = np.zeros(spec.manifold.lie_dim, dtype=np.float32)

    for _ in range(n_episodes):
        obs, _ = env.reset(seed=0)
        total_r = 0.0
        q_hat_prev = None

        for _step in range(500):
            flat = spec.obs_to_z(obs)
            if noise_factor == "state":
                flat = flat + np.random.normal(0, sigma, size=flat.shape).astype(np.float32)

            z_t = torch.as_tensor(flat, dtype=torch.float32, device=device).unsqueeze(0)
            if z_input_norm_mean is not None:
                zm = torch.as_tensor(z_input_norm_mean, dtype=torch.float32, device=device)
                zs = torch.as_tensor(z_input_norm_std,  dtype=torch.float32, device=device)
                z_t_norm = (z_t - zm) / zs
            else:
                z_t_norm = z_t
            z_traj.append(flat.copy())

            with torch.no_grad():
                x = guided_sample(
                    model, schedule, z_t_norm, lie_zeros,
                    spec.manifold, q_hat_prev, w=0.0, gamma=0.99,
                    num_inference_steps=50,
                    delta_q_model=True,
                )
            q_hat_all, actions_all = model.split(x)
            action = actions_all[0, 0].cpu().numpy()
            q_hat = q_hat_all[0, 0].cpu().numpy()
            q_real = spec.obs_to_q(obs)
            pred_errors.append(float(np.linalg.norm(q_hat - q_real)))
            q_hat_prev = q_hat

            if noise_factor == "action":
                action = action + np.random.normal(0, sigma, size=action.shape).astype(np.float32)
            action = np.clip(action, -1.0, 1.0)

            obs, reward, terminated, truncated, _ = env.step(action)
            total_r += float(reward)
            if terminated or truncated:
                break

        returns.append(total_r)

    env.close()
    n_blocks = len(model.blocks)
    attn_weights = {b: capture.mean_weights(b) for b in range(n_blocks)}
    capture.remove()

    return {
        "z_traj":      np.array(z_traj),
        "pred_errors": np.array(pred_errors),
        "returns":     np.array(returns),
        "attn_weights": attn_weights,
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_ood_distance(h_ref: np.ndarray, rollout_data: dict, sigma: float, ax):
    """PCA in hidden-state space: σ=0 reference cloud vs perturbed rollout.

    h_ref   — (N_ref, hidden_dim) last-DiT-block states from a σ=0 reference rollout
    rollout_data — must contain 'h_traj' (preferred) or 'z_traj' as fallback
    """
    from sklearn.decomposition import PCA

    h_rollout = rollout_data.get("h_traj", rollout_data["z_traj"])
    pca = PCA(n_components=2)
    pca.fit(h_ref)
    h_ref_2d    = pca.transform(h_ref)
    h_rollout_2d = pca.transform(h_rollout)

    ax.scatter(h_ref_2d[:, 0],     h_ref_2d[:, 1],
               s=1, alpha=0.1, color="steelblue", label="σ=0 ref")
    ax.scatter(h_rollout_2d[:, 0], h_rollout_2d[:, 1],
               s=4, alpha=0.6, color="tomato", label=f"σ={sigma:.2f}")
    label = "h" if "h_traj" in rollout_data else "z"
    ax.set_title(f"Latent {label} PCA  σ={sigma:.2f}", fontsize=9)
    ax.legend(fontsize=7, markerscale=3)
    ax.set_xlabel("PC1", fontsize=8); ax.set_ylabel("PC2", fontsize=8)


def _plot_uncertainty(rollout_data: dict, sigma: float, ax):
    unc = rollout_data["uncertainties"]
    ax.plot(unc, lw=0.8, color="darkorange")
    ax.axhline(np.mean(unc), color="gray", ls="--", lw=0.8,
               label=f"mean={np.mean(unc):.3f}")
    ax.set_title(f"Uncertainty  σ={sigma:.2f}", fontsize=9)
    ax.set_xlabel("step"); ax.set_ylabel("inter-sample var")
    ax.legend(fontsize=7)


def _plot_pred_error(rollout_data: dict, sigma: float, ax):
    err = rollout_data["pred_errors"]
    ax.plot(err, lw=0.8, color="mediumseagreen")
    ax.axhline(np.mean(err), color="gray", ls="--", lw=0.8,
               label=f"mean={np.mean(err):.3f}")
    ax.set_title(f"‖q_pred−q_real‖  σ={sigma:.2f}", fontsize=9)
    ax.set_xlabel("step"); ax.set_ylabel("L2 error")
    ax.legend(fontsize=7)


def _plot_attention_map(attn_weights: dict, n_obs: int, sigma: float, fig_path: str) -> None:
    """For each block: show mean-over-heads attention matrix.

    Left half of each subplot highlights the traj→obs column (state conditioning).
    Rows = trajectory steps (Q), Cols = full sequence (K/V).
    The obs_token zone is marked with a red dashed line.
    """
    n_blocks = len(attn_weights)
    if n_blocks == 0:
        return
    fig, axes = plt.subplots(1, n_blocks, figsize=(4 * n_blocks, 4.5), facecolor="#f8f8f8")
    if n_blocks == 1:
        axes = [axes]

    cmap = "Blues"
    for b in range(n_blocks):
        w = attn_weights[b]          # (num_heads, seq, seq) or None
        if w is None:
            axes[b].text(0.5, 0.5, "no data", ha="center", va="center",
                         transform=axes[b].transAxes)
            continue
        mean_w = w.mean(axis=0)      # (seq, seq)
        horizon = mean_w.shape[0] - n_obs
        # Show only traj rows (how trajectory tokens attend to the full sequence)
        traj_w = mean_w[n_obs:]      # (H, seq)
        im = axes[b].imshow(traj_w, aspect="auto", cmap=cmap, vmin=0)
        axes[b].axvline(n_obs - 0.5, color="tomato", lw=1.5, ls="--", label="obs|traj")
        axes[b].set_title(f"Block {b}  σ={sigma:.2f}", fontsize=9)
        axes[b].set_xlabel("Key (seq pos)", fontsize=8)
        axes[b].set_ylabel("Traj step (Q)", fontsize=8)
        if n_obs > 1:
            xticks  = [0, n_obs - 1, n_obs, mean_w.shape[1] - 1]
            xlabels = ["obs_0", f"obs_{n_obs-1}", "t_0", f"t_{horizon-1}"]
        else:
            xticks  = [0, n_obs, mean_w.shape[1] - 1]
            xlabels = ["obs_0", "t_0", f"t_{horizon-1}"]
        axes[b].set_xticks(xticks)
        axes[b].set_xticklabels(xlabels, fontsize=7)
        plt.colorbar(im, ax=axes[b], fraction=0.046, pad=0.04)

    fig.suptitle(f"Self-attn maps — σ={sigma:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)


def _plot_obs_attention_trend(
    attn_by_sigma: dict,
    n_obs: int,
    out_path: str,
) -> None:
    """How much each traj step attends to obs_token, across σ values.

    For each block: line per sigma showing mean(heads) of attn[traj_step, obs_cols].
    x = traj step (0..H-1), y = sum of attention to obs columns.
    """
    sigmas = sorted(attn_by_sigma.keys())
    if not sigmas:
        return

    sample = attn_by_sigma[sigmas[0]]
    n_blocks = len(sample)
    fig, axes = plt.subplots(1, n_blocks, figsize=(4 * n_blocks, 3.5), facecolor="#f8f8f8")
    if n_blocks == 1:
        axes = [axes]

    cmap_vals = plt.cm.plasma(np.linspace(0, 1, len(sigmas)))

    for b in range(n_blocks):
        for color, sigma in zip(cmap_vals, sigmas):
            w = attn_by_sigma[sigma].get(b)
            if w is None:
                continue
            # w: (heads, seq, seq) — mean over heads
            mean_w = w.mean(axis=0)          # (seq, seq)
            traj_w = mean_w[n_obs:]          # (H, seq)
            obs_attn = traj_w[:, :n_obs].sum(axis=-1)  # (H,) — total attention to obs
            axes[b].plot(obs_attn, color=color, lw=1.2, label=f"σ={sigma:.2f}")
        axes[b].set_title(f"Block {b}: traj→obs attention", fontsize=9)
        axes[b].set_xlabel("Traj step", fontsize=8)
        axes[b].set_ylabel("Attention to obs token", fontsize=8)
        axes[b].legend(fontsize=6, loc="upper right")

    fig.suptitle("Traj→obs attention under perturbation", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"  Obs attention trend → {out_path}")


def _plot_attention_entropy_summary(
    attn_by_sigma: dict,
    n_obs: int,
    out_path: str,
) -> None:
    """Attention entropy (per row) vs sigma — measures diffuseness.

    Low entropy = focused attention (model knows what to attend to).
    High entropy = diffuse attention (model is uncertain / perturbed).
    Two metrics per block:
      - traj→all entropy (rows of the full attention matrix)
      - traj→obs fraction (how much weight goes to obs columns)
    """
    sigmas = sorted(attn_by_sigma.keys())
    if not sigmas:
        return

    n_blocks = len(attn_by_sigma[sigmas[0]])
    eps = 1e-9

    # Collect per sigma: mean entropy and mean obs-fraction per block
    entropy_by_block = {b: [] for b in range(n_blocks)}
    obs_frac_by_block = {b: [] for b in range(n_blocks)}

    for sigma in sigmas:
        for b in range(n_blocks):
            w = attn_by_sigma[sigma].get(b)
            if w is None:
                entropy_by_block[b].append(np.nan)
                obs_frac_by_block[b].append(np.nan)
                continue
            mean_w = w.mean(axis=0)           # (seq, seq)
            traj_w = mean_w[n_obs:]           # (H, seq)
            # Entropy per row
            H = -(traj_w * np.log(traj_w + eps)).sum(axis=-1)  # (H,)
            entropy_by_block[b].append(float(H.mean()))
            # Obs fraction
            obs_frac = traj_w[:, :n_obs].sum(axis=-1).mean()   # scalar
            obs_frac_by_block[b].append(float(obs_frac))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor="#f8f8f8")
    sigma_labels = [f"{s:.2f}" for s in sigmas]
    x = np.arange(len(sigmas))

    palette = plt.cm.Set1(np.linspace(0, 0.8, n_blocks))

    for b in range(n_blocks):
        axes[0].plot(x, entropy_by_block[b], marker="o", lw=1.5,
                     color=palette[b], label=f"block {b}")
        axes[1].plot(x, obs_frac_by_block[b], marker="s", lw=1.5,
                     color=palette[b], label=f"block {b}")

    for ax, title in zip(axes, ["Attention entropy (↑ = confused)", "Traj→obs fraction (↓ = ignoring state)"]):
        ax.set_xticks(x)
        ax.set_xticklabels(sigma_labels)
        ax.set_xlabel("σ", fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)

    fig.suptitle("Attention diagnostics vs perturbation σ", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"  Attention entropy summary → {out_path}")


# ---------------------------------------------------------------------------
# Joint-level attention (JointTokenDiffuser specific)
# ---------------------------------------------------------------------------

def _rollout_joint_attention_capture(
    spec,
    model,
    schedule,
    sigma: float,
    noise_factor: str,
    n_episodes: int,
    device: str,
    z_input_norm_mean,
    z_input_norm_std,
) -> dict:
    """Capture per-joint cross-attention weights using JointTokenDiffuser.extract_joint_attention.

    Returns:
        joint_attn_mean — (H, n_tokens, n_obs_tokens) mean over all steps×episodes
        returns         — (n_episodes,) cumulative reward
        pred_errors     — (T_total,) ‖q_pred−q_real‖
    """
    import gymnasium as gym
    from src.correction.guided_sampler import guided_sample

    env = gym.make(spec.env_id)
    lie_zeros = np.zeros(spec.manifold.lie_dim, dtype=np.float32)

    all_attn: list[np.ndarray] = []   # each: (H, n_tokens, n_obs_tokens)
    returns, pred_errors = [], []

    for _ in range(n_episodes):
        obs, _ = env.reset(seed=0)
        total_r = 0.0
        q_hat_prev = None

        for _step in range(500):
            flat = spec.obs_to_z(obs)
            if noise_factor == "state":
                flat = flat + np.random.normal(0, sigma, size=flat.shape).astype(np.float32)

            z_t = torch.as_tensor(flat, dtype=torch.float32, device=device).unsqueeze(0)
            if z_input_norm_mean is not None:
                zm = torch.as_tensor(z_input_norm_mean, dtype=torch.float32, device=device)
                zs = torch.as_tensor(z_input_norm_std,  dtype=torch.float32, device=device)
                z_t_norm = (z_t - zm) / zs
            else:
                z_t_norm = z_t

            with torch.no_grad():
                # Full diffusion sample
                x = guided_sample(
                    model, schedule, z_t_norm, lie_zeros,
                    spec.manifold, q_hat_prev, w=0.0, gamma=0.99,
                    num_inference_steps=50,
                )
                # Extract joint attention at the denoised sample (τ≈0 proxy)
                x_clean = x.clone()
                tau_zero = torch.zeros(1, dtype=torch.long, device=device)
                attn_w = model.extract_joint_attention(x_clean, tau_zero, z_t_norm)
                # attn_w: (1, H, n_tokens, n_obs_tokens)
                all_attn.append(attn_w[0].cpu().numpy())   # (H, n_tokens, n_obs_tokens)

            q_hat, actions = model.split(x)
            action = actions[0, 0].cpu().numpy()
            q_hat_np = q_hat[0, 0].cpu().numpy()
            q_real = spec.obs_to_q(obs)
            pred_errors.append(float(np.linalg.norm(q_hat_np - q_real)))
            q_hat_prev = q_hat_np

            if noise_factor == "action":
                action = action + np.random.normal(0, sigma, size=action.shape).astype(np.float32)
            action = np.clip(action, -1.0, 1.0)

            obs, reward, terminated, truncated, _ = env.step(action)
            total_r += float(reward)
            if terminated or truncated:
                break

        returns.append(total_r)

    env.close()
    # Average over all captured frames
    mean_attn = np.mean(all_attn, axis=0) if all_attn else None  # (H, n_tokens, n_obs_tokens)
    return {
        "joint_attn_mean": mean_attn,
        "returns":         np.array(returns),
        "pred_errors":     np.array(pred_errors),
    }


def _plot_joint_attention_heatmap(
    joint_attn_by_sigma: dict,
    joint_names: list,
    out_path: str,
) -> None:
    """Per-joint goal-attention heatmap across sigma values.

    x-axis: joint tokens
    y-axis: sigma values
    color: mean attention to goal (summed over n_obs_tokens)
    """
    sigmas = sorted(joint_attn_by_sigma.keys())
    n_sigma = len(sigmas)
    n_tokens = len(joint_names)

    # Build matrix: (n_sigma, n_tokens) — averaged over horizon steps
    mat = np.zeros((n_sigma, n_tokens))
    for i, sigma in enumerate(sigmas):
        attn = joint_attn_by_sigma[sigma]   # (H, n_tokens, n_obs_tokens) or None
        if attn is None:
            continue
        # sum over n_obs_tokens, mean over H
        per_joint = attn.sum(axis=-1).mean(axis=0)   # (n_tokens,)
        mat[i] = per_joint

    fig, ax = plt.subplots(figsize=(max(8, n_tokens * 0.6), 4), facecolor="#f8f8f8")
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0)
    ax.set_xticks(range(n_tokens))
    ax.set_xticklabels(joint_names, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(n_sigma))
    ax.set_yticklabels([f"σ={s:.2f}" for s in sigmas], fontsize=8)
    ax.set_title("Per-joint cross-attention to goal (mean over horizon)", fontsize=10)
    ax.set_xlabel("Joint token", fontsize=9)
    ax.set_ylabel("Perturbation σ", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Joint attention heatmap → {out_path}")


def _plot_kin_vs_euc_pca(
    h_ref_kin: np.ndarray,
    rollout_kin: dict,
    h_ref_euc: np.ndarray,
    rollout_euc: dict,
    sigma: float,
    out_path: str,
) -> None:
    """Side-by-side hidden-state PCA: kinematic vs Euclidean model under same sigma.

    h_ref_kin/h_ref_euc — (N_ref, hidden_dim) from σ=0 reference rollouts.
    Each rollout dict must have 'h_traj' (preferred) or 'z_traj' as fallback.
    """
    from sklearn.decomposition import PCA

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#f8f8f8")

    for ax, h_ref, rollout, title in zip(
        axes,
        [h_ref_kin, h_ref_euc],
        [rollout_kin, rollout_euc],
        ["Kinematic (SO(3), 45-dim)", "Euclidean (flat, 31-dim)"],
    ):
        h_rollout = rollout.get("h_traj", rollout["z_traj"])
        pca = PCA(n_components=2)
        pca.fit(h_ref)
        h_ref_2d  = pca.transform(h_ref)
        h_roll_2d = pca.transform(h_rollout)

        ax.scatter(h_ref_2d[:, 0], h_ref_2d[:, 1],
                   s=1, alpha=0.1, color="steelblue", label="σ=0 ref")
        ax.scatter(h_roll_2d[:, 0], h_roll_2d[:, 1],
                   s=4, alpha=0.6, color="tomato", label=f"σ={sigma:.2f}")
        label = "h" if "h_traj" in rollout else "z"
        ax.set_title(f"{title} — latent {label} PCA\nσ={sigma:.2f}", fontsize=9)
        ax.legend(fontsize=7, markerscale=3)
        ax.set_xlabel("PC1", fontsize=8); ax.set_ylabel("PC2", fontsize=8)

    fig.suptitle(f"Hidden-state OOD: Kin vs Euc   σ={sigma:.2f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Kin vs Euc hidden-state PCA → {out_path}")


def _plot_summary_bar(results: dict, out_path: str):
    """Bar chart: mean_return and mean_uncertainty across σ values."""
    sigmas = sorted(results.keys())
    returns = [results[s]["returns"].mean() for s in sigmas]
    uncertainties = [results[s]["uncertainties"].mean() for s in sigmas]
    pred_errors = [results[s]["pred_errors"].mean() for s in sigmas]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), facecolor="#f8f8f8")
    x = np.arange(len(sigmas))
    labels = [str(s) for s in sigmas]

    axes[0].bar(x, returns, color="steelblue")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].set_title("Mean Return vs σ"); axes[0].set_xlabel("σ")

    axes[1].bar(x, uncertainties, color="darkorange")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_title("Mean Uncertainty vs σ"); axes[1].set_xlabel("σ")

    axes[2].bar(x, pred_errors, color="mediumseagreen")
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels)
    axes[2].set_title("Mean ‖q_pred−q_real‖ vs σ"); axes[2].set_xlabel("σ")

    fig.suptitle("Hopper — Unguided (w=0) latent diagnostics", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Summary bar saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",        default="hopper_walk")
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--dataset",     default=None,
                        help="(optional) HDF5 produced by collect.sh; only used for "
                             "legacy z-space plots; PCA now uses a σ=0 rollout as reference")
    parser.add_argument("--noise_factor", default="state",
                        choices=["state", "action"],
                        help="Which perturbation channel to sweep")
    parser.add_argument("--sigmas", type=float, nargs="+",
                        default=[0.0, 0.05, 0.10, 0.20, 0.50])
    parser.add_argument("--episodes",   type=int, default=5)
    parser.add_argument("--out_dir",    default="artifacts/MuJoCo/hopper_walk/analysis")
    parser.add_argument("--seed",       type=int, default=0)
    parser.add_argument("--no_attn",    action="store_true",
                        help="Skip attention-weight diagnostics (faster)")
    parser.add_argument("--mode",       default="all",
                        choices=["all", "pca", "attention", "denoising"],
                        help="Analysis mode: all=run everything, pca=OOD scatter, "
                             "attention=Q/K/V or joint-level attention, denoising=Tweedie viz")
    parser.add_argument("--compare_euc_checkpoint", default=None,
                        help="Path to Euclidean model checkpoint for kin/euc PCA comparison "
                             "(requires --mode pca or all)")
    parser.add_argument("--n_episodes", type=int, default=None,
                        help="Alias for --episodes (pipeline.md compatibility)")
    args = parser.parse_args()
    # Resolve n_episodes alias
    if args.n_episodes is not None:
        args.episodes = args.n_episodes

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[latent_diagnostics] task={args.task}  noise={args.noise_factor}  device={device}")

    (model, schedule, _variant,
     norm_mean, norm_std, _so3,
     z_input_norm_mean, z_input_norm_std,
     _pred_type) = load_diffuser(
        args.checkpoint, device=device, return_variant=True, return_normalizer=True
    )
    model.eval()
    spec = get_task_spec(args.task)

    os.makedirs(args.out_dir, exist_ok=True)
    results = {}

    # ── PCA / OOD / uncertainty analysis ────────────────────────────────────
    run_pca = args.mode in ("all", "pca")

    # Reference hidden states: σ=0 rollout (nominal operation baseline).
    # These are the model's internal representations under clean conditions
    # and serve as the correct PCA reference instead of training z_t vectors.
    h_ref: Optional[np.ndarray] = None
    if run_pca:
        print("[latent_diagnostics] Collecting σ=0 reference hidden states ...")
        ref_data = _rollout(
            spec, model, schedule,
            sigma=0.0, noise_factor=args.noise_factor,
            n_episodes=max(2, args.episodes),
            device=device,
            z_input_norm_mean=z_input_norm_mean,
            z_input_norm_std=z_input_norm_std,
            collect_hidden=True,
        )
        h_ref = ref_data.get("h_traj", ref_data["z_traj"])
        print(f"  Reference hidden states: {h_ref.shape}")

    if run_pca:
        for sigma in args.sigmas:
            print(f"\n--- σ={sigma:.3f} ({args.noise_factor} noise) ---")
            data = _rollout(
                spec, model, schedule, sigma, args.noise_factor,
                args.episodes, device, z_input_norm_mean, z_input_norm_std,
                collect_hidden=True,
            )
            results[sigma] = data
            print(f"  mean_return={data['returns'].mean():.1f}  "
                  f"mean_unc={data['uncertainties'].mean():.4f}  "
                  f"mean_err={data['pred_errors'].mean():.4f}")

            # Per-sigma detail plot
            fig, axes = plt.subplots(1, 3, figsize=(14, 4), facecolor="#f8f8f8")
            try:
                _plot_ood_distance(h_ref, data, sigma, axes[0])
            except ImportError:
                axes[0].text(0.5, 0.5, "sklearn not installed\n(pip install scikit-learn)",
                             ha="center", va="center", transform=axes[0].transAxes)
            _plot_uncertainty(data, sigma, axes[1])
            _plot_pred_error(data, sigma, axes[2])
            fig.suptitle(f"{args.task} unguided — {args.noise_factor} σ={sigma:.2f}", fontsize=11)
            fig.tight_layout()
            detail_path = os.path.join(args.out_dir, f"{args.noise_factor}_s{sigma:.3f}_detail.png")
            fig.savefig(detail_path, dpi=110)
            plt.close(fig)
            print(f"  Detail plot → {detail_path}")

        _plot_summary_bar(results, os.path.join(args.out_dir, f"{args.noise_factor}_summary.png"))

    # ── Kin vs Euc PCA comparison ────────────────────────────────────────────
    if run_pca and args.compare_euc_checkpoint:
        print(f"\n[latent_diagnostics] Loading Euclidean model for comparison: "
              f"{args.compare_euc_checkpoint}")
        try:
            (euc_model, euc_schedule, _,
             _, _, _, euc_z_mean, euc_z_std, _) = load_diffuser(
                args.compare_euc_checkpoint, device=device,
                return_variant=True, return_normalizer=True,
            )
            euc_model.eval()
            euc_spec = get_task_spec(args.task.replace("_kin", "_euc"))

            # Collect σ=0 reference hidden states for the Euclidean model
            print("  Collecting σ=0 reference hidden states for euc model ...")
            euc_ref_data = _rollout(
                euc_spec, euc_model, euc_schedule,
                sigma=0.0, noise_factor=args.noise_factor,
                n_episodes=max(2, args.episodes),
                device=device,
                z_input_norm_mean=euc_z_mean,
                z_input_norm_std=euc_z_std,
                collect_hidden=True,
            )
            h_ref_euc = euc_ref_data.get("h_traj", euc_ref_data["z_traj"])
            print(f"  Euc reference hidden states: {h_ref_euc.shape}")

            print("[latent_diagnostics] Rolling out Euclidean model for PCA comparison ...")
            for sigma in args.sigmas:
                euc_data = _rollout(
                    euc_spec, euc_model, euc_schedule, sigma, args.noise_factor,
                    args.episodes, device, euc_z_mean, euc_z_std,
                    collect_hidden=True,
                )
                try:
                    _plot_kin_vs_euc_pca(
                        h_ref, results[sigma],
                        h_ref_euc, euc_data,
                        sigma,
                        os.path.join(args.out_dir,
                                     f"kin_vs_euc_pca_s{sigma:.3f}.png"),
                    )
                except ImportError:
                    print("  [WARN] sklearn not installed — skip kin/euc PCA")

        except Exception as exc:
            print(f"  [WARN] Euclidean comparison failed: {exc}")

    # ── Attention diagnostics ────────────────────────────────────────────────
    run_attn = args.mode in ("all", "attention") and not args.no_attn
    if run_attn:
        is_joint_token = hasattr(model, "extract_joint_attention")

        if is_joint_token:
            # JointTokenDiffuser: per-joint cross-attention to goal tokens
            print(f"\n[attention] JointTokenDiffuser detected — using per-joint cross-attn "
                  f"(n_joints={model.n_joints}, horizon={model.horizon}) ...")
            joint_attn_by_sigma: dict = {}
            for sigma in args.sigmas:
                print(f"  σ={sigma:.3f} joint attention rollout ({args.episodes} ep) ...")
                jdata = _rollout_joint_attention_capture(
                    spec, model, schedule, sigma, args.noise_factor,
                    args.episodes, device, z_input_norm_mean, z_input_norm_std,
                )
                joint_attn_by_sigma[sigma] = jdata["joint_attn_mean"]
                print(f"    mean_return={jdata['returns'].mean():.1f}  "
                      f"mean_pred_err={jdata['pred_errors'].mean():.4f}")

            _plot_joint_attention_heatmap(
                joint_attn_by_sigma,
                model.joint_names,
                os.path.join(args.out_dir, f"{args.noise_factor}_joint_attn_heatmap.png"),
            )

        else:
            # TrajectoryDiffuser: standard self-attention capture
            use_cross_attn = getattr(model, "use_cross_attn", False)
            if use_cross_attn:
                print("\n[attention] use_cross_attn=True — cross-attn not yet hooked; "
                      "rerun with --no_attn or use the self-attn mode model.")
            else:
                n_obs = model.n_obs_tokens
                print(f"\n[attention] Capturing self-attn weights "
                      f"(n_obs_tokens={n_obs}, horizon={model.horizon}) ...")
                attn_by_sigma: dict = {}
                for sigma in args.sigmas:
                    print(f"  σ={sigma:.3f} attention rollout ({args.episodes} ep) ...")
                    data = _rollout_with_attn(
                        spec, model, schedule, sigma, args.noise_factor,
                        args.episodes, device, z_input_norm_mean, z_input_norm_std,
                    )
                    attn_by_sigma[sigma] = data["attn_weights"]
                    print(f"    mean_return={data['returns'].mean():.1f}  "
                          f"mean_pred_err={data['pred_errors'].mean():.4f}")

                for sigma in args.sigmas:
                    _plot_attention_map(
                        attn_by_sigma[sigma], n_obs, sigma,
                        os.path.join(args.out_dir,
                                     f"{args.noise_factor}_attn_map_s{sigma:.3f}.png"),
                    )

                _plot_obs_attention_trend(
                    attn_by_sigma, n_obs,
                    os.path.join(args.out_dir, f"{args.noise_factor}_attn_obs_trend.png"),
                )

                _plot_attention_entropy_summary(
                    attn_by_sigma, n_obs,
                    os.path.join(args.out_dir, f"{args.noise_factor}_attn_entropy.png"),
                )

    print(f"\n[latent_diagnostics] Done. Results in {args.out_dir}/")


if __name__ == "__main__":
    main()
