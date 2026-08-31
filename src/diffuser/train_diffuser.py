"""Entry point for the diffuser's training (WOLF README Section 5): the single loss
in the entire system,

    L_diff = E[|| eps - eps_theta(x_tau, tau, z_t) ||^2]

computed on the successful-episode-only dataset from `data_collection/`. No
disruption data anywhere in this file.
"""

from __future__ import annotations

import argparse
import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import ACTION_DIM, Q_DIM, TrajectoryDiffuser


class TrajectoryWindowDataset(Dataset):
    """Slides length-`horizon` (q, action) windows out of an HDF5 file written by
    `data_collection/writer.py`, never crossing an episode boundary (`episode_id`).
    Each window is paired with z_t from its first step (README Section 3.1)."""

    def __init__(self, h5_path: str, horizon: int):
        self.horizon = horizon
        with h5py.File(h5_path, "r") as f:
            self.q = f["q"][:]
            self.z = f["z"][:]
            self.actions = f["actions"][:]
            episode_id = f["episode_id"][:]
        # valid window start indices: horizon consecutive steps, same episode throughout.
        self.starts = [
            i
            for i in range(len(episode_id) - horizon + 1)
            if episode_id[i] == episode_id[i + horizon - 1]
        ]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        i = self.starts[idx]
        h = self.horizon
        x0 = np.concatenate([self.q[i : i + h], self.actions[i : i + h]], axis=-1)  # (H, STEP_DIM)
        z_t = self.z[i]  # (z_dim,) - conditioning from the window's first step
        return torch.from_numpy(x0).float(), torch.from_numpy(z_t).float()


def diffusion_loss(
    model: TrajectoryDiffuser, schedule: NoiseSchedule, x0: torch.Tensor, z_t: torch.Tensor
) -> torch.Tensor:
    """L_diff (README Section 5). `x0` is a clean (batch, horizon, STEP_DIM) window
    sliced from the dataset; `z_t` is the observation at the window's start step."""
    batch = x0.shape[0]
    device = x0.device
    tau = torch.randint(0, schedule.num_timesteps, (batch,), device=device)
    alpha_bar_tau = schedule.alpha_bars.to(device)[tau].view(batch, 1, 1)

    eps = torch.randn_like(x0)
    x_tau = torch.sqrt(alpha_bar_tau) * x0 + torch.sqrt(1 - alpha_bar_tau) * eps

    eps_pred = model(x_tau, tau, z_t)
    return F.mse_loss(eps_pred, eps)


def train_diffuser(dataset_path: str, config_path: str, output_dir: str) -> str:
    """Trains the diffuser on one task's successful-episode dataset (`h5py.File` from
    `data_collection/writer.py`). Returns the saved checkpoint path."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    horizon = cfg["horizon"]
    dataset = TrajectoryWindowDataset(dataset_path, horizon)
    loader = DataLoader(dataset, batch_size=cfg.get("batch_size", 256), shuffle=True, drop_last=True)

    with h5py.File(dataset_path, "r") as f:
        obs_dim = f.attrs["z_dim"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TrajectoryDiffuser(
        horizon=horizon,
        obs_dim=obs_dim,
        hidden_dim=cfg.get("hidden_dim", 256),
        depth=cfg.get("depth", 4),
        num_heads=cfg.get("num_heads", 4),
        condition_on_success=cfg.get("condition_on_success", False),
    ).to(device)
    schedule = NoiseSchedule(
        num_timesteps=cfg.get("num_diffusion_timesteps", 1000),
        schedule=cfg.get("noise_schedule", "cosine"),
    )
    schedule.alphas = schedule.alphas.to(device)
    schedule.alpha_bars = schedule.alpha_bars.to(device)
    schedule.betas = schedule.betas.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 3e-4))
    num_epochs = cfg.get("num_epochs", 100)

    for epoch in range(num_epochs):
        total_loss, n_batches = 0.0, 0
        for x0, z_t in loader:
            x0, z_t = x0.to(device), z_t.to(device)
            loss = diffusion_loss(model, schedule, x0, z_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        print(f"epoch {epoch + 1}/{num_epochs}: L_diff = {total_loss / max(n_batches, 1):.5f}")

    os.makedirs(output_dir, exist_ok=True)
    task_name = os.path.splitext(os.path.basename(dataset_path))[0]
    checkpoint_path = os.path.join(output_dir, f"{task_name}.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "horizon": horizon,
            "obs_dim": obs_dim,
            "hidden_dim": cfg.get("hidden_dim", 256),
            "depth": cfg.get("depth", 4),
            "num_heads": cfg.get("num_heads", 4),
            "condition_on_success": cfg.get("condition_on_success", False),
            "num_diffusion_timesteps": cfg.get("num_diffusion_timesteps", 1000),
            "noise_schedule": cfg.get("noise_schedule", "cosine"),
        },
        checkpoint_path,
    )
    return checkpoint_path


def load_diffuser(checkpoint_path: str, device: str = "cpu") -> tuple[TrajectoryDiffuser, NoiseSchedule]:
    """Loads a checkpoint saved by `train_diffuser`. Used by
    `correction/controller.py` and `evaluation/*.py` - the only place a trained
    diffuser is read back from disk."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = TrajectoryDiffuser(
        horizon=ckpt["horizon"],
        obs_dim=ckpt["obs_dim"],
        hidden_dim=ckpt["hidden_dim"],
        depth=ckpt["depth"],
        num_heads=ckpt["num_heads"],
        condition_on_success=ckpt["condition_on_success"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    schedule = NoiseSchedule(
        num_timesteps=ckpt["num_diffusion_timesteps"], schedule=ckpt["noise_schedule"]
    )
    return model, schedule


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="e.g. ./datasets/diffuser_reach.h5")
    parser.add_argument("--config", type=str, default="src/configs/diffuser/default.yaml")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/diffuser")
    args = parser.parse_args()
    train_diffuser(args.dataset, args.config, args.output_dir)
