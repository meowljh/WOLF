"""Diffuser training entry point — supports three variants.

    ddpm          Baseline flat DDPM (all dimensions treated as ℝ^n)
    flow_matching Variant B: FM + Riemannian geodesics for SO(3) slices
    igso3         Variant A: SM + geometric noise (Lie-algebra Gaussian) for SO(3)

Usage
-----
python -m src.diffuser.train_diffuser \\
    --dataset artifacts/fetch_push/diffuser_data.h5 \\
    --task    fetch_push \\
    --variant flow_matching

Output layout
-------------
artifacts/<task>/diffuser/<variant>/
  ckpt_epoch_<N>.pt      — periodic checkpoint (every --save_freq epochs)
  best.pt                — lowest validation loss so far
  final.pt               — last epoch
  train_log.csv          — (epoch, train_loss, val_loss)
  eval_log.csv           — (epoch, success_rate) written every --eval_freq epochs
  eval_gifs/             — one GIF per eval epoch (first episode of the eval rollout)

FM inference + guidance
-----------------------
After training with --variant flow_matching, use flow_sample() for inference.
PID guidance is supported via the guidance_traj argument (slerp-based for SO(3)):

    from src.diffuser.sampling.flow_sampler import flow_sample
    from src.diffuser.training.manifold_config import get_manifold_config

    model, schedule, variant = load_diffuser("best.pt", return_variant=True)
    manifold_cfg = get_manifold_config(task)
    traj = flow_sample(model, z_obs, manifold_cfg,
                       guidance_traj=target_traj, w=0.3)
"""

from __future__ import annotations

import argparse
import csv
import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, RandomSampler, random_split

from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import ACTION_DIM, Q_DIM, TrajectoryDiffuser
from src.diffuser.modules.joint_token_diffuser import JointTokenDiffuser, make_joint_token_diffuser
from src.diffuser.training.ddpm_loss import ddpm_loss
from src.diffuser.training.flow_matching_loss import fm_loss
from src.diffuser.training.igso3_loss import igso3_loss
from src.diffuser.training.manifold_config import ManifoldTrainingConfig, get_manifold_config
from src.correction.manifold import SO3Component, StateManifold
from src.diffuser.training.so3_normalizer import SO3SliceNormalizer
from src.envs.task_specs import TaskSpec, get_task_spec

VARIANTS = ("ddpm", "flow_matching", "igso3")


# ---------------------------------------------------------------------------
# In-training evaluation helpers
# ---------------------------------------------------------------------------


def _save_gif(frames: list, path: str) -> None:
    try:
        import imageio
        os.makedirs(os.path.dirname(path), exist_ok=True)
        imageio.mimsave(path, frames, fps=25)
    except ImportError:
        print("[eval] imageio not installed — skipping GIF save")


def _run_eval(
    model: TrajectoryDiffuser,
    schedule: NoiseSchedule,
    spec: TaskSpec,
    device: str,
    n_episodes: int,
    variant: str = "ddpm",
    num_inference_steps: int | None = None,
    normalizer_mean: np.ndarray | None = None,
    normalizer_std: np.ndarray | None = None,
    so3_normalizers: list | None = None,
    k_exec: int = 16,
    z_input_normalizer_mean: np.ndarray | None = None,
    z_input_normalizer_std: np.ndarray | None = None,
    prediction_type: str = "x0",
    use_delta_q: bool = False,
    use_relative_goal: bool = False,
) -> tuple[float, float, float, float, list]:
    """Unguided rollout in the clean env.

    Returns:
        (success_rate, mean_return, terminated_rate, truncated_rate, first_ep_frames)

        success_rate    : fraction of episodes where info["is_success"] is True
                          (GoalEnv tasks); always 0.0 for locomotion.
        mean_return     : mean cumulative reward across episodes.
        terminated_rate : fraction that ended via done=True (unhealthy / fell).
        truncated_rate  : fraction that ended via truncated=True (time limit reached).

    Args:
        variant:             "ddpm" / "igso3" → guided_sample (DDPM/DDIM);
                             "flow_matching"   → guided_flow_sample (Euler ODE).
        num_inference_steps: DDIM steps (DDPM only); ignored for flow_matching.
        normalizer_mean/std: Per-dimension Euclidean normalizer; None for old checkpoints.
        so3_normalizers:     Per-SO(3)-slice Lie-algebra normalizers; [] for all-Euclidean tasks.
    """
    import gymnasium as gym
    try:
        import gymnasium_robotics  # noqa: F401  registers Fetch/Shadow/Adroit envs
    except ImportError:
        pass

    if variant == "flow_matching":
        from src.correction.guided_sampler import guided_flow_sample
        from src.diffuser.training.manifold_config import get_manifold_config
        manifold_cfg = get_manifold_config(spec.key)
    else:
        from src.correction.guided_sampler import guided_sample

    env = gym.make(spec.env_id, render_mode="rgb_array")
    lie_zeros = np.zeros(spec.manifold.lie_dim, dtype=np.float32)
    n_success = 0
    total_return = 0.0
    n_terminated = 0
    n_truncated = 0
    first_frames: list = []

    # Pre-compute z normalizer tensors once (avoids repeated device transfers per step).
    z_mean_t = (
        torch.as_tensor(z_input_normalizer_mean, dtype=torch.float32, device=device)
        if z_input_normalizer_mean is not None else None
    )
    z_std_t = (
        torch.as_tensor(z_input_normalizer_std, dtype=torch.float32, device=device)
        if z_input_normalizer_std is not None else None
    )

    _obs_to_z_fn = (
        spec.obs_to_z_relative
        if use_relative_goal and spec.obs_to_z_relative is not None
        else spec.obs_to_z
    )

    def _make_z(obs_dict) -> torch.Tensor:
        z_raw = torch.as_tensor(
            _obs_to_z_fn(obs_dict), dtype=torch.float32, device=device
        ).unsqueeze(0)
        if z_mean_t is not None:
            return (z_raw - z_mean_t) / z_std_t
        return z_raw

    model.eval()
    with torch.no_grad():
        for ep in range(n_episodes):
            obs, _ = env.reset()
            z = _make_z(obs)
            q_hat_prev = None
            frames: list = []
            done = truncated = False

            ep_return = 0.0
            while not (done or truncated):
                if variant == "flow_matching":
                    x = guided_flow_sample(
                        model, z,
                        lie_zeros, spec.manifold, manifold_cfg, q_hat_prev,
                        w=0.0, gamma=0.99,
                        num_steps=100,
                        num_timesteps=schedule.num_timesteps,
                        normalizer_mean=normalizer_mean,
                        normalizer_std=normalizer_std,
                        so3_normalizers=so3_normalizers,
                    )
                else:
                    x = guided_sample(
                        model, schedule, z,
                        lie_zeros, spec.manifold, q_hat_prev,
                        w=0.0, gamma=0.99,
                        num_inference_steps=num_inference_steps,
                        normalizer_mean=normalizer_mean,
                        normalizer_std=normalizer_std,
                        so3_normalizers=so3_normalizers,
                        prediction_type=prediction_type,
                        delta_q_model=use_delta_q,
                    )
                q_hat, actions = model.split(x)
                k_exec = min(k_exec, actions.shape[1])
                for k in range(k_exec):
                    if done or truncated:
                        break
                    if ep == 0:
                        frames.append(env.render())
                    action = actions[0, k].cpu().numpy()
                    obs, reward, done, truncated, info = env.step(action)
                    ep_return += float(reward)
                    z = _make_z(obs)
                q_hat_prev = q_hat[0, k_exec - 1].cpu().numpy()

            total_return += ep_return
            if done:
                n_terminated += 1
            elif truncated:
                n_truncated += 1
            if bool(info.get("is_success", False)):
                n_success += 1
            if ep == 0:
                first_frames = frames

    env.close()
    return (
        n_success / n_episodes,
        total_return / n_episodes,
        n_terminated / n_episodes,
        n_truncated / n_episodes,
        first_frames,
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class TrajectoryWindowDataset(Dataset):
    """Slides length-H (q, action) windows out of an HDF5 file written by
    data_collection/writer.py, never crossing an episode boundary.
    Each window is paired with z_t from its first step.

    Args:
        use_delta_q: If True, the q-slice of each window is replaced with Δq
            (per-step joint motion), computed on-the-fly from stored absolute q.
            For tasks with SO(3) components (e.g. Ant), uses the Lie-algebra Log
            map so the output lives in ℝ^lie_dim (all Euclidean).
            For all-Euclidean tasks the result is identical to flat subtraction.
        state_manifold: TaskSpec.manifold for the task.  Required when
            use_delta_q=True and the task has SO(3) components (ambient_dim ≠
            lie_dim); otherwise optional.
    """

    def __init__(
        self,
        h5_path: str,
        horizon: int,
        manifold_cfg: ManifoldTrainingConfig | None = None,
        use_delta_q: bool = False,
        state_manifold: StateManifold | None = None,
    ):
        self.horizon = horizon
        self.use_delta_q = use_delta_q
        self.state_manifold = state_manifold
        # SO3-aware delta_q when the task has SO(3) components
        self._has_so3 = state_manifold is not None and state_manifold.has_so3
        with h5py.File(h5_path, "r") as f:
            self.q = f["q"][:]
            self.z = f["z"][:]
            self.actions = f["actions"][:]
            episode_id = f["episode_id"][:]

        # Filter to success episodes only using the companion meta CSV.
        meta_path = h5_path.replace(".h5", "_meta.csv")
        success_ids: set[int] = set()
        if os.path.exists(meta_path):
            import csv as _csv
            with open(meta_path, newline="") as fcsv:
                reader = _csv.DictReader(fcsv)
                success_ids = {int(row["episode_id"]) for row in reader if row["success"] == "1"}

        # With delta_q, each window needs q[i+H] (one extra step ahead).
        extra = 1 if use_delta_q else 0
        n = len(episode_id)
        if success_ids:
            self.starts = [
                i
                for i in range(n - horizon - extra + 1)
                if episode_id[i] == episode_id[i + horizon - 1 + extra]
                and episode_id[i] in success_ids
            ]
        else:
            self.starts = [
                i
                for i in range(n - horizon - extra + 1)
                if episode_id[i] == episode_id[i + horizon - 1 + extra]
            ]

        # Compute normalizer statistics from success-filtered steps only.
        success_mask = np.zeros(n, dtype=bool)
        for i in self.starts:
            success_mask[i : i + horizon] = True

        if use_delta_q:
            # Approximate dq stats from consecutive success steps.
            # A few inter-episode boundary diffs are included but are sparse
            # and do not meaningfully bias mean/std estimates.
            q_suc = self.q[success_mask]
            if self._has_so3:
                # Manifold-aware delta_q: Log map for SO(3) → ℝ^lie_dim (Euclidean)
                dq_suc = state_manifold.compute_delta_q_batch(
                    q_suc[1:], q_suc[:-1]
                )  # (N-1, lie_dim)
            else:
                dq_suc = q_suc[1:] - q_suc[:-1]  # (N-1, ambient_dim)
            act_suc = self.actions[success_mask][:-1]  # (N-1, action_dim)
            all_x = np.concatenate([dq_suc, act_suc], axis=-1).astype(np.float32)
        else:
            all_x = np.concatenate(
                [self.q[success_mask], self.actions[success_mask]], axis=-1
            ).astype(np.float32)

        # Euclidean normalizer: zero-mean, unit-std per dimension.
        # std floored at 1.0 for near-constant dims (std < 0.01, e.g. gripper_state
        # in FetchReach) so those dims stay near zero rather than being amplified.
        # SO(3) dims are set to mean=0, std=1 here (identity) — they are handled
        # separately by SO3SliceNormalizer below.
        self.mean: np.ndarray = all_x.mean(axis=0).astype(np.float32)
        raw_std = all_x.std(axis=0)
        self.std: np.ndarray = np.where(raw_std < 0.01, 1.0, raw_std).astype(np.float32)

        # Build SO(3) Lie-algebra normalizers (one per quaternion slice).
        # Skip when use_delta_q=True: the Lie-algebra output of compute_delta_q_batch
        # is fully Euclidean (ℝ³ per SO3 component), so no special normalizer is needed.
        self.so3_normalizers: list[SO3SliceNormalizer] = []
        if manifold_cfg is not None and manifold_cfg.has_so3 and not use_delta_q:
            self.so3_normalizers = SO3SliceNormalizer.build_list(all_x, manifold_cfg)
            for n in self.so3_normalizers:
                sl = n.step_slice
                self.mean[sl] = 0.0
                self.std[sl] = 1.0  # Euclidean step is identity; SO3 norm handles it

        # Z normalizer: normalize the conditioning observation z_t to zero-mean / unit-std.
        # Raw z_t has large absolute offsets (e.g. grip_pos ≈ [1.31, 0.75, 0.54]) that mask
        # the small goal-direction signal (desired_goal - grip_pos ≈ ±0.15), making it hard
        # for obs_proj to learn goal conditioning.  After normalization both components are
        # centered and have unit variance, matching the scale of the normalized trajectory.
        all_z = self.z[success_mask].astype(np.float32)
        self.z_mean: np.ndarray = all_z.mean(axis=0)
        z_raw_std = all_z.std(axis=0)
        self.z_std: np.ndarray = np.where(z_raw_std < 0.01, 1.0, z_raw_std).astype(np.float32)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        i = self.starts[idx]
        h = self.horizon
        if self.use_delta_q:
            if self._has_so3:
                # Manifold-aware Δq: Log map for SO(3) → output ∈ ℝ^lie_dim
                q_data = self.state_manifold.compute_delta_q_batch(
                    self.q[i + 1 : i + h + 1], self.q[i : i + h]
                )
            else:
                q_data = self.q[i + 1 : i + h + 1] - self.q[i : i + h]
        else:
            q_data = self.q[i : i + h]
        x0 = np.concatenate(
            [q_data, self.actions[i : i + h]], axis=-1
        ).astype(np.float32)  # (H, step_dim)

        # Step 1: Euclidean normalize (identity for SO(3) dims: mean=0, std=1)
        x0 = (x0 - self.mean) / self.std

        # Step 2: Lie-algebra normalize each SO(3) slice
        for n in self.so3_normalizers:
            sl = n.step_slice
            x0[:, sl] = n.normalize_np(x0[:, sl])  # (H, 4) → (H, 4) unit quats

        z_t = (self.z[i].astype(np.float32) - self.z_mean) / self.z_std
        return torch.from_numpy(x0).float(), torch.from_numpy(z_t).float()


# ---------------------------------------------------------------------------
# Loss dispatch
# ---------------------------------------------------------------------------


def _make_loss_fn(
    variant: str,
    schedule: NoiseSchedule,
    manifold_cfg: ManifoldTrainingConfig,
    num_timesteps: int,
    prediction_type: str = "x0",
):
    """Returns a unified (model, x0, z_t) → scalar loss callable."""
    if variant == "flow_matching":
        def loss_fn(model, x0, z_t):
            return fm_loss(model, x0, z_t, manifold_cfg, num_timesteps=num_timesteps)
    elif variant == "igso3":
        def loss_fn(model, x0, z_t):
            return igso3_loss(model, schedule, x0, z_t, manifold_cfg)
    else:  # ddpm
        def loss_fn(model, x0, z_t):
            return ddpm_loss(model, schedule, x0, z_t, manifold_cfg, prediction_type=prediction_type)
    return loss_fn


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def _save_checkpoint(
    model,
    cfg: dict,
    epoch: int,
    args: argparse.Namespace,
    q_ambient_dim: int,
    action_dim: int,
    obs_dim: int,
    path: str,
    normalizer_mean: np.ndarray | None = None,
    normalizer_std: np.ndarray | None = None,
    so3_normalizers: list[SO3SliceNormalizer] | None = None,
    z_input_normalizer_mean: np.ndarray | None = None,
    z_input_normalizer_std: np.ndarray | None = None,
    prediction_type: str = "x0",
    use_delta_q: bool = False,
    use_cross_attn: bool = False,
    use_relative_goal: bool = False,
    model_type: str = "trajectory",
) -> None:
    torch.save(
        {
            "variant": args.variant,
            "model_type": model_type,
            "task": getattr(args, "task", ""),
            "prediction_type": prediction_type,
            "use_delta_q": use_delta_q,
            "use_cross_attn": use_cross_attn,
            "use_relative_goal": use_relative_goal,
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "horizon": cfg["horizon"],
            "obs_dim": obs_dim,
            "q_ambient_dim": q_ambient_dim,
            "action_dim": action_dim,
            "hidden_dim": cfg.get("hidden_dim", 256),
            "depth": cfg.get("depth", 4),
            "num_heads": cfg.get("num_heads", 4),
            "n_obs_tokens": cfg.get("n_obs_tokens", 1),
            "condition_on_success": cfg.get("condition_on_success", False),
            "num_diffusion_timesteps": cfg.get("num_diffusion_timesteps", 1000),
            "noise_schedule": cfg.get("noise_schedule", "cosine"),
            "normalizer_mean": normalizer_mean.tolist() if normalizer_mean is not None else None,
            "normalizer_std": normalizer_std.tolist() if normalizer_std is not None else None,
            "so3_normalizers": (
                [n.to_dict() for n in so3_normalizers]
                if so3_normalizers else []
            ),
            "z_input_normalizer_mean": z_input_normalizer_mean.tolist() if z_input_normalizer_mean is not None else None,
            "z_input_normalizer_std":  z_input_normalizer_std.tolist()  if z_input_normalizer_std  is not None else None,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def train_diffuser(args: argparse.Namespace) -> str:
    """Trains a diffuser with the chosen variant.  Returns the final checkpoint path."""
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve hyper-parameters (CLI flags override config)
    num_epochs = args.num_epochs or cfg.get("num_epochs", 100)
    lr = args.lr or cfg.get("lr", 3e-4)
    batch_size = cfg.get("batch_size", 256)
    save_freq = args.save_freq or cfg.get("save_freq", 10)
    eval_freq = args.eval_freq if args.eval_freq is not None else save_freq
    eval_episodes = args.eval_episodes
    eval_ddpm_steps = args.eval_ddpm_steps  # None → full DDPM; int → DDIM
    num_diffusion_timesteps = cfg.get("num_diffusion_timesteps", 1000)
    horizon = args.horizon if args.horizon is not None else cfg.get("horizon", 32)
    cfg["horizon"] = horizon  # propagate to _save_checkpoint
    prediction_type = cfg.get("prediction_type", "x0")  # "x0" (default) or "eps"

    # ── Task spec (needed for state_manifold, eval, and output path) ──────────
    spec = get_task_spec(args.task)

    # ── Manifold config (needed for both normalizer and loss) ────────────────
    manifold_cfg = get_manifold_config(args.task)

    use_delta_q: bool = getattr(args, "delta_q", False)
    use_cross_attn: bool = getattr(args, "use_cross_attn", False)
    # Read use_relative_goal from HDF5 attrs (set during data collection).
    # CLI flag --relative_goal overrides the stored value.
    with h5py.File(args.dataset, "r") as _f:
        _stored_rg = bool(_f.attrs.get("use_relative_goal", False))
    use_relative_goal: bool = getattr(args, "relative_goal", False) or _stored_rg

    model_type: str = getattr(args, "model_type", "trajectory")

    # Output directory — append suffixes for arch variants
    arch_suffix = ""
    if use_cross_attn:
        arch_suffix += "_cross"
    if model_type == "joint_token":
        arch_suffix += "_jt"
    if use_relative_goal:
        print(f"[train_diffuser] relative goal conditioning enabled (desired_goal - achieved_goal)")

    output_dir = args.output_dir or os.path.join(
        spec.paths.diffuser_dir, args.variant + arch_suffix
    )
    os.makedirs(output_dir, exist_ok=True)

    # ── Dataset ──────────────────────────────────────────────────────────────
    full_dataset = TrajectoryWindowDataset(
        args.dataset, horizon, manifold_cfg=manifold_cfg, use_delta_q=use_delta_q,
        state_manifold=spec.manifold,
    )
    if len(full_dataset) == 0:
        raise RuntimeError(f"Dataset has no valid windows (horizon={horizon}): {args.dataset}")

    normalizer_mean: np.ndarray = full_dataset.mean  # (step_dim,) float32
    normalizer_std: np.ndarray = full_dataset.std    # (step_dim,) float32
    so3_normalizers: list[SO3SliceNormalizer] = full_dataset.so3_normalizers
    z_input_normalizer_mean: np.ndarray = full_dataset.z_mean  # (obs_dim,) float32
    z_input_normalizer_std: np.ndarray  = full_dataset.z_std   # (obs_dim,) float32
    print(
        f"[normalizer] mean={np.round(normalizer_mean, 4).tolist()}  "
        f"std={np.round(normalizer_std, 4).tolist()}"
    )
    print(
        f"[z_input_normalizer] mean={np.round(z_input_normalizer_mean, 4).tolist()}  "
        f"std={np.round(z_input_normalizer_std, 4).tolist()}"
    )
    if so3_normalizers:
        for n in so3_normalizers:
            print(
                f"[so3_norm] slice=[{n.slice_start}:{n.slice_stop}]  "
                f"convention={n.convention}  "
                f"q_bar={np.round(n.q_bar, 4).tolist()}  "
                f"sigma={np.round(n.sigma_lie, 4).tolist()}"
            )

    val_size = max(1, int(0.05 * len(full_dataset)))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    max_windows = getattr(args, "max_windows_per_epoch", None)
    if max_windows is not None and max_windows < len(train_ds):
        train_sampler = RandomSampler(train_ds, replacement=False, num_samples=max_windows)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=train_sampler, drop_last=True, num_workers=0
        )
        effective_windows = max_windows
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0
        )
        effective_windows = len(train_ds)
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0
    )

    # ── Model dimensions (read from HDF5 attrs, fall back to Fetch defaults) ─
    with h5py.File(args.dataset, "r") as f:
        obs_dim = int(f.attrs["z_dim"])
        q_ambient_dim = int(f.attrs.get("q_ambient_dim", Q_DIM))
        action_dim = int(f.attrs.get("action_dim", ACTION_DIM))

    # When delta_q + SO(3) task: model operates in Lie algebra space (lie_dim < ambient_dim).
    # Override q_ambient_dim so step_dim = lie_dim + action_dim.
    if use_delta_q and spec.manifold.has_so3:
        q_ambient_dim = spec.manifold.lie_dim

    # ── Loss ─────────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    schedule = NoiseSchedule(
        num_timesteps=num_diffusion_timesteps,
        schedule=cfg.get("noise_schedule", "cosine"),
    )
    for attr in ("alphas", "alpha_bars", "betas"):
        setattr(schedule, attr, getattr(schedule, attr).to(device))

    loss_fn = _make_loss_fn(args.variant, schedule, manifold_cfg, num_diffusion_timesteps, prediction_type)

    # ── Model ─────────────────────────────────────────────────────────────────
    if model_type == "joint_token":
        model = make_joint_token_diffuser(
            task_key=args.task,
            horizon=horizon,
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=cfg.get("hidden_dim", 256),
            depth=cfg.get("depth", 4),
            num_heads=cfg.get("num_heads", 4),
            n_obs_tokens=cfg.get("n_obs_tokens", 4),
        ).to(device)
    else:
        model = TrajectoryDiffuser(
            horizon=horizon,
            obs_dim=obs_dim,
            q_ambient_dim=q_ambient_dim,
            action_dim=action_dim,
            hidden_dim=cfg.get("hidden_dim", 256),
            depth=cfg.get("depth", 4),
            num_heads=cfg.get("num_heads", 4),
            n_obs_tokens=cfg.get("n_obs_tokens", 1),
            use_cross_attn=use_cross_attn,
            condition_on_success=cfg.get("condition_on_success", False),
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(
        f"[{args.variant}{arch_suffix}] task={args.task}  "
        f"dataset={len(full_dataset):,} windows  "
        f"train/epoch={effective_windows:,}  "
        f"model={sum(p.numel() for p in model.parameters()):,} params  "
        f"device={device}  prediction_type={prediction_type}  "
        f"cross_attn={use_cross_attn}"
    )

    # ── CSV logs ──────────────────────────────────────────────────────────────
    log_path = os.path.join(output_dir, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss"])

    eval_log_path = os.path.join(output_dir, "eval_log.csv")
    with open(eval_log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "success_rate", "mean_return", "terminated_rate", "truncated_rate"])

    eval_gif_dir = os.path.join(output_dir, "eval_gifs")

    best_val_loss = float("inf")

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(1, num_epochs + 1):
        # --- train ---
        model.train()
        total_loss, n_batches = 0.0, 0
        for x0, z_t in train_loader:
            x0, z_t = x0.to(device), z_t.to(device)
            loss = loss_fn(model, x0, z_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        train_loss = total_loss / max(n_batches, 1)

        # --- validate ---
        model.eval()
        val_total, val_n = 0.0, 0
        with torch.no_grad():
            for x0, z_t in val_loader:
                x0, z_t = x0.to(device), z_t.to(device)
                val_total += loss_fn(model, x0, z_t).item()
                val_n += 1
        val_loss = val_total / max(val_n, 1)

        print(
            f"[{args.variant}] epoch {epoch:4d}/{num_epochs}  "
            f"train={train_loss:.5f}  val={val_loss:.5f}"
        )
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}"])

        # --- best checkpoint ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint(
                model, cfg, epoch, args, q_ambient_dim, action_dim, obs_dim,
                os.path.join(output_dir, "best.pt"),
                normalizer_mean=normalizer_mean,
                normalizer_std=normalizer_std,
                so3_normalizers=so3_normalizers,
                z_input_normalizer_mean=z_input_normalizer_mean,
                z_input_normalizer_std=z_input_normalizer_std,
                prediction_type=prediction_type,
                use_delta_q=use_delta_q,
                use_cross_attn=use_cross_attn,
                use_relative_goal=use_relative_goal,
                model_type=model_type,
            )

        # --- periodic checkpoint ---
        if epoch % save_freq == 0:
            _save_checkpoint(
                model, cfg, epoch, args, q_ambient_dim, action_dim, obs_dim,
                os.path.join(output_dir, f"ckpt_epoch_{epoch:04d}.pt"),
                normalizer_mean=normalizer_mean,
                normalizer_std=normalizer_std,
                so3_normalizers=so3_normalizers,
                z_input_normalizer_mean=z_input_normalizer_mean,
                z_input_normalizer_std=z_input_normalizer_std,
                prediction_type=prediction_type,
                use_delta_q=use_delta_q,
                use_cross_attn=use_cross_attn,
                use_relative_goal=use_relative_goal,
                model_type=model_type,
            )

        # --- in-training eval ---
        if eval_freq > 0 and epoch % eval_freq == 0:
            success_rate, mean_return, term_rate, trunc_rate, frames = _run_eval(
                model, schedule, spec, device,
                n_episodes=eval_episodes,
                variant=args.variant,
                num_inference_steps=eval_ddpm_steps,
                normalizer_mean=normalizer_mean,
                normalizer_std=normalizer_std,
                so3_normalizers=so3_normalizers,
                k_exec=args.eval_k_exec,
                z_input_normalizer_mean=z_input_normalizer_mean,
                z_input_normalizer_std=z_input_normalizer_std,
                prediction_type=prediction_type,
                use_delta_q=use_delta_q,
                use_relative_goal=use_relative_goal,
            )
            with open(eval_log_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    epoch,
                    f"{success_rate:.4f}",
                    f"{mean_return:.2f}",
                    f"{term_rate:.3f}",
                    f"{trunc_rate:.3f}",
                ])
            if frames:
                _save_gif(
                    frames,
                    os.path.join(eval_gif_dir, f"epoch_{epoch:04d}.gif"),
                )
            print(
                f"[{args.variant}] eval  epoch {epoch:4d}  "
                f"mean_return={mean_return:.1f}  "
                f"terminated={term_rate:.2f}  truncated={trunc_rate:.2f}  "
                f"success_rate={success_rate:.3f}  ({eval_episodes} eps)"
            )
            model.train()

    # --- final checkpoint ---
    final_path = os.path.join(output_dir, "final.pt")
    _save_checkpoint(
        model, cfg, num_epochs, args, q_ambient_dim, action_dim, obs_dim, final_path,
        normalizer_mean=normalizer_mean,
        normalizer_std=normalizer_std,
        so3_normalizers=so3_normalizers,
        z_input_normalizer_mean=z_input_normalizer_mean,
        z_input_normalizer_std=z_input_normalizer_std,
        prediction_type=prediction_type,
        use_delta_q=use_delta_q,
        use_cross_attn=use_cross_attn,
        use_relative_goal=use_relative_goal,
        model_type=model_type,
    )
    print(
        f"[{args.variant}] Done.  final→{final_path}  "
        f"best_val={best_val_loss:.5f}  log→{log_path}"
    )
    return final_path


# ---------------------------------------------------------------------------
# Load helper (used by correction/controller.py and evaluation scripts)
# ---------------------------------------------------------------------------


def load_diffuser(
    checkpoint_path: str,
    device: str = "cpu",
    return_variant: bool = False,
    return_normalizer: bool = False,
):
    """Load a trained diffuser checkpoint.

    Compatible with both old format (no variant/q_ambient_dim/action_dim keys)
    and the new format written by this script.

    Args:
        checkpoint_path:   Path to a .pt file saved by train_diffuser.
        device:            Torch device string.
        return_variant:    If True, include variant_str in the return tuple.
        return_normalizer: If True, include (normalizer_mean, normalizer_std) arrays.
                           Either may be None if the checkpoint pre-dates normalization.

    Returns:
        Base: (model, schedule)
        return_variant:    (model, schedule, variant)
        return_normalizer: (model, schedule, normalizer_mean, normalizer_std)
        both:              (model, schedule, variant, normalizer_mean, normalizer_std)
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    _model_type = ckpt.get("model_type", "trajectory")
    if _model_type == "joint_token":
        task_key = ckpt.get("task", "")
        model = make_joint_token_diffuser(
            task_key=task_key,
            horizon=ckpt["horizon"],
            obs_dim=ckpt["obs_dim"],
            action_dim=ckpt.get("action_dim", ACTION_DIM),
            hidden_dim=ckpt["hidden_dim"],
            depth=ckpt["depth"],
            num_heads=ckpt["num_heads"],
            n_obs_tokens=ckpt.get("n_obs_tokens", 4),
        )
    else:
        model = TrajectoryDiffuser(
            horizon=ckpt["horizon"],
            obs_dim=ckpt["obs_dim"],
            q_ambient_dim=ckpt.get("q_ambient_dim", Q_DIM),
            action_dim=ckpt.get("action_dim", ACTION_DIM),
            hidden_dim=ckpt["hidden_dim"],
            depth=ckpt["depth"],
            num_heads=ckpt["num_heads"],
            n_obs_tokens=ckpt.get("n_obs_tokens", 1),
            use_cross_attn=ckpt.get("use_cross_attn", False),
            condition_on_success=ckpt.get("condition_on_success", False),
        )
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.to(device).eval()
    schedule = NoiseSchedule(
        num_timesteps=ckpt["num_diffusion_timesteps"],
        schedule=ckpt["noise_schedule"],
    )
    _nm = ckpt.get("normalizer_mean", None)
    _ns = ckpt.get("normalizer_std", None)
    norm_mean = np.array(_nm, dtype=np.float32) if _nm is not None else None
    norm_std  = np.array(_ns, dtype=np.float32) if _ns is not None else None
    so3_norms: list[SO3SliceNormalizer] = [
        SO3SliceNormalizer.from_dict(d) for d in ckpt.get("so3_normalizers", [])
    ]
    _zm = ckpt.get("z_input_normalizer_mean", None)
    _zs = ckpt.get("z_input_normalizer_std",  None)
    z_input_norm_mean = np.array(_zm, dtype=np.float32) if _zm is not None else None
    z_input_norm_std  = np.array(_zs, dtype=np.float32) if _zs is not None else None
    prediction_type = ckpt.get("prediction_type", "eps")  # old ckpts default to eps
    use_relative_goal = bool(ckpt.get("use_relative_goal", False))
    if return_variant and return_normalizer:
        return model, schedule, ckpt.get("variant", "ddpm"), norm_mean, norm_std, so3_norms, z_input_norm_mean, z_input_norm_std, prediction_type
    if return_variant:
        return model, schedule, ckpt.get("variant", "ddpm")
    if return_normalizer:
        return model, schedule, norm_mean, norm_std, so3_norms, z_input_norm_mean, z_input_norm_std, prediction_type
    return model, schedule


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train WOLF diffuser (ddpm / flow_matching / igso3)"
    )
    parser.add_argument(
        "--dataset", required=True,
        help="Path to .h5 dataset from src.data_collection.collect_diffuser_dataset"
    )
    parser.add_argument(
        "--task", required=True,
        help="Task name (e.g. fetch_push).  Determines manifold config and output dir."
    )
    parser.add_argument(
        "--variant", default="ddpm", choices=VARIANTS,
        help="Training variant: ddpm (baseline) | flow_matching (Variant B) | igso3 (Variant A)"
    )
    parser.add_argument(
        "--config", default="src/configs/diffuser/default.yaml",
        help="YAML config for architecture and base training hyper-parameters"
    )
    parser.add_argument(
        "--output_dir", default=None,
        help="Override default output dir (artifacts/<task>/diffuser/<variant>/)"
    )
    parser.add_argument(
        "--num_epochs", type=int, default=None,
        help="Override num_epochs from config"
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override learning rate from config"
    )
    parser.add_argument(
        "--save_freq", type=int, default=None,
        help="Save a periodic checkpoint every N epochs (default 10)"
    )
    parser.add_argument(
        "--eval_freq", type=int, default=None,
        help="Run env rollout eval every N epochs (default: same as save_freq). 0 = disabled."
    )
    parser.add_argument(
        "--eval_episodes", type=int, default=10,
        help="Number of episodes per in-training eval (default 10)"
    )
    parser.add_argument(
        "--eval_ddpm_steps", type=int, default=50,
        help="DDIM steps for in-training eval (default 50; use None/0 for full DDPM-1000). "
             "50 steps is ~20x faster than full DDPM with minimal quality degradation."
    )
    parser.add_argument(
        "--eval_k_exec", type=int, default=16,
        help="Actions to execute per plan during in-training eval (default 16 = H/2 for horizon=32)"
    )
    parser.add_argument(
        "--horizon", type=int, default=None,
        help="Override planning horizon H from config (e.g. --horizon 16 for FetchReach)"
    )
    parser.add_argument(
        "--max_windows_per_epoch", type=int, default=None,
        help="Cap the number of training windows sampled per epoch via RandomSampler "
             "(default: None = full dataset). Useful for large locomotion datasets (e.g. 500000)."
    )
    parser.add_argument(
        "--delta_q", action="store_true", default=False,
        help="Train with Δq (joint motion) representation instead of absolute q. "
             "Each window's q-slice becomes q[t+1]-q[t], computed on-the-fly from "
             "the stored absolute q. Recommended for locomotion tasks.",
    )
    parser.add_argument(
        "--relative_goal", action="store_true", default=False,
        help="Override: treat goal as (desired_goal - achieved_goal) in z. "
             "Normally auto-detected from HDF5 attrs written at collection time.",
    )
    parser.add_argument(
        "--use_cross_attn", action="store_true", default=False,
        help="Use cross-attention for goal conditioning instead of token prepend. "
             "Goal tokens become K/V; trajectory tokens become Q. "
             "Output dir gets a '_cross' suffix (e.g. ddpm_cross, flow_matching_cross).",
    )
    parser.add_argument(
        "--model_type", default="trajectory", choices=["trajectory", "joint_token"],
        help="Model architecture: 'trajectory' (default, flat H tokens) or "
             "'joint_token' (per-joint SO(3) tokens, SMPL-like representation). "
             "joint_token requires a KinematicsConfig registered for the task. "
             "Output dir gets a '_jt' suffix when joint_token is used.",
    )
    args = parser.parse_args()
    if args.eval_ddpm_steps == 0:
        args.eval_ddpm_steps = None  # sentinel: use full DDPM
    train_diffuser(args)
