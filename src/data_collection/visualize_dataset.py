"""Visualize successful training episodes from the diffuser HDF5 dataset as GIFs.

Reads the companion meta CSV to report collection statistics (all attempted
episodes), then replays stored actions for successful episodes.

IMPORTANT: replay starts from env.reset() (a fresh random initial position),
NOT the original collection state. So the robot will not necessarily succeed
in the replay — the GIFs show action style and goal placement, not success
reproduction. Use the meta CSV stats to assess expert policy quality.

Usage
-----
python -m src.data_collection.visualize_dataset --task fetch_reach
python -m src.data_collection.visualize_dataset --task fetch_pick_and_place --n_episodes 20
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from src.envs.task_specs import TASK_SPECS, get_task_spec


def _load_meta_csv(csv_path: str) -> tuple[set[int], int, int]:
    """Returns (successful_episode_ids, n_success, n_total)."""
    success_ids: set[int] = set()
    n_total = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            n_total += 1
            if int(row["success"]) == 1:
                success_ids.add(int(row["episode_id"]))
    return success_ids, len(success_ids), n_total


def _build_episode_index(ep_ids: np.ndarray) -> list[tuple[int, int, int]]:
    """Returns (start, end, episode_id) triples for each contiguous block."""
    boundaries = np.concatenate([[0], np.where(np.diff(ep_ids) != 0)[0] + 1, [len(ep_ids)]])
    return [
        (int(boundaries[i]), int(boundaries[i + 1]), int(ep_ids[boundaries[i]]))
        for i in range(len(boundaries) - 1)
    ]


def visualize(args: argparse.Namespace) -> None:
    import h5py
    import gymnasium as gym
    try:
        import gymnasium_robotics  # noqa: F401
    except ImportError:
        pass

    try:
        import imageio
    except ImportError:
        raise RuntimeError("imageio is required — pip install imageio[ffmpeg]")

    spec = get_task_spec(args.task)
    dataset_path = args.dataset or spec.paths.dataset_h5

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    # ── Meta CSV: collection statistics ─────────────────────────────────────
    meta_csv_path = dataset_path.replace(".h5", "_meta.csv")
    success_ids_csv: set[int] | None = None

    if os.path.exists(meta_csv_path):
        success_ids_csv, n_success_csv, n_total_csv = _load_meta_csv(meta_csv_path)
        rate = 100.0 * n_success_csv / n_total_csv if n_total_csv else 0.0
        print(
            f"[{args.task}] Expert policy collection stats:\n"
            f"  Total attempted : {n_total_csv}\n"
            f"  Succeeded       : {n_success_csv}\n"
            f"  Success rate    : {rate:.1f}%"
        )
        if rate < 80.0:
            print(
                f"  WARNING: success rate below 80%. Consider retraining the SAC policy\n"
                f"  before collecting the diffuser dataset for better demonstration quality."
            )
    else:
        print(f"[{args.task}] meta CSV not found at {meta_csv_path} — skipping collection stats")

    # ── HDF5: all stored episodes are successful by construction ────────────
    with h5py.File(dataset_path, "r") as f:
        actions_all  = f["actions"][:]     # (N, action_dim)
        z_all        = f["z"][:]           # (N, z_dim)
        ep_ids_raw   = f["episode_id"][:]  # (N,)
        init_qpos_all = f["init_qpos"][:] if "init_qpos" in f else None  # (n_ep, nq)
        init_qvel_all = f["init_qvel"][:] if "init_qvel" in f else None  # (n_ep, nv)

    raw_slices = _build_episode_index(ep_ids_raw)  # list of (s, e, eid)

    # Keep original HDF5 index alongside slice info so we can index init_qpos_all
    # ep_slices_indexed: list of (h5_ep_idx, s, e, eid)
    if success_ids_csv is not None:
        before = len(raw_slices)
        ep_slices_indexed = [
            (i, s, e, eid) for i, (s, e, eid) in enumerate(raw_slices)
            if eid in success_ids_csv
        ]
        if len(ep_slices_indexed) < before:
            print(f"  Note: {before - len(ep_slices_indexed)} HDF5 episodes not in CSV success set (filtered)")
    else:
        ep_slices_indexed = [(i, s, e, eid) for i, (s, e, eid) in enumerate(raw_slices)]

    has_init_state = init_qpos_all is not None and init_qvel_all is not None
    if has_init_state:
        print("  Initial MuJoCo state (qpos/qvel) found -- replay will be faithful to collection.")
    else:
        print("  No init_qpos/qvel in dataset — replay uses random env.reset() initial position.\n"
              "  Re-collect data to get accurate visualizations.")

    n_available = len(ep_slices_indexed)
    print(f"\n[{args.task}] HDF5: {n_available} episodes  ({len(ep_ids_raw):,} steps)")

    if n_available == 0:
        print("No episodes to visualize. Exiting.")
        return

    out_dir = args.output_dir or os.path.join("artifacts", args.task, "dataset", "viz_gifs")
    os.makedirs(out_dir, exist_ok=True)

    # ── Select episodes ──────────────────────────────────────────────────────
    if args.start_idx is not None:
        lo = max(0, args.start_idx)
        hi = min(n_available, lo + args.n_episodes)
        indices = list(range(lo, hi))
    else:
        rng = np.random.default_rng(args.seed)
        indices = sorted(
            rng.choice(n_available, size=min(args.n_episodes, n_available), replace=False).tolist()
        )

    print(f"Visualising {len(indices)} episodes -> {out_dir}/")

    # ── Detect goal dimension from a live env reset ──────────────────────────
    env = gym.make(spec.env_id, render_mode="rgb_array")
    obs_tmp, _ = env.reset()

    obs_env_dim: int | None = None
    goal_env_dim: int | None = None
    if spec.is_goal_env and isinstance(obs_tmp, dict) and "desired_goal" in obs_tmp:
        obs_env_dim  = int(obs_tmp["observation"].shape[0])
        goal_env_dim = int(obs_tmp["desired_goal"].shape[0])

    # Pre-import mujoco for state restoration (available wherever gymnasium_robotics is)
    _mujoco = None
    if has_init_state:
        try:
            import mujoco as _mujoco
        except ImportError:
            print("  WARNING: mujoco import failed — falling back to random initial position.")
            _mujoco = None

    # ── Render episodes ──────────────────────────────────────────────────────
    for viz_rank, list_pos in enumerate(indices):
        h5_ep_idx, s, e, ep_id = ep_slices_indexed[list_pos]
        ep_actions = actions_all[s:e]  # (T, action_dim)
        ep_z       = z_all[s:e]        # (T, z_dim)
        ep_len     = e - s

        desired_goal: np.ndarray | None = None
        if obs_env_dim is not None and goal_env_dim is not None:
            desired_goal = ep_z[0, obs_env_dim : obs_env_dim + goal_env_dim].copy()

        obs, _ = env.reset()

        # Restore original initial state if available
        if has_init_state and _mujoco is not None:
            env.unwrapped.data.qpos[:] = init_qpos_all[h5_ep_idx]
            env.unwrapped.data.qvel[:] = init_qvel_all[h5_ep_idx]
            _mujoco.mj_forward(env.unwrapped.model, env.unwrapped.data)

        if desired_goal is not None:
            env.unwrapped.goal = desired_goal

        frames: list = []
        done = truncated = False
        step = 0

        while not (done or truncated) and step < ep_len:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            obs, _, done, truncated, _ = env.step(ep_actions[step])
            step += 1

        if not (done or truncated):
            frame = env.render()
            if frame is not None:
                frames.append(frame)

        gif_name = f"ep{ep_id:05d}_idx{h5_ep_idx:05d}_len{ep_len:03d}.gif"
        gif_path = os.path.join(out_dir, gif_name)
        if frames:
            imageio.mimsave(gif_path, frames, fps=args.fps)

        print(
            f"  [{viz_rank + 1:>3}/{len(indices)}] "
            f"ep_id={ep_id}  len={ep_len}  frames={len(frames)}  -> {gif_name}"
        )

    env.close()
    print(f"\nDone. {len(indices)} GIFs saved to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualise HDF5 diffuser training episodes as GIFs"
    )
    parser.add_argument(
        "--task", required=True, choices=sorted(TASK_SPECS),
        help="Task key (e.g. fetch_reach)"
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Override dataset path (default: TaskSpec.paths.dataset_h5)"
    )
    parser.add_argument(
        "--n_episodes", type=int, default=10,
        help="Number of episodes to visualise (default 10)"
    )
    parser.add_argument(
        "--start_idx", type=int, default=None,
        help="Start from this episode index instead of sampling randomly"
    )
    parser.add_argument(
        "--output_dir", default=None,
        help="Override output directory (default: artifacts/<task>/dataset/viz_gifs/)"
    )
    parser.add_argument(
        "--fps", type=int, default=25,
        help="GIF frame rate (default 25)"
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed for episode sampling (default 0)"
    )
    args = parser.parse_args()
    visualize(args)
