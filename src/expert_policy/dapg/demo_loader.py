"""Load human-demo data from Minari (D4RL replacement, gymnasium-compatible).

Supports:
  - Adroit tasks (adroit_pen / door / hammer / relocate): flat obs, non-GoalEnv
  - FrankaKitchen (franka_kitchen): dict obs with nested goal, GoalEnv

Priority for Adroit:
  1. Local cache at artifacts/demos/<task>.hdf5
  2. minari
  3. Direct HDF5 download from RAIL GCS bucket

Priority for FrankaKitchen:
  1. minari (partial-v2 + mixed-v2 + complete-v2 mixed)
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.expert_policy.sac.replay_buffer import ReplayBuffer

# Adroit task → minari dataset identifiers (try v1, v0 fallback)
_MINARI_IDS = [
    {  # v2 (latest)
        "adroit_pen":      "D4RL/pen/human-v2",
        "adroit_door":     "D4RL/door/human-v2",
        "adroit_hammer":   "D4RL/hammer/human-v2",
        "adroit_relocate": "D4RL/relocate/human-v2",
    },
    {  # v1
        "adroit_pen":      "D4RL/pen/human-v1",
        "adroit_door":     "D4RL/door/human-v1",
        "adroit_hammer":   "D4RL/hammer/human-v1",
        "adroit_relocate": "D4RL/relocate/human-v1",
    },
    {  # v0
        "adroit_pen":      "D4RL/pen/human-v0",
        "adroit_door":     "D4RL/door/human-v0",
        "adroit_hammer":   "D4RL/hammer/human-v0",
        "adroit_relocate": "D4RL/relocate/human-v0",
    },
]

# Direct HDF5 URL (RAIL Berkeley, v0 demos — same obs/action space as v1)
_RAIL_BASE = "http://rail.eecs.berkeley.edu/datasets/offline_rl/hand_dapg"
_HDF5_URLS = {
    "adroit_pen":      f"{_RAIL_BASE}/pen-v0_demos_clipped.hdf5",
    "adroit_door":     f"{_RAIL_BASE}/door-v0_demos_clipped.hdf5",
    "adroit_hammer":   f"{_RAIL_BASE}/hammer-v0_demos_clipped.hdf5",
    "adroit_relocate": f"{_RAIL_BASE}/relocate-v0_demos_clipped.hdf5",
}

_DEMO_CACHE_DIR = os.path.join(
    os.environ.get("WOLF_ARTIFACT_ROOT", os.path.join(os.path.dirname(__file__), "../../../artifacts")),
    "demos",
)


def _cache_path(task: str) -> str:
    return os.path.join(_DEMO_CACHE_DIR, f"{task}.hdf5")


def _fill_buffer(
    buffer: "ReplayBuffer",
    obs: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    next_obs: np.ndarray,
    terminals: np.ndarray,
) -> None:
    N = len(obs)
    for i in range(N):
        buffer.add(obs[i], actions[i], float(rewards[i]), next_obs[i], bool(terminals[i]))


def _load_hdf5(path: str) -> dict[str, np.ndarray]:
    import h5py
    with h5py.File(path, "r") as f:
        obs = f["observations"][:]
        actions = f["actions"][:]
        rewards = f["rewards"][:]
        terminals = f["terminals"][:]
        if "next_observations" in f:
            next_obs = f["next_observations"][:]
        else:
            # Build next_obs by shifting (last next = duplicate of last obs)
            next_obs = np.roll(obs, -1, axis=0)
            next_obs[-1] = obs[-1]
    return {"obs": obs, "actions": actions, "rewards": rewards,
            "terminals": terminals, "next_obs": next_obs}


def _download_hdf5(task: str) -> str:
    """Download demo HDF5 from RAIL GCS and cache locally."""
    import urllib.request
    os.makedirs(_DEMO_CACHE_DIR, exist_ok=True)
    path = _cache_path(task)
    url = _HDF5_URLS[task]
    print(f"  [DAPG] Downloading demos for {task} from {url} …")
    urllib.request.urlretrieve(url, path)
    print(f"  [DAPG] Saved → {path}")
    return path


def _load_via_minari(task: str) -> dict[str, np.ndarray]:
    """Load via minari (modern D4RL successor, gymnasium-compatible)."""
    import minari
    # Try each candidate ID in order (v1, then v0)
    dataset = None
    last_exc = None
    for id_map in _MINARI_IDS:
        dataset_id = id_map.get(task)
        if dataset_id is None:
            continue
        try:
            dataset = minari.load_dataset(dataset_id)
            break
        except FileNotFoundError:
            pass
        try:
            print(f"  [DAPG] minari: downloading {dataset_id} …")
            minari.download_dataset(dataset_id)
            dataset = minari.load_dataset(dataset_id)
            break
        except Exception as e:
            last_exc = e
    if dataset is None:
        raise RuntimeError(f"Could not load minari dataset for {task}: {last_exc}")

    all_obs, all_next_obs, all_actions, all_rewards, all_terms = [], [], [], [], []
    for ep in dataset.iterate_episodes():
        T = len(ep.actions)
        all_obs.append(ep.observations[:-1])      # (T, obs_dim)
        all_next_obs.append(ep.observations[1:])  # (T, obs_dim)
        all_actions.append(ep.actions)
        all_rewards.append(ep.rewards)
        terms = np.zeros(T, dtype=bool)
        terms[-1] = ep.terminations[-1]
        all_terms.append(terms)

    return {
        "obs":       np.concatenate(all_obs),
        "next_obs":  np.concatenate(all_next_obs),
        "actions":   np.concatenate(all_actions),
        "rewards":   np.concatenate(all_rewards),
        "terminals": np.concatenate(all_terms),
    }


# ---------------------------------------------------------------------------
# FrankaKitchen demo loading (Minari D4RL/kitchen/*-v2)
# ---------------------------------------------------------------------------

# Sorted goal keys — must match _flatten_goal() in task_specs.py (sorted order).
# Corresponds to the 4 tasks in complete-v2 and partial-v2.
# mixed-v2 uses "bottom burner" instead of "slide cabinet" — excluded (different task set).
_KITCHEN_GOAL_KEYS = sorted(["kettle", "light switch", "microwave", "slide cabinet"])
_KITCHEN_DATASETS = ["D4RL/kitchen/complete-v2", "D4RL/kitchen/partial-v2"]


def _flatten_kitchen_goal(goal_dict: dict) -> np.ndarray:
    """Flatten nested kitchen goal dict in sorted-key order (11-dim)."""
    return np.concatenate([np.asarray(goal_dict[k]).ravel() for k in _KITCHEN_GOAL_KEYS])


def _load_kitchen_via_minari() -> dict[str, np.ndarray]:
    """Load all three kitchen datasets and concatenate.

    Obs is flattened as concat(observation(59), desired_goal_flat(11)) = 70-dim,
    matching FrankaKitchen-v1's flatten_obs output at training time.
    """
    import minari

    all_obs, all_next_obs, all_actions, all_rewards, all_terms = [], [], [], [], []

    for dataset_id in _KITCHEN_DATASETS:
        try:
            ds = minari.load_dataset(dataset_id)
        except FileNotFoundError:
            print(f"  [DAPG] Downloading {dataset_id} …")
            ds = minari.load_dataset(dataset_id, download=True)

        ep_count = 0
        for ep in ds.iterate_episodes():
            T = len(ep.actions)
            obs_raw = np.array(ep.observations["observation"])        # (T+1, 59)
            dg_flat = np.stack([
                _flatten_kitchen_goal({k: np.array(ep.observations["desired_goal"][k][t])
                                       for k in _KITCHEN_GOAL_KEYS})
                for t in range(T + 1)
            ])                                                         # (T+1, 11)
            obs_full = np.concatenate([obs_raw, dg_flat], axis=1).astype(np.float32)  # (T+1, 70)

            all_obs.append(obs_full[:-1])       # (T, 70)
            all_next_obs.append(obs_full[1:])   # (T, 70)
            all_actions.append(np.array(ep.actions, dtype=np.float32))
            all_rewards.append(np.array(ep.rewards, dtype=np.float32))
            terms = np.zeros(T, dtype=bool)
            terms[-1] = bool(np.array(ep.terminations)[-1])
            all_terms.append(terms)
            ep_count += 1

        print(f"  [DAPG] {dataset_id}: loaded {ep_count} episodes")

    return {
        "obs":       np.concatenate(all_obs),
        "next_obs":  np.concatenate(all_next_obs),
        "actions":   np.concatenate(all_actions),
        "rewards":   np.concatenate(all_rewards),
        "terminals": np.concatenate(all_terms),
    }


def load_kitchen_demos(obs_dim: int, action_dim: int) -> "ReplayBuffer":
    """Load FrankaKitchen demo transitions (partial + mixed + complete) into a ReplayBuffer."""
    from src.expert_policy.sac.replay_buffer import ReplayBuffer

    data = _load_kitchen_via_minari()
    N = len(data["obs"])
    print(f"  [DAPG] FrankaKitchen: {N} total demo transitions (obs_dim={obs_dim})")

    buffer = ReplayBuffer(capacity=N + 1, obs_dim=obs_dim, action_dim=action_dim)
    _fill_buffer(
        buffer,
        data["obs"],
        data["actions"],
        data["rewards"],
        data["next_obs"],
        data["terminals"],
    )
    return buffer


# ---------------------------------------------------------------------------
# Adroit demo loading
# ---------------------------------------------------------------------------

def load_adroit_demos(task: str, obs_dim: int, action_dim: int) -> "ReplayBuffer":
    """Load Adroit demo transitions into a ReplayBuffer.

    Tries in order: local cache → minari → direct HDF5 download.
    """
    from src.expert_policy.sac.replay_buffer import ReplayBuffer

    # 1) Local cache (manually placed or previously downloaded)
    cached = _cache_path(task)
    if os.path.exists(cached):
        print(f"  [DAPG] Loading demos from cache: {cached}")
        data = _load_hdf5(cached)
    else:
        # 2) minari
        try:
            data = _load_via_minari(task)
        except Exception as e:
            print(f"  [DAPG] minari failed ({e}), trying direct HDF5 download …")
            # 3) Direct HDF5 download
            if task not in _HDF5_URLS:
                raise ValueError(f"No demo source available for task: {task}")
            path = _download_hdf5(task)
            data = _load_hdf5(path)

    N = len(data["obs"])
    print(f"  [DAPG] Loaded {N} demo transitions for {task}")

    buffer = ReplayBuffer(capacity=N + 1, obs_dim=obs_dim, action_dim=action_dim)
    _fill_buffer(
        buffer,
        data["obs"].astype(np.float32),
        data["actions"].astype(np.float32),
        data["rewards"].astype(np.float32),
        data["next_obs"].astype(np.float32),
        data["terminals"],
    )
    return buffer
