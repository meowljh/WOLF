"""Chunked HDF5 writer and episode metadata CSV writer for diffuser training data.

Stores exactly what `diffuser/train_diffuser.py` needs: the task state q (ambient
representation), the adaLN conditioning vector z, the action, and a per-episode
success flag.

q_ambient_dim and action_dim vary by task (see envs/task_specs.py):
  Fetch:          q=5,  a=4
  Shadow Hand:    q=31, a=20
  Adroit Pen:     q=30, a=24
  Franka Kitchen: q=30, a=9
"""

from __future__ import annotations

import csv
import os

import h5py
import numpy as np

# Fetch defaults kept for backward-compat imports.
GRIP_POS_DIM = 3
GRIPPER_STATE_DIM = 2
ACTION_DIM = 4


class TrajectoryWriter:
    """Appends (q, z, action, success) episode chunks to an HDF5 file.

    One file per task; dimensions are fixed at construction time.
    Pass append=True when adding to an existing dataset (e.g. --episode_id_offset > 0).
    The default (append=False) deletes any existing file so the dataset starts fresh.
    """

    def __init__(
        self,
        h5_path: str,
        z_dim: int,
        q_ambient_dim: int = 5,
        action_dim: int = 4,
        append: bool = False,
        use_relative_goal: bool = False,
    ):
        os.makedirs(os.path.dirname(h5_path) or ".", exist_ok=True)
        if not append and os.path.exists(h5_path):
            os.remove(h5_path)
        self.h5_path = h5_path
        self.z_dim = z_dim
        self.q_ambient_dim = q_ambient_dim
        self.action_dim = action_dim
        self.use_relative_goal = use_relative_goal

    def _ensure_datasets(self, f: h5py.File) -> None:
        if "q" in f:
            return
        f.create_dataset(
            "q", shape=(0, self.q_ambient_dim),
            maxshape=(None, self.q_ambient_dim), dtype=np.float32, chunks=True,
        )
        f.create_dataset(
            "z", shape=(0, self.z_dim),
            maxshape=(None, self.z_dim), dtype=np.float32, chunks=True,
        )
        f.create_dataset(
            "actions", shape=(0, self.action_dim),
            maxshape=(None, self.action_dim), dtype=np.float32, chunks=True,
        )
        f.create_dataset("episode_id", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=True)
        f.create_dataset("success",    shape=(0,), maxshape=(None,), dtype=bool,    chunks=True)
        # Exclusive end index of each episode in the flat arrays.
        # episode k occupies steps [episode_ends[k-1], episode_ends[k]).
        # Used by the diffuser DataLoader for windowed sampling without crossing boundaries.
        f.create_dataset("episode_ends", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=True)
        f.attrs["z_dim"] = self.z_dim
        f.attrs["q_ambient_dim"] = self.q_ambient_dim
        f.attrs["action_dim"] = self.action_dim
        f.attrs["use_relative_goal"] = self.use_relative_goal

    def append_episode(
        self,
        q: np.ndarray,
        z: np.ndarray,
        actions: np.ndarray,
        success: bool,
        episode_id: int,
        init_qpos: np.ndarray | None = None,
        init_qvel: np.ndarray | None = None,
    ) -> None:
        """Appends one episode.  q: (T, q_ambient_dim), z: (T, z_dim), actions: (T, action_dim).

        init_qpos / init_qvel: full MuJoCo qpos/qvel at episode start.
        When provided, stored as per-episode arrays so visualization can restore
        the original simulator state and correctly replay actions.
        """
        with h5py.File(self.h5_path, "a") as f:
            self._ensure_datasets(f)
            n = q.shape[0]
            for name, data in (("q", q), ("z", z), ("actions", actions)):
                dset = f[name]
                dset.resize((dset.shape[0] + n,) + dset.shape[1:])
                dset[-n:] = data
            for name, value in (("episode_id", episode_id), ("success", success)):
                dset = f[name]
                dset.resize((dset.shape[0] + n,))
                dset[-n:] = value
            # Record exclusive end index for this episode (after resize, q.shape[0] = new total)
            dset = f["episode_ends"]
            dset.resize((dset.shape[0] + 1,))
            dset[-1] = f["q"].shape[0]

            # Per-episode initial MuJoCo state (optional; lazy creation on first write)
            if init_qpos is not None and init_qvel is not None:
                qpos_arr = np.asarray(init_qpos, dtype=np.float64).ravel()
                qvel_arr = np.asarray(init_qvel, dtype=np.float64).ravel()
                for ds_name, arr in (("init_qpos", qpos_arr), ("init_qvel", qvel_arr)):
                    if ds_name not in f:
                        f.create_dataset(
                            ds_name, shape=(0, arr.shape[0]),
                            maxshape=(None, arr.shape[0]), dtype=np.float64, chunks=True,
                        )
                    dset = f[ds_name]
                    dset.resize((dset.shape[0] + 1, arr.shape[0]))
                    dset[-1] = arr


class EpisodeMetaWriter:
    """CSV writer for per-episode metadata (all episodes, including failures).

    Columns:
        episode_id      — sequential episode index (0-based)
        success         — 1 if task succeeded, 0 otherwise
        episode_length  — number of env steps taken
        total_reward    — sum of step rewards
        init_q_0 …      — initial q state components after env.reset()
    """

    def __init__(self, csv_path: str, q_ambient_dim: int, append: bool = False) -> None:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        self.csv_path = csv_path
        self.q_ambient_dim = q_ambient_dim
        self._init_q_cols = [f"init_q_{i}" for i in range(q_ambient_dim)]
        mode = "a" if append and os.path.exists(csv_path) else "w"
        self._file = open(csv_path, mode, newline="")
        self._writer = csv.DictWriter(
            self._file,
            fieldnames=["episode_id", "success", "episode_length", "total_reward"]
            + self._init_q_cols,
        )
        if mode == "w":
            self._writer.writeheader()

    def write(
        self,
        episode_id: int,
        success: bool,
        episode_length: int,
        total_reward: float,
        init_q: np.ndarray,
    ) -> None:
        row: dict = {
            "episode_id": episode_id,
            "success": int(success),
            "episode_length": episode_length,
            "total_reward": round(float(total_reward), 6),
        }
        for col, val in zip(self._init_q_cols, init_q.tolist()):
            row[col] = round(val, 6)
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()
