"""Chunked HDF5 writer for the diffuser's training trajectories (WOLF README Section 4).

Stores exactly what `diffuser/train_diffuser.py` needs: the Fetch state
q = (grip_pos, gripper_state) (README Section 3.1), the action, the adaLN
conditioning vector z (README Section 3.1/3.3 - same `observation` + `desired_goal`
concatenation `correction/controller.py::_encode` builds at test time), and a
per-episode success flag - the flag is used to filter (or optionally condition on,
README Section 4 point 4) which episodes the diffuser trains on.
"""

from __future__ import annotations

import os

import h5py
import numpy as np

GRIP_POS_DIM = 3
GRIPPER_STATE_DIM = 2
ACTION_DIM = 4  # (dx, dy, dz, gripper_ctrl) - README Section 7


class TrajectoryWriter:
    """Appends (q, z, action, success) episode chunks to an HDF5 file.

    `z_dim` varies by task (README Section 7's has_object toggles observation size),
    so it must be given at construction time - one file per task, per
    `data_collection/collect_diffuser_dataset.py`.
    """

    def __init__(self, h5_path: str, z_dim: int):
        os.makedirs(os.path.dirname(h5_path) or ".", exist_ok=True)
        self.h5_path = h5_path
        self.z_dim = z_dim

    def _ensure_datasets(self, f: h5py.File) -> None:
        if "q" in f:
            return
        q_dim = GRIP_POS_DIM + GRIPPER_STATE_DIM
        f.create_dataset("q", shape=(0, q_dim), maxshape=(None, q_dim), dtype=np.float32, chunks=True)
        f.create_dataset(
            "z", shape=(0, self.z_dim), maxshape=(None, self.z_dim), dtype=np.float32, chunks=True
        )
        f.create_dataset(
            "actions", shape=(0, ACTION_DIM), maxshape=(None, ACTION_DIM), dtype=np.float32, chunks=True
        )
        f.create_dataset("episode_id", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=True)
        f.create_dataset("success", shape=(0,), maxshape=(None,), dtype=bool, chunks=True)
        f.attrs["z_dim"] = self.z_dim

    def append_episode(
        self, q: np.ndarray, z: np.ndarray, actions: np.ndarray, success: bool, episode_id: int
    ) -> None:
        """Appends one episode. `q` has shape (T, 5), `z` has shape (T, z_dim),
        `actions` has shape (T, 4) - all aligned to the same T control steps."""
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
