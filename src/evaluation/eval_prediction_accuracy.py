"""WOLF README Section 8.1 - Diffuser Prediction Accuracy (Clean Environment).

Sanity check only, not a robustness claim: future-prediction error of q_hat_{1:H}
against ground truth, in the clean environment the diffuser was trained on.
"""

from __future__ import annotations

import numpy as np
import torch

from src.correction.guided_sampler import guided_sample
from src.data_collection.collect_diffuser_dataset import obs_to_q, obs_to_z
from src.diffuser.train_diffuser import load_diffuser
from src.envs.nominal_env import has_object_for, make_nominal_env


def evaluate_prediction_accuracy(diffuser_checkpoint: str, task: str, n_episodes: int) -> dict:
    model, schedule = load_diffuser(diffuser_checkpoint)
    env = make_nominal_env(task)
    has_object = has_object_for(task)
    horizon = model.horizon

    per_step_errors = [[] for _ in range(horizon)]
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = truncated = False
        q_true, z_hist = [obs_to_q(obs, has_object)], [obs_to_z(obs)]
        while not (done or truncated):
            obs, _, done, truncated, _ = env.step(env.action_space.sample())
            q_true.append(obs_to_q(obs, has_object))
            z_hist.append(obs_to_z(obs))

        if len(q_true) <= horizon:
            continue
        z0 = torch.as_tensor(z_hist[0], dtype=torch.float32).unsqueeze(0)
        # Full (unguided) ancestral sample - reuse guided_sample with zero PID term.
        u_pid_zero = torch.zeros(5)
        with torch.no_grad():
            x = guided_sample(model, schedule, z0, u_pid_zero, w=0.0, gamma=1.0)
        q_hat, _ = model.split(x)
        q_hat = q_hat[0].numpy()  # (horizon, 5)

        for k in range(horizon):
            per_step_errors[k].append(np.abs(q_hat[k] - q_true[k + 1]).mean())

    env.close()
    mae_by_step = [float(np.mean(errs)) if errs else float("nan") for errs in per_step_errors]
    return {"mae_by_horizon_step": mae_by_step, "mean_mae": float(np.nanmean(mae_by_step))}
