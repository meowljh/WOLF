"""Evaluate a trained WOLF diffuser against a grid of Robust-Gymnasium disruptions.

For each (disruption_type, sigma) pair the script:
  1. Wraps the Fetch env in robust_gymnasium with the given parameters
  2. Runs --episodes rollouts using the loaded diffuser (MPC: replan every step)
  3. Records success_rate and mean_return
  4. Saves one representative GIF per condition

Output layout
-------------
artifacts/<task>/evaluation/<variant>/w<guidance_w>/
  disruption_results.csv       — all perturbation conditions as rows
  gifs/
    <disruption_name>.gif      (one episode rendered per condition)
    <disruption_name>_rich.gif (composite: render + action plot + reward)

Variant dispatch
----------------
  ddpm / igso3    ->  TestTimeController  (guided DDPM reverse sampling)
  flow_matching   ->  flow_sample         (Euler ODE, velocity-field model)

Guidance (--guidance_w > 0)
---------------------------
  ddpm/igso3:    PID-guided denoising.  --pid_kp (default 1.0) scales the
                 control-time error signal.  The denoising-time scale is
                 governed by sigma_tau * w, which automatically decays as
                 denoising progresses — no further tuning required.
  flow_matching: Tweedie-blending in flow_sample toward a goal-directed
                 heuristic target (goal position repeated over horizon).
                 For unguided baseline always use w=0.0.

Usage
-----
python -m src.diffuser.test_diffuser \\
    --task fetch_push \\
    --variant ddpm \\
    --episodes 20 \\
    --guidance_w 0.3
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch

from src.correction.controller import TestTimeController
from src.correction.error_modes import ErrorMode
from src.correction.loco_controller import LocoController
from src.correction.lora_normalizer import LoRAController
from src.correction.pid import PIDController, PIDGains
from src.diffuser.sampling.flow_sampler import flow_sample
from src.diffuser.train_diffuser import load_diffuser
from src.diffuser.training.manifold_config import get_manifold_config
from src.envs.disruption_specs import DisruptionSpec
from src.envs.robust_env import RobustEnv
from src.envs.task_specs import TaskSpec, get_task_spec


class _CleanEnvWrapper:
    """Wraps a standard gymnasium env with the same interface as RobustEnv.

    Used for render_env / pred_render_env so that visualization runs on
    clean (noise-free) physics instead of RobustEnv's independently-sampled
    noise.  Only .env, .reset(), .step(), .close() are needed; return values
    from .reset()/.step() are not consumed by the rendering path.
    """

    def __init__(self, gym_env):
        self.env = gym_env

    def reset(self, **kw):
        return self.env.reset(**kw)

    def step(self, action):
        return self.env.step(action)

    def close(self):
        self.env.close()


def _make_clean_render_env(dspec: "DisruptionSpec", task_env_id: str,
                           render_mode: str = "rgb_array"):
    """Return a noise-free environment suitable for GIF rendering.

    For standard gymnasium envs (Hopper-v4, etc.) uses gymnasium directly.
    For custom envs (HopperTransfer-v5, etc.) uses RobustEnv with noise_sigma=0.
    Either way the caller gets the same .env / .reset() / .step() / .close()
    interface as RobustEnv.
    """
    import gymnasium as gym
    if dspec.env_name == task_env_id:
        return _CleanEnvWrapper(gym.make(dspec.env_name, render_mode=render_mode))
    # Custom env (e.g. morphology transfer): keep make_kwargs but zero the noise.
    from dataclasses import replace as _dc_replace
    clean_overrides = {k: (0.0 if k == "noise_sigma" else v)
                       for k, v in dspec.overrides.items()}
    clean_spec = _dc_replace(dspec, overrides=clean_overrides)
    return RobustEnv(clean_spec, render_mode=render_mode)

# robust_gymnasium env IDs.  Fetch is registered as -v3 (not -v4).
# Locomotion uses the standard v4 IDs which are also in robust_gymnasium.
_ROBUST_TASK_TO_ENV = {
    # Fetch manipulation
    "fetch_reach":          "FetchReach-v3",
    "fetch_push":           "FetchPush-v3",
    "fetch_slide":          "FetchSlide-v3",
    "fetch_pick_and_place": "FetchPickAndPlace-v3",
    # MuJoCo locomotion (action + state perturbation supported)
    "hopper_walk":          "Hopper-v4",
    "half_cheetah":         "HalfCheetah-v4",
    "walker_walk":          "Walker2d-v4",
    "ant_walk":             "Ant-v4",
}

_MAX_EPISODE_STEPS = 1000


# ---------------------------------------------------------------------------
# Episode runners
# ---------------------------------------------------------------------------


def _run_episode_ddpm(
    controller: TestTimeController,
    env: RobustEnv,
    render_env: RobustEnv | None = None,
    collect_data: bool = False,
    pred_render_env=None,    # render env for predicted (guided) ghost robot
    spec=None,               # TaskSpec — needed for obs_to_sim_state
) -> tuple[float, bool, list, list, list, list]:
    """Returns (total_reward, success, frames, step_data, pred_frames_guided, pred_frames_unguided).

    pred_frames_guided / pred_frames_unguided: rendered frames of ghost robots set to
    the diffuser's predicted state — guided (w>0) and unguided (w=0) respectively.
    Both are non-empty only when pred_render_env is provided, spec.obs_to_sim_state is
    set, and controller is a LocoController.
    """
    from src.correction.loco_controller import LocoController
    is_loco = isinstance(controller, LocoController)
    can_pred = (
        is_loco
        and pred_render_env is not None
        and spec is not None
        and spec.obs_to_sim_state is not None
    )

    obs, _ = env.reset(seed=0)
    controller.reset()
    if render_env is not None:
        render_env.reset(seed=0)
    if can_pred:
        pred_render_env.reset(seed=0)

    total_reward = 0.0
    success = False
    frames: list = []
    step_data: list = []
    pred_frames_guided: list = []
    pred_frames_unguided: list = []

    for _ in range(_MAX_EPISODE_STEPS):
        action = controller.act(obs)
        pre_step_obs = {k: (np.array(v) if v is not None else None) for k, v in obs.items()}
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if collect_data:
            # Capture clean physics z-height and policy's (possibly noisy) z for visualization
            try:
                _clean_z = float(env.env.unwrapped.data.qpos[1])
            except AttributeError:
                _clean_z = float("nan")
            _obs_arr = obs.get("observation") if isinstance(obs, dict) else obs
            _policy_z = float(_obs_arr[0]) if _obs_arr is not None and len(_obs_arr) > 0 else float("nan")
            step_data.append((action.copy(), pre_step_obs, float(reward), _clean_z, _policy_z))
        if info.get("is_success", False):
            success = True

        if render_env is not None:
            # Sync render_env to actual env's physical state so the GIF shows
            # the true robot trajectory for all noise types (state/action/dynamics).
            # For action noise especially, render_env must follow the actual noisy
            # trajectory rather than an independent clean one.
            try:
                qpos_r = env.env.unwrapped.data.qpos.copy()
                qvel_r = env.env.unwrapped.data.qvel.copy()
                render_env.env.unwrapped.set_state(qpos_r, qvel_r)
            except AttributeError:
                render_env.step(action)  # fallback for non-MuJoCo envs
            frame = render_env.env.render()
            if frame is not None:
                frames.append(frame)

        if can_pred and controller.q_hat_guided is not None:
            # Render guided prediction
            qpos_g, qvel_g = spec.obs_to_sim_state(controller.q_hat_guided)
            pred_render_env.env.unwrapped.set_state(qpos_g, qvel_g)
            f_g = pred_render_env.env.render()
            if f_g is not None:
                pred_frames_guided.append(f_g)

            # Render unguided prediction (extra diffuser call)
            q_hat_u = controller.predict_unguided(pre_step_obs)
            qpos_u, qvel_u = spec.obs_to_sim_state(q_hat_u)
            pred_render_env.env.unwrapped.set_state(qpos_u, qvel_u)
            f_u = pred_render_env.env.render()
            if f_u is not None:
                pred_frames_unguided.append(f_u)

        if terminated or truncated:
            break

    return total_reward, success, frames, step_data, pred_frames_guided, pred_frames_unguided


def _make_fm_guidance_traj(
    obs: dict,
    model,
    device: str,
) -> torch.Tensor:
    """Goal-directed guidance trajectory for Fetch (all Euclidean).

    q-slice filled with desired_goal position repeated over horizon;
    action-slice set to zero.  Works as a coarse attractor toward the goal.
    """
    H = model.horizon
    step_dim = model.step_dim
    q_dim = model.q_ambient_dim
    traj = torch.zeros(1, H, step_dim, device=device, dtype=torch.float32)
    goal = obs.get("desired_goal")
    if goal is not None and len(goal) <= q_dim:
        g = torch.tensor(goal, dtype=torch.float32, device=device)
        traj[0, :, : len(goal)] = g.unsqueeze(0).expand(H, -1)
    return traj


def _run_episode_fm(
    model,
    manifold_cfg,
    spec: TaskSpec,
    env: RobustEnv,
    device: str,
    w: float,
    render_env: RobustEnv | None = None,
) -> tuple[float, bool, list]:
    obs, _ = env.reset(seed=0)
    if render_env is not None:
        render_env.reset(seed=0)

    total_reward = 0.0
    success = False
    frames: list = []

    for _ in range(_MAX_EPISODE_STEPS):
        z_t = torch.tensor(
            spec.obs_to_z(obs), dtype=torch.float32, device=device
        ).unsqueeze(0)

        guidance_traj = _make_fm_guidance_traj(obs, model, device) if w > 0.0 else None
        traj = flow_sample(
            model, z_t, manifold_cfg, num_steps=100, guidance_traj=guidance_traj, w=w
        )
        _, actions = model.split(traj)
        action = np.clip(actions[0, 0].cpu().numpy(), -1.0, 1.0)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if info.get("is_success", False):
            success = True

        if render_env is not None:
            frame = render_env.env.render()
            if frame is not None:
                frames.append(frame)
            render_env.step(action)

        if terminated or truncated:
            break

    return total_reward, success, frames


# ---------------------------------------------------------------------------
# GIF helpers
# ---------------------------------------------------------------------------


def _save_gif(frames: list, path: str) -> None:
    if not frames:
        return
    try:
        import imageio
        os.makedirs(os.path.dirname(path), exist_ok=True)
        imageio.mimsave(path, frames, fps=25)
    except ImportError:
        print("  [GIF] imageio not installed — skipping (pip install imageio)")


def _make_rich_gif(
    frames: list,
    step_data: list,
    noise_sigma: float,
    path: str,
    fps: int = 10,
) -> None:
    """Composite animated GIF: robot render + action time-series + goal-distance.

    Each frame shows:
      top    — MuJoCo render at that timestep
      middle — commanded action (dx/dy/dz) over time, ±2σ noise band
      bottom — gripper-to-goal distance over time, with 0.05 m success threshold
    """
    if not frames or not step_data:
        return
    try:
        import imageio
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError as exc:
        print(f"  [rich GIF] missing dependency: {exc}")
        return

    T = min(len(frames), len(step_data))
    actions   = np.array([d[0]          for d in step_data[:T]])   # (T, action_dim)
    obs_list  = [d[1]                   for d in step_data[:T]]
    rewards   = np.array([d[2]          for d in step_data[:T]])   # (T,)

    # Determine bottom-panel mode: goal-distance (GoalEnv) or cumulative reward (locomotion)
    first_goal = obs_list[0].get("desired_goal") if obs_list else None
    is_goal_env = first_goal is not None

    if is_goal_env:
        grip_pos  = np.array([o["observation"][:3] for o in obs_list])   # (T, 3)
        goals     = np.array([o["desired_goal"]     for o in obs_list])   # (T, 3)
        goal_dist = np.linalg.norm(grip_pos - goals, axis=1)              # (T,)
    else:
        cum_reward = np.cumsum(rewards)                                    # (T,)

    act_lim  = max(float(np.abs(actions).max()) * 1.2, 0.3)
    if is_goal_env:
        dist_max = max(float(goal_dist.max()) * 1.15, 0.15)
    else:
        cum_lim = max(float(np.abs(cum_reward).max()) * 1.15, 1.0)
    colors_a = ["#ff6b6b", "#4ecdc4", "#ffe66d"]
    labels_a = [f"a{i}" for i in range(min(actions.shape[1], 6))]

    combined: list = []
    for t in range(T):
        fig = plt.figure(figsize=(7, 9), facecolor="#1a1a2e")
        gs  = fig.add_gridspec(
            3, 1, height_ratios=[3, 1.2, 1.2],
            hspace=0.5, left=0.1, right=0.97, top=0.96, bottom=0.06,
        )
        ax_r = fig.add_subplot(gs[0])
        ax_a = fig.add_subplot(gs[1])
        ax_d = fig.add_subplot(gs[2])

        # robot frame
        ax_r.imshow(frames[t])
        ax_r.axis("off")
        label = f"step {t+1}/{T}"
        if noise_sigma > 0:
            label += f"  |  action σ={noise_sigma:.2f}"
        ax_r.set_title(label, color="white", fontsize=9, pad=3)

        # action time-series
        ts = np.arange(t + 1)
        for i, (c, lb) in enumerate(zip(colors_a, labels_a)):
            ax_a.plot(ts, actions[:t+1, i], color=c, lw=1.4, label=lb)
        if noise_sigma > 0:
            ax_a.axhspan(
                -2 * noise_sigma, 2 * noise_sigma,
                alpha=0.12, color="white", label=f"±2σ={2*noise_sigma:.2f}",
            )
        ax_a.axvline(t, color="white", lw=0.6, alpha=0.4)
        ax_a.set_xlim(0, max(T - 1, 1))
        ax_a.set_ylim(-act_lim, act_lim)
        ax_a.set_ylabel("action", color="white", fontsize=7)
        ax_a.tick_params(colors="white", labelsize=6)
        ax_a.set_facecolor("#0f0f1a")
        for sp in ax_a.spines.values():
            sp.set_color("#444")
        ax_a.legend(
            fontsize=6, ncol=4, loc="upper right",
            facecolor="#1a1a2e", labelcolor="white", framealpha=0.7,
        )

        # bottom panel: goal distance (GoalEnv) or cumulative reward (locomotion)
        if is_goal_env:
            ax_d.plot(ts, goal_dist[:t+1], color="white", lw=1.4, label="‖grip−goal‖")
            ax_d.axhline(0.05, color="#6bcb77", lw=1.0, ls="--", label="success 0.05 m")
            ax_d.set_ylim(0, dist_max)
            ax_d.set_ylabel("dist (m)", color="white", fontsize=7)
            ax_d.legend(fontsize=6, loc="upper right",
                        facecolor="#1a1a2e", labelcolor="white", framealpha=0.7)
        else:
            ax_d.plot(ts, cum_reward[:t+1], color="#6bcb77", lw=1.4, label="Σ reward")
            ax_d.axhline(0, color="white", lw=0.5, alpha=0.3)
            ax_d.set_ylim(-cum_lim, cum_lim)
            ax_d.set_ylabel("Σ reward", color="white", fontsize=7)
            ax_d.legend(fontsize=6, loc="upper left",
                        facecolor="#1a1a2e", labelcolor="white", framealpha=0.7)
        ax_d.axvline(t, color="white", lw=0.6, alpha=0.4)
        ax_d.set_xlim(0, max(T - 1, 1))
        ax_d.set_xlabel("step", color="white", fontsize=7)
        ax_d.tick_params(colors="white", labelsize=6)
        ax_d.set_facecolor("#0f0f1a")
        for sp in ax_d.spines.values():
            sp.set_color("#444")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90, facecolor=fig.get_facecolor())
        buf.seek(0)
        combined.append(np.array(Image.open(buf).convert("RGB")))
        plt.close(fig)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.mimsave(path, combined, fps=fps)


def _make_loco_rich_gif(
    frames_actual: list,
    frames_pred_no_g: list,
    frames_pred_g: list,
    step_data: list,
    noise_sigma: float,
    path: str,
    fps: int = 10,
    guidance_w: float = 0.0,
) -> None:
    """Three-panel GIF for locomotion: actual | predicted (w=0) | predicted (w>0).

    Top row : three robot renders side by side.
    Bottom  : cumulative reward (actual execution).
    """
    if not frames_actual or not step_data:
        return
    try:
        import imageio
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError as exc:
        print(f"  [loco GIF] missing dependency: {exc}")
        return

    T = min(len(frames_actual), len(step_data))
    rewards = np.array([d[2] for d in step_data[:T]])
    cum_reward = np.cumsum(rewards)
    cum_lim = max(float(np.abs(cum_reward).max()) * 1.15, 1.0)

    # Extended step_data: (action, obs, reward, clean_z, policy_z)
    has_physx = len(step_data[0]) >= 5 if step_data else False
    if has_physx:
        clean_z_arr   = np.array([d[3] for d in step_data[:T]])
        policy_z_arr  = np.array([d[4] for d in step_data[:T]])
        # Obs noise is non-trivial when sigma > 0 and noise modifies the obs
        z_diff = policy_z_arr - clean_z_arr  # noisy – clean (zero for non-state-noise)
        has_state_noise = bool(np.max(np.abs(z_diff)) > 1e-4)

    has_no_g = len(frames_pred_no_g) >= T
    has_g    = len(frames_pred_g) >= T
    n_panels = 1 + int(has_no_g) + int(has_g)

    # 3-row layout: robot panels | cumulative reward | z-height trajectory
    n_bottom = 2 if has_physx else 1

    combined: list = []
    for t in range(T):
        fig = plt.figure(
            figsize=(4 * n_panels, 5.5 + 1.5 * n_bottom),
            facecolor="#1a1a2e",
        )
        gs = fig.add_gridspec(
            1 + n_bottom, n_panels,
            height_ratios=[4] + [1.2] * n_bottom,
            hspace=0.40, wspace=0.08,
            left=0.06, right=0.97, top=0.94,
            bottom=0.06,
        )

        col = 0
        for frame, label in [
            (frames_actual[t],              "Actual execution"),
            (frames_pred_no_g[t] if has_no_g else None, "Pred. obs (w=0.00)"),
            (frames_pred_g[t]    if has_g    else None, f"Pred. obs (w={guidance_w:.2f})"),
        ]:
            if frame is None:
                continue
            ax = fig.add_subplot(gs[0, col])
            ax.imshow(frame)
            ax.axis("off")
            step_label = f"step {t+1}/{T}"
            if col == 0 and noise_sigma > 0:
                step_label += f"  σ={noise_sigma:.3f}"
            ax.set_title(f"{label}\n{step_label}", color="white", fontsize=7, pad=2)
            col += 1

        ts = np.arange(t + 1)

        # ── Row 1: cumulative reward ─────────────────────────────────────────
        ax_r = fig.add_subplot(gs[1, :])
        ax_r.plot(ts, cum_reward[:t+1], color="#6bcb77", lw=1.4, label="Σ reward")
        ax_r.axhline(0, color="white", lw=0.5, alpha=0.3)
        ax_r.axvline(t, color="white", lw=0.6, alpha=0.4)
        ax_r.set_xlim(0, max(T - 1, 1))
        ax_r.set_ylim(-cum_lim, cum_lim)
        ax_r.set_ylabel("Σ reward", color="white", fontsize=7)
        ax_r.tick_params(colors="white", labelsize=6)
        ax_r.set_facecolor("#0f0f1a")
        for sp in ax_r.spines.values():
            sp.set_color("#444")
        ax_r.legend(fontsize=6, loc="upper left", facecolor="#1a1a2e",
                    labelcolor="white", framealpha=0.7)

        # ── Row 2: z-height trajectory (physics state vs policy's observation) ─
        if has_physx:
            _HEALTHY_Z_MIN = 0.7
            ax_z = fig.add_subplot(gs[2, :])
            ax_z.plot(ts, clean_z_arr[:t+1], color="#4fc3f7", lw=1.4,
                      label="z (physics)")
            if has_state_noise:
                ax_z.plot(ts, policy_z_arr[:t+1], color="#ffb74d",
                          lw=1.1, ls="--", label="z (policy obs)")
                ax_z.fill_between(ts,
                                  clean_z_arr[:t+1], policy_z_arr[:t+1],
                                  color="#ffb74d", alpha=0.15)
            ax_z.axhline(_HEALTHY_Z_MIN, color="#ef5350", lw=0.9, ls=":",
                         alpha=0.8, label="fall threshold")
            ax_z.axvline(t, color="white", lw=0.6, alpha=0.4)
            ax_z.set_xlim(0, max(T - 1, 1))
            _z_min = min(float(clean_z_arr.min()), _HEALTHY_Z_MIN) - 0.05
            _z_max = float(clean_z_arr.max()) + 0.1
            ax_z.set_ylim(_z_min, _z_max)
            ax_z.set_xlabel("step", color="white", fontsize=7)
            ax_z.set_ylabel("torso z", color="white", fontsize=7)
            ax_z.tick_params(colors="white", labelsize=6)
            ax_z.set_facecolor("#0f0f1a")
            for sp in ax_z.spines.values():
                sp.set_color("#444")
            ax_z.legend(fontsize=6, loc="upper right", facecolor="#1a1a2e",
                        labelcolor="white", framealpha=0.7)
        else:
            # No extended data — add step xlabel to reward plot
            ax_r.set_xlabel("step", color="white", fontsize=7)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90, facecolor=fig.get_facecolor())
        buf.seek(0)
        combined.append(np.array(Image.open(buf).convert("RGB")))
        plt.close(fig)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.mimsave(path, combined, fps=fps)


# ---------------------------------------------------------------------------
# Disruption grid
# ---------------------------------------------------------------------------


def _build_disruption_grid(
    task: str,
    disruption_types: list[str],
    sigmas: list[float],
) -> list[DisruptionSpec]:
    env_name = _ROBUST_TASK_TO_ENV[task]
    specs: list[DisruptionSpec] = []
    for dtype in disruption_types:
        for sigma in sigmas:
            specs.append(
                DisruptionSpec(
                    env_name=env_name,
                    robust_type=dtype,
                    noise_factor=dtype,
                    noise_type="gauss",
                    overrides={"noise_sigma": sigma},
                    name=f"{dtype}_s{sigma:.3f}",
                )
            )
    return specs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def evaluate(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -- load model --
    checkpoint = args.checkpoint or os.path.join(
        "artifacts", args.task, "diffuser", args.variant, "best.pt"
    )
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            f"Run train_diffuser.sh first."
        )
    (model, schedule, variant,
     norm_mean, norm_std, so3_norms,
     z_input_norm_mean, z_input_norm_std,
     prediction_type) = load_diffuser(
        checkpoint, device=device, return_variant=True, return_normalizer=True
    )
    _ckpt_meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    use_delta_q: bool = bool(_ckpt_meta.get("use_delta_q", False))
    print(
        f"[test_diffuser] task={args.task}  variant={variant}  "
        f"prediction_type={prediction_type}  guidance_w={args.guidance_w}  device={device}"
    )

    spec = get_task_spec(args.task)
    manifold_cfg = get_manifold_config(args.task)

    # -- outer loop PID (control-time, one call per env step) --
    lie_dim = spec.manifold.lie_dim
    pid_gains = PIDGains(
        kp=np.full(lie_dim, args.pid_kp, dtype=np.float32),
        ki=np.full(lie_dim, args.pid_ki, dtype=np.float32),
        kd=np.full(lie_dim, args.pid_kd, dtype=np.float32),
        integral_clamp=args.pid_integral_clamp,
    )
    pid = PIDController(pid_gains, dt=1.0)

    # -- inner loop PID (denoising-time, kd_d / ki_d per τ step) --
    _LOCOMOTION_TASKS = {"hopper_walk", "half_cheetah", "walker_walk", "ant_walk"}
    _controller_cls = LocoController if args.task in _LOCOMOTION_TASKS else TestTimeController
    _loco_kwargs = (
        {
            "delta_q_model": use_delta_q,
            "warm_start_tau": args.warm_start_tau,
            "num_inference_steps": args.num_inference_steps,
            "k_exec": args.k_exec,
        }
        if _controller_cls is LocoController
        else {}
    )
    inner_controller = _controller_cls(
        model=model,
        schedule=schedule,
        pid=pid,
        spec=spec,
        w=args.guidance_w,
        gamma=args.gamma,
        device=device,
        error_mode=ErrorMode.MANIFOLD,
        kd_d=args.kd_d,
        ki_d=args.ki_d,
        integral_clamp_d=args.integral_clamp_d,
        norm_mean=norm_mean,
        norm_std=norm_std,
        so3_norms=so3_norms,
        z_input_norm_mean=z_input_norm_mean,
        z_input_norm_std=z_input_norm_std,
        prediction_type=prediction_type,
        **_loco_kwargs,
    )

    # -- wrap with LoRA correction if requested --
    if args.correction_method == "lora":
        obs_dim = model.obs_proj.in_features   # z_t dimensionality
        print(
            f"[test_diffuser] correction_method=lora  "
            f"rank={args.lora_rank}  "
            f"uncertainty_threshold={args.lora_uncertainty_threshold}  "
            f"adapt_every={args.lora_adapt_every}"
        )
        controller = LoRAController(
            inner_controller=inner_controller,
            obs_dim=obs_dim,
            lora_rank=args.lora_rank,
            uncertainty_threshold=args.lora_uncertainty_threshold,
            lora_adapt_every=args.lora_adapt_every,
            lora_lambda_id=args.lora_lambda_id,
            lora_lr=args.lora_lr,
            lora_adapt_steps=args.lora_adapt_steps,
            lora_buffer_size=args.lora_buffer_size,
            uncertainty_tau_eval=args.lora_uncertainty_tau,
            uncertainty_n_samples=args.lora_uncertainty_samples,
            device=device,
        )
    else:
        controller = inner_controller

    # -- disruption grid --
    if args.sweep_yaml:
        from src.envs.disruption_specs import load_sweep
        disruption_specs = load_sweep(args.sweep_yaml)
        print(f"[test_diffuser] sweep loaded from {args.sweep_yaml}: {len(disruption_specs)} conditions")
    else:
        disruption_specs = _build_disruption_grid(args.task, args.disruption_types, args.sigmas)
    print(
        f"[test_diffuser] {len(disruption_specs)} conditions × "
        f"{args.episodes} episodes  save_gif={args.save_gif}"
    )

    # -- output paths --
    # Layout: artifacts/<task>/evaluation/<variant>/w<guidance_w>/
    #   disruption_results.csv  — all perturbation conditions as rows
    #   gifs/<disruption_name>.gif
    w_tag = f"w{args.guidance_w:.2f}"
    if args.out_dir:
        output_dir = args.out_dir
    else:
        artifact_root = os.environ.get("WOLF_ARTIFACT_ROOT", "artifacts")
        task_family = spec.task_family
        if task_family:
            output_dir = os.path.join(artifact_root, task_family, args.task,
                                      "evaluation", variant, w_tag)
        else:
            output_dir = os.path.join(artifact_root, args.task,
                                      "evaluation", variant, w_tag)
    gif_dir = os.path.join(output_dir, "gifs")
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "disruption_results.csv")

    # -- run --
    fieldnames = [
        "task", "variant", "disruption_name", "disruption_type",
        "noise_type", "sigma", "success_rate", "mean_return", "n_episodes",
    ]
    rows: list[dict] = []

    for dspec in disruption_specs:
        rewards: list[float] = []
        successes: list[float] = []
        gif_frames: list = []
        rich_step_data: list = []

        pred_frames_guided_ep: list = []
        pred_frames_unguided_ep: list = []

        for ep_idx in range(args.episodes):
            # Render only the first episode per condition (if any GIF mode enabled)
            want_gif  = (args.save_gif or args.rich_gif) and ep_idx == 0
            render_env = _make_clean_render_env(dspec, spec.env_id) if want_gif else None
            want_pred  = want_gif and spec.obs_to_sim_state is not None and variant != "flow_matching"
            pred_render_env = _make_clean_render_env(dspec, spec.env_id) if want_pred else None

            if variant == "flow_matching":
                r, s, frames = _run_episode_fm(
                    model, manifold_cfg, spec,
                    RobustEnv(dspec), device, args.guidance_w, render_env,
                )
                step_data = []
                pf_g = pf_u = []
            else:
                collect_rich = args.rich_gif and ep_idx == 0
                r, s, frames, step_data, pf_g, pf_u = _run_episode_ddpm(
                    controller, RobustEnv(dspec), render_env,
                    collect_data=collect_rich,
                    pred_render_env=pred_render_env,
                    spec=spec,
                )

            rewards.append(r)
            successes.append(float(s))
            if render_env is not None:
                gif_frames = frames
                rich_step_data = step_data
                pred_frames_guided_ep = pf_g
                pred_frames_unguided_ep = pf_u
                render_env.close()
            if pred_render_env is not None:
                pred_render_env.close()

        sr = float(np.mean(successes))
        mr = float(np.mean(rewards))
        sigma = dspec.overrides.get("noise_sigma", 0.0)

        if gif_frames:
            if args.rich_gif and rich_step_data and variant != "flow_matching":
                if pred_frames_guided_ep or pred_frames_unguided_ep:
                    _make_loco_rich_gif(
                        gif_frames, pred_frames_unguided_ep, pred_frames_guided_ep,
                        rich_step_data, sigma,
                        os.path.join(gif_dir, f"{dspec.name}_rich.gif"),
                        guidance_w=args.guidance_w,
                    )
                else:
                    _make_rich_gif(
                        gif_frames, rich_step_data, sigma,
                        os.path.join(gif_dir, f"{dspec.name}_rich.gif"),
                    )
            if args.save_gif:
                _save_gif(gif_frames, os.path.join(gif_dir, f"{dspec.name}.gif"))

        print(f"  {dspec.name:<28}  success={sr:.3f}  return={mr:8.3f}")
        rows.append(
            {
                "task": args.task,
                "variant": variant,
                "disruption_name": dspec.name,
                "disruption_type": dspec.noise_factor,
                "noise_type": dspec.noise_type,
                "sigma": f"{sigma:.4f}",
                "success_rate": f"{sr:.4f}",
                "mean_return": f"{mr:.4f}",
                "n_episodes": args.episodes,
            }
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults  → {csv_path}")
    if args.save_gif:
        print(f"GIFs     → {gif_dir}/")
    _print_summary(rows)


def _print_summary(rows: list[dict]) -> None:
    print(
        f"\n{'Disruption':<28} {'sigma':>6} {'success':>8} {'return':>10}"
    )
    print("-" * 56)
    prev_dtype = None
    for r in rows:
        if r["disruption_type"] != prev_dtype:
            if prev_dtype is not None:
                print()
            prev_dtype = r["disruption_type"]
        print(
            f"  {r['disruption_name']:<26} {r['sigma']:>6}"
            f" {r['success_rate']:>8} {r['mean_return']:>10}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate WOLF diffuser on a Robust-Gymnasium disruption grid"
    )
    parser.add_argument(
        "--task", required=True, choices=sorted(_ROBUST_TASK_TO_ENV),
        help="Task key, e.g. fetch_push",
    )
    parser.add_argument(
        "--variant", required=True, choices=["ddpm", "flow_matching", "igso3"],
        help="Diffuser variant matching the checkpoint",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Path to .pt checkpoint (default: artifacts/<task>/diffuser/<variant>/best.pt)",
    )
    parser.add_argument(
        "--episodes", type=int, default=20,
        help="Rollouts per disruption condition",
    )
    parser.add_argument(
        "--guidance_w", type=float, default=0.0,
        help="Guidance strength w in [0, 1].  0 = unguided baseline.",
    )
    # -- outer loop PID (control-time) --
    parser.add_argument(
        "--pid_kp", type=float, default=1.0,
        help="Outer PID proportional gain.  Effective scale = pid_kp * guidance_w * sigma_tau.",
    )
    parser.add_argument(
        "--pid_ki", type=float, default=0.0,
        help="Outer PID integral gain.  Add when systematic drift persists under large disruption.",
    )
    parser.add_argument(
        "--pid_kd", type=float, default=0.0,
        help="Outer PID derivative gain.  Add when e(t) oscillates across env steps.",
    )
    parser.add_argument(
        "--pid_integral_clamp", type=float, default=1.0,
        help="Anti-windup clamp on outer loop integral state.",
    )
    # -- inner loop PID (denoising-time) --
    parser.add_argument(
        "--kd_d", type=float, default=0.0,
        help="Inner (denoising-time) derivative gain.  Damps ê_τ oscillation across τ steps.",
    )
    parser.add_argument(
        "--ki_d", type=float, default=0.0,
        help="Inner (denoising-time) integral gain.  Add when guidance consistently undershoots u*.",
    )
    parser.add_argument(
        "--integral_clamp_d", type=float, default=1.0,
        help="Anti-windup clamp on inner loop integral state.",
    )
    parser.add_argument(
        "--gamma", type=float, default=0.99,
        help="Horizon-decay base for denoising guidance",
    )
    parser.add_argument(
        "--sweep_yaml", default=None,
        help="Path to a disruption sweep YAML (configs/disruption_sweeps/*.yaml). "
             "When provided, overrides --disruption_types and --sigmas.",
    )
    parser.add_argument(
        "--disruption_types", nargs="+",
        default=["state", "action", "dynamics"],
        help="Which noise factors to sweep (ignored when --sweep_yaml is set)",
    )
    parser.add_argument(
        "--sigmas", type=float, nargs="+",
        default=[0.0, 0.05, 0.1, 0.2, 0.5],
        help="Gaussian noise sigma values (ignored when --sweep_yaml is set).",
    )
    parser.add_argument(
        "--save_gif", action="store_true", default=True,
        help="Save a plain robot-render GIF for the first episode of each condition (default: on)",
    )
    parser.add_argument(
        "--no_gif", dest="save_gif", action="store_false",
        help="Disable plain GIF saving",
    )
    parser.add_argument(
        "--rich_gif", action="store_true", default=False,
        help="Save composite GIF (robot render + action time-series + goal-distance subplot). "
             "Requires matplotlib and Pillow.  Only supported for ddpm/igso3 variants.",
    )
    parser.add_argument(
        "--warm_start_tau", type=int, default=0,
        help="Warm-start noise level for LocoController (0 = disabled).  "
             "Denoising resumes from the previous plan forward-diffused to this tau instead of "
             "sampling from scratch.  Improves trajectory continuity across replanning steps.  "
             "Recommended range: 100–400 (lower = more continuity, less correction).",
    )
    parser.add_argument(
        "--num_inference_steps", type=int, default=None,
        help="DDIM inference steps for LocoController (None = full DDPM).  "
             "Pass e.g. 50 for ~20× faster evaluation with minimal quality loss.",
    )
    parser.add_argument(
        "--k_exec", type=int, default=1,
        help="Steps executed per plan before replanning.  Warm-start shifts the plan "
             "by this many steps.  Default 1 (replan every step).",
    )
    parser.add_argument("--seed", type=int, default=0)

    # -- correction method --
    parser.add_argument(
        "--correction_method", choices=["none", "lora"], default="none",
        help="Observation correction method applied before the diffuser.\n"
             "  none  — no correction (default, original behaviour)\n"
             "  lora  — LoRA obs normalizer with online adaptation (see lora_normalizer.py)",
    )
    # LoRA hyper-parameters (only used when --correction_method lora)
    parser.add_argument(
        "--lora_rank", type=int, default=8,
        help="LoRA rank r.  Larger = more expressive.  Default 8.",
    )
    parser.add_argument(
        "--lora_uncertainty_threshold", type=float, default=0.5,
        help="Uncertainty (inter-sample variance) threshold that triggers LoRA adaptation.",
    )
    parser.add_argument(
        "--lora_adapt_every", type=int, default=20,
        help="Check uncertainty and possibly adapt every N env steps.",
    )
    parser.add_argument(
        "--lora_lambda_id", type=float, default=0.1,
        help="Identity-regularization weight λ in the LoRA adaptation loss.",
    )
    parser.add_argument(
        "--lora_lr", type=float, default=1e-3,
        help="Learning rate for LoRA adaptation.",
    )
    parser.add_argument(
        "--lora_adapt_steps", type=int, default=5,
        help="Gradient steps per LoRA adaptation trigger.",
    )
    parser.add_argument(
        "--lora_buffer_size", type=int, default=64,
        help="Max observations buffered between LoRA adaptations.",
    )
    parser.add_argument(
        "--lora_uncertainty_tau", type=int, default=100,
        help="Noise level τ used by UncertaintyMonitor.  Mid-range (T//4 to T//2) is recommended.",
    )
    parser.add_argument(
        "--lora_uncertainty_samples", type=int, default=5,
        help="Number of independent denoising samples for uncertainty estimation.",
    )

    parser.add_argument(
        "--out_dir", default=None,
        help="Override output directory (default: auto from WOLF_ARTIFACT_ROOT + task family)",
    )
    args = parser.parse_args()
    evaluate(args)
