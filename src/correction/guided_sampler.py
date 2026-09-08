"""Denoising-time PID-guided reverse SDE (WOLF README Section 3.2).

Two-level control architecture
-------------------------------
  Level 1 — control frequency (one call per env step, in controller.py):
      e(t)         = manifold.compute_error(q̂_{t}, q_real_t)          # prediction vs sensor
      u*(t)        = K_p e(t) + K_i Σe + K_d Δe                       # control-time PID
      This is the *target correction* the denoising loop must achieve.

  Level 2 — denoising frequency (inner loop, τ: T→0, this file):
      corr_τ       = manifold.compute_error(q̂_τ, q_ref)               # Tweedie vs q_ref
      ê_τ          = u*(t) − corr_τ                                     # residual
      û_τ          = ê_τ + κ_i Î_τ + κ_d (ê_τ − ê_{τ+1})             # denoising PID
      ε̃_θ          = ε_θ − σ_τ · w · Γ ⊙ PushFwd(q_ref, û_τ)          # guided eps

Mathematical details
--------------------
Tweedie formula:
    x̂₀(τ) = (x_τ − σ_τ ε_θ) / √ᾱ_τ,   σ_τ = √(1−ᾱ_τ)

Effect of subtracting c from ε on x̂₀:
    x̂₀_guided = x̂₀_orig + σ_τ²/√ᾱ_τ · c = x̂₀_orig + (1−ᾱ_τ)/√ᾱ_τ · c
    → subtracting from ε ADDS to x̂₀. ✓

Sign convention (verified in README Section 3.2):
    ê_τ > 0  →  û_τ > 0  →  u_ambient > 0  →  x̂₀ increases  →  corr_τ grows  →  ê_τ shrinks ✓
    D_τ = κ_d (ê_τ − ê_{τ+1}) = κ_d (corr_{τ+1} − corr_τ)
         < 0 when converging  →  damping prevents overshoot ✓

Degenerate cases:
    κ_d = κ_i = 0  →  û_τ = ê_τ = u* − corr_τ   (adaptive P-only, still better than constant)
    κ_d = κ_i = 0, corr_τ ≡ 0  →  û_τ = u*        (recovers original constant-bias behavior)
    u* = 0 (first control step)  →  no guidance applied (bypass flag)

For Fetch (all-Euclidean):
    push_forward is identity; corr_τ = q̂_τ − q_ref; the formula is the original ℝ⁵ version.
For tasks with SO(3):
    push_forward uses quaternion kinematics δq = ½ q_ref ⊗ (0, û_lie).

Fast inference
--------------
Pass num_inference_steps < schedule.num_timesteps to use DDIM (deterministic, η=0) with
a strided timestep schedule.  50 steps is typically sufficient for evaluation.

    DDIM step (τ → τ_prev, any stride):
        x̂₀   = (x_τ − σ_τ · ε̃_θ) / √ᾱ_τ
        x_{τ_prev} = √ᾱ_{τ_prev} · x̂₀ + √(1−ᾱ_{τ_prev}) · ε̃_θ

The guidance mechanism (corr_τ, ê_τ, push_forward) is identical for both DDPM and DDIM
because it only requires the unguided Tweedie prediction and the guided ε̃, neither of
which depends on the step size.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from src.correction.manifold import StateManifold
from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser
from src.diffuser.training.so3_normalizer import (
    SO3SliceNormalizer,
    compute_guidance_u_ambient,
    denormalize_x_so3,
)

# ManifoldTrainingConfig imported lazily in guided_flow_sample to avoid circular import risk


def horizon_decay(horizon: int, gamma: float, device=None) -> torch.Tensor:
    """Γ = (γ⁰, …, γ^{H−1}) — near-term predicted states corrected more (README 3.2)."""
    g = torch.as_tensor(gamma, dtype=torch.float32, device=device)
    return torch.pow(g, torch.arange(horizon, device=device, dtype=torch.float32))


def _make_ddim_schedule(
    num_timesteps: int,
    num_inference_steps: int,
) -> tuple[list[int], list[int]]:
    """Return (tau_seq, tau_prev_seq) for DDIM with num_inference_steps evenly-spaced timesteps.

    tau_seq[i] > tau_seq[i+1]; tau_prev_seq[i] = tau_seq[i+1] (or -1 for the final step).
    Uses round() so the endpoints 0 and num_timesteps-1 are always included.
    """
    ts = np.round(
        np.linspace(0, num_timesteps - 1, num_inference_steps)
    ).astype(int)[::-1].tolist()
    tau_prev_seq = ts[1:] + [-1]
    return ts, tau_prev_seq


def _project_obs_step(
    model: TrajectoryDiffuser,
    z_t: torch.Tensor,
    x_hat_0: torch.Tensor,
    tau: int,
    alpha_bar_tau: torch.Tensor,
    sigma_tau: torch.Tensor,
    n_steps: int,
    lr: float,
    lam: float,
) -> torch.Tensor:
    """Project z_t toward the valid observation manifold using the diffuser as a prior.

    Uses the current Tweedie estimate x_hat_0 as a proxy for the clean trajectory.
    Minimises:
        L(z) = ‖ε_θ(√ᾱ·x̂₀ + σ·ε, τ, z) − ε‖²  +  λ·‖z − z_noisy‖²
                ──────────────────────────────────      ─────────────────
                manifold score consistency               anchor (no drift)

    The model weights are frozen; only z receives gradient updates.
    Returns updated z (detached from graph).
    """
    sqrt_ab = torch.sqrt(alpha_bar_tau)

    with torch.enable_grad():
        z = z_t.clone().requires_grad_(True)
        z_anchor = z_t.detach()
        tau_batch = torch.full(
            (z.shape[0],), tau, dtype=torch.long, device=z.device
        )

        for _ in range(n_steps):
            # Re-noise the Tweedie estimate to noise level τ
            noise = torch.randn_like(x_hat_0)
            x_noised = sqrt_ab * x_hat_0.detach() + sigma_tau * noise

            # Predicted noise under candidate z; gradient flows through z only
            eps_pred = model(x_noised, tau_batch, z)

            score_loss  = ((eps_pred - noise) ** 2).mean()
            anchor_loss = lam * ((z - z_anchor) ** 2).mean()
            (grad,) = torch.autograd.grad(score_loss + anchor_loss, z)
            z = (z - lr * grad).detach().requires_grad_(True)

    return z.detach()


@torch.no_grad()
def guided_sample(
    model: TrajectoryDiffuser,
    schedule: NoiseSchedule,
    z_t: torch.Tensor,
    u_pid_lie: np.ndarray,
    manifold: StateManifold,
    q_hat_prev: np.ndarray | None,
    w: float,
    gamma: float,
    success: torch.Tensor | None = None,
    kd_d: float = 0.0,
    ki_d: float = 0.0,
    integral_clamp_d: float = 1.0,
    num_inference_steps: int | None = None,
    normalizer_mean: np.ndarray | None = None,
    normalizer_std: np.ndarray | None = None,
    so3_normalizers: list[SO3SliceNormalizer] | None = None,
    prediction_type: str = "eps",
    delta_q_model: bool = False,
    x_init: torch.Tensor | None = None,
    start_tau: int | None = None,
    z_proj_steps: int = 0,
    z_proj_lr: float = 0.01,
    z_proj_lam: float = 0.1,
    z_proj_interval: int = 1,
    z_proj_tau_max: int | None = None,
) -> torch.Tensor:
    """Full denoising-time PID-guided reverse diffusion loop (τ: T→0).

    Supports two sampling strategies controlled by num_inference_steps:
      * None (default)             — DDPM ancestral sampling, T steps (original behaviour).
      * int < schedule.num_timesteps — DDIM deterministic sampling, num_inference_steps
                                       evenly-spaced steps.  ~20× faster at 50 steps with
                                       minimal quality degradation for evaluation purposes.

    Args:
        z_t:                  Current real observation, shape (1, obs_dim), for adaLN.
        u_pid_lie:            Control-time PID correction in Lie algebra, shape (lie_dim,).
                              Computed once per control step; serves as the guidance target u*.
        manifold:             Task's StateManifold — error computation and push_forward.
        q_hat_prev:           Previous control step's diffuser q-prediction, shape (ambient_dim,).
                              Used as q_ref for corr_τ computation and push_forward.
                              None on the first control step → guidance bypassed.
        w:                    Guidance strength (scales the whole denoising PID signal).
        gamma:                Horizon-decay base Γ.
        kd_d:                 Denoising-time derivative gain κ_d (default 0 = disabled).
        ki_d:                 Denoising-time integral gain  κ_i (default 0 = disabled).
        integral_clamp_d:     Anti-windup clamp on denoising integral state (default 1.0).
        success:              If model.condition_on_success, always pass 1 at sampling time.
        num_inference_steps:  Number of denoising steps.  None → full DDPM (T steps).
                              Pass e.g. 50 for DDIM fast inference.
        delta_q_model:        When True the model predicts Δq in Lie algebra coordinates
                              (lie_dim, all Euclidean) rather than absolute q (ambient_dim).
                              Affects corr_τ computation (flat subtraction instead of
                              manifold.compute_error) and push-forward (identity instead of
                              quaternion kinematics).
        x_init:               Warm-start noisy tensor in normalized model space, shape
                              (batch, H, step_dim).  When provided, denoising begins from
                              this tensor instead of fresh Gaussian noise.  Must be paired
                              with start_tau.
        start_tau:            Noise level (0 < start_tau < T) of x_init.  Denoising runs
                              only from start_tau down to 0, skipping the noisier steps.
                              Has no effect when x_init is None.
        z_proj_steps:         Number of gradient steps per observation projection call
                              (0 = disabled, default).  Each call adds one forward pass.
        z_proj_lr:            Learning rate for z projection gradient steps (default 0.01).
        z_proj_lam:           Anchor weight λ keeping z close to z_noisy (default 0.1).
        z_proj_interval:      Apply projection every N denoising steps (default 1 = every step).
        z_proj_tau_max:       Only apply projection when τ ≤ this value.  None = always.
                              Setting to schedule.num_timesteps//2 restricts projection to the
                              second half of denoising where Tweedie is more reliable.
    """
    device = z_t.device
    horizon = model.horizon
    batch = z_t.shape[0]

    if getattr(model, "condition_on_success", False) and success is None:
        success = torch.ones(batch, dtype=torch.long, device=device)

    # Normalizer slices (q dims only — guidance bias lives in q space).
    # When normalizer is None the model was trained without normalization (backward compat).
    q_dim = model.q_ambient_dim
    if normalizer_mean is not None:
        q_std_np  = normalizer_std[:q_dim]    # (q_dim,) float32
        q_mean_np = normalizer_mean[:q_dim]   # (q_dim,) float32
    else:
        q_std_np = q_mean_np = None

    # Reference quaternion for push_forward and compute_error.
    # On the first control step q_hat_prev is None; bypass all guidance.
    bypass = q_hat_prev is None or np.linalg.norm(u_pid_lie) < 1e-9
    q_ref = (
        np.zeros(manifold.ambient_dim, dtype=np.float32)
        if q_hat_prev is None
        else q_hat_prev
    )

    gamma_vec = horizon_decay(horizon, gamma, device=device)  # (H,)

    # Denoising-time PID state (initialized fresh for every planning call)
    e_prev_lie: np.ndarray | None = None
    integral_lie = np.zeros(manifold.lie_dim, dtype=np.float32)

    # ── Build timestep sequence ───────────────────────────────────────────────
    use_ddim = (
        num_inference_steps is not None
        and 0 < num_inference_steps < schedule.num_timesteps
    )
    if use_ddim:
        tau_seq, tau_prev_seq = _make_ddim_schedule(
            schedule.num_timesteps, num_inference_steps
        )
    else:
        tau_seq = list(range(schedule.num_timesteps - 1, -1, -1))
        tau_prev_seq = None  # unused in DDPM path

    # Warm start: trim tau_seq to only the steps at or below start_tau so that
    # denoising resumes from x_init rather than regenerating from scratch.
    if x_init is not None and start_tau is not None:
        if use_ddim:
            pairs = [
                (t, tp) for t, tp in zip(tau_seq, tau_prev_seq) if t <= start_tau
            ]
            tau_seq     = [p[0] for p in pairs] if pairs else [0]
            tau_prev_seq = [p[1] for p in pairs] if pairs else [-1]
        else:
            tau_seq = [t for t in tau_seq if t <= start_tau]
        x_tau = x_init.to(device)
    else:
        x_tau = torch.randn(batch, horizon, model.step_dim, device=device)

    for step_i, tau in enumerate(tau_seq):
        tau_batch = torch.full((batch,), tau, dtype=torch.long, device=device)

        # Compute noise schedule quantities before model call so x0→eps conversion
        # can use them immediately below.
        sigma_tau = schedule.sigma(tau)          # √(1−ᾱ_τ), CPU scalar tensor
        alpha_bar_tau = schedule.alpha_bars[tau] # ᾱ_τ,       CPU scalar tensor
        sqrt_ab = torch.sqrt(alpha_bar_tau)      # √ᾱ_τ — used by guidance and DDIM step

        raw_pred = model(x_tau, tau_batch, z_t, success=success)
        if prediction_type == "x0":
            # Convert x0 prediction to eps_equiv for the rest of the loop.
            # Tweedie rearranged: eps = (x_tau − √ᾱ · x0_pred) / √(1−ᾱ)
            eps = (x_tau - sqrt_ab * raw_pred) / (sigma_tau + 1e-8)
        else:
            eps = raw_pred

        # ------------------------------------------------------------------ #
        # Denoising-time PID                                                  #
        # ------------------------------------------------------------------ #
        # Tweedie x̂₀ estimate — needed by all branches and the guidance step.
        x_hat_0 = (x_tau - sigma_tau * eps) / sqrt_ab   # (batch, H, step_dim)

        # ── Observation projection ──────────────────────────────────────────
        # Project z_t toward the valid observation manifold M_z learned by the
        # prior.  Applied only when enabled (z_proj_steps > 0) and when Tweedie
        # is reliable enough (τ ≤ z_proj_tau_max).
        _tau_ok = (z_proj_tau_max is None) or (tau <= z_proj_tau_max)
        if (
            z_proj_steps > 0
            and not bypass
            and _tau_ok
            and step_i % z_proj_interval == 0
        ):
            z_t = _project_obs_step(
                model, z_t, x_hat_0, tau,
                alpha_bar_tau=alpha_bar_tau,
                sigma_tau=sigma_tau,
                n_steps=z_proj_steps,
                lr=z_proj_lr,
                lam=z_proj_lam,
            )
            # Re-run model with projected z and refresh Tweedie estimate
            raw_pred = model(x_tau, tau_batch, z_t, success=success)
            if prediction_type == "x0":
                eps = (x_tau - sqrt_ab * raw_pred) / (sigma_tau + 1e-8)
            else:
                eps = raw_pred
            x_hat_0 = (x_tau - sigma_tau * eps) / sqrt_ab

        if bypass:
            # First control step or zero guidance: no correction.
            u_d = u_pid_lie  # shape (lie_dim,), all-zero when bypass via u* norm check

        elif delta_q_model:
            # ── Delta-q model: both q_hat_tau and q_ref live in Lie algebra space ─
            # The model's q_ambient_dim equals lie_dim; all dimensions are Euclidean.
            # No SO(3) Log map or push-forward needed — flat arithmetic throughout.
            q_hat_tau = x_hat_0[0, 0, : model.q_ambient_dim].cpu().numpy()  # (lie_dim,)
            # Euclidean denorm only (no SO(3) slice in lie-space delta_q)
            if q_std_np is not None:
                q_hat_tau = q_hat_tau * q_std_np + q_mean_np
            # Flat correction: how much of the target Δq is already in the Tweedie prediction
            corr_tau = q_hat_tau - q_ref   # (lie_dim,)
            e_tau    = u_pid_lie - corr_tau
            u_d      = e_tau.copy()
            if ki_d != 0.0:
                integral_lie += e_tau
                integral_lie[:] = np.clip(integral_lie, -integral_clamp_d, integral_clamp_d)
                u_d = u_d + ki_d * integral_lie
            if kd_d != 0.0 and e_prev_lie is not None:
                u_d = u_d + kd_d * (e_tau - e_prev_lie)
            e_prev_lie = e_tau

        else:
            # ── Absolute-q model: manifold-aware error + push-forward ──────────
            # 1. Predicted q at first horizon step (ambient coordinates)
            q_hat_tau = x_hat_0[0, 0, : model.q_ambient_dim].cpu().numpy()  # (ambient_dim,)

            # Denormalize q to original space before computing the manifold error.
            # q_ref is always in original space (set from the previous step's denormalized
            # output, or np.zeros when bypassed).
            # Step 1: Euclidean denorm (identity for SO(3) dims: std=1, mean=0)
            if q_std_np is not None:
                q_hat_tau = q_hat_tau * q_std_np + q_mean_np
            # Step 2: SO(3) Lie-algebra denorm — override the SO(3) slice
            if so3_normalizers:
                for n in (so3_normalizers or []):
                    if n.slice_start < q_dim:
                        sl = n.step_slice
                        q_hat_tau[sl] = n.denormalize_np(q_hat_tau[sl].reshape(1, 4)).reshape(4)

            # 3. Correction already present in the prediction (Lie algebra)
            #    corr_τ = Log(R_q̂_τ · R_ref⁻¹)  for SO(3);  q̂_τ − q_ref  for Euclidean
            corr_tau = manifold.compute_error(q_hat_tau, q_ref)  # (lie_dim,)

            # 4. Denoising residual error:  ê_τ = u* − corr_τ
            e_tau = u_pid_lie - corr_tau  # (lie_dim,)

            # 5. Denoising-time PID (κ_p = 1 implicit)
            u_d = e_tau.copy()

            if ki_d != 0.0:
                integral_lie += e_tau
                integral_lie[:] = np.clip(integral_lie, -integral_clamp_d, integral_clamp_d)
                u_d = u_d + ki_d * integral_lie

            if kd_d != 0.0 and e_prev_lie is not None:
                # D_τ = ê_τ − ê_{τ+1}  (forward denoising direction: τ decreasing)
                # = corr_{τ+1} − corr_τ
                # < 0 when converging → damping; > 0 when diverging → extra push
                u_d = u_d + kd_d * (e_tau - e_prev_lie)

            e_prev_lie = e_tau  # store for next iteration's D term

        # ------------------------------------------------------------------ #
        # Push-forward and apply to ε                                         #
        # ------------------------------------------------------------------ #
        if delta_q_model:
            # Lie-algebra space is all Euclidean: divide by std, no push-forward.
            if q_std_np is not None:
                u_ambient = u_d / q_std_np
            else:
                u_ambient = u_d
        else:
            # Compute guidance bias in the model's normalized space.
            # Euclidean dims: u_ambient / std_q.
            # SO(3) dims:     push_forward(q_ref_norm, u_lie/σ)  [handled by helper].
            u_ambient = compute_guidance_u_ambient(
                manifold, q_ref, u_d,
                so3_normalizers=so3_normalizers or [],
                euc_q_std=q_std_np,
            )
        u_ambient_t = torch.as_tensor(u_ambient, dtype=torch.float32, device=device)

        # Horizon-decay mask: (H, ambient_dim)
        guidance_per_step = gamma_vec.unsqueeze(-1) * u_ambient_t.unsqueeze(0)
        guidance_bias = torch.zeros(1, horizon, model.step_dim, device=device)
        guidance_bias[0, :, : model.q_ambient_dim] = guidance_per_step

        # DPS-style Tweedie chain rule: apply guidance directly to x̂₀ (not ε).
        # x̂₀_guided = x̂₀ + w · Γ ⊙ u_ambient
        # This ensures guidance scale is independent of noise level τ.
        # The original ε is preserved for the "direction" component of DDIM/DDPM.
        x_hat_0_guided = x_hat_0 + w * guidance_bias

        # ------------------------------------------------------------------ #
        # Reverse step: DDPM or DDIM                                          #
        # ------------------------------------------------------------------ #
        if use_ddim:
            # DDIM deterministic step (η = 0), DPS-style:
            #   x̂₀_guided = x̂₀ + w · guidance_bias  (modified clean prediction)
            #   x_{τ_prev} = √ᾱ_{τ_prev} · x̂₀_guided + √(1−ᾱ_{τ_prev}) · ε
            # Original ε (not eps_tilde) used for direction term — matches DPS.
            tau_prev = tau_prev_seq[step_i]
            if tau_prev >= 0:
                ab_prev = schedule.alpha_bars[tau_prev]
                x_tau = (
                    torch.sqrt(ab_prev) * x_hat_0_guided
                    + torch.sqrt(1.0 - ab_prev) * eps
                )
            else:
                x_tau = x_hat_0_guided  # final step: clean prediction
        else:
            # DDPM ancestral sampling: derive ε from guided x̂₀, then ancestral step.
            # eps_from_guided = (x_τ − √ᾱ · x̂₀_guided) / σ_τ
            eps_from_guided = (x_tau - sqrt_ab * x_hat_0_guided) / (sigma_tau + 1e-8)
            alpha_tau = schedule.alphas[tau]
            mean = (
                x_tau - (1 - alpha_tau) / torch.sqrt(1 - alpha_bar_tau) * eps_from_guided
            ) / torch.sqrt(alpha_tau)

            if tau > 0:
                x_tau = mean + torch.sqrt(schedule.betas[tau]) * torch.randn_like(x_tau)
            else:
                x_tau = mean

    # Denormalize to original data space before returning.
    # Step 1: Euclidean denorm (identity for SO(3) dims: mean=0, std=1)
    if normalizer_mean is not None:
        mean_t = torch.as_tensor(normalizer_mean, dtype=x_tau.dtype, device=device)
        std_t  = torch.as_tensor(normalizer_std,  dtype=x_tau.dtype, device=device)
        x_tau = x_tau * std_t + mean_t
    # Step 2: SO(3) Lie-algebra denorm
    if so3_normalizers:
        denormalize_x_so3(x_tau, so3_normalizers, device)

    # Renormalize SO(3) quaternion slices pushed off the unit sphere by the flat diffuser.
    # Skip when delta_q_model=True: in that case model.q_ambient_dim = lie_dim (e.g. 26 for
    # Ant), so the q slice is in Lie algebra coordinates — there are no quaternion slices to
    # renormalize and applying manifold.renormalize (which expects ambient_dim) would corrupt
    # the first 4 Lie-algebra values by treating them as a quaternion.
    if not delta_q_model:
        q_hat_np = x_tau[0, 0, : model.q_ambient_dim].cpu().numpy()
        q_hat_np = manifold.renormalize(q_hat_np)
        x_tau[0, 0, : model.q_ambient_dim] = torch.as_tensor(
            q_hat_np, dtype=x_tau.dtype, device=device
        )

    return x_tau


@torch.no_grad()
def guided_flow_sample(
    model: TrajectoryDiffuser,
    z_t: torch.Tensor,
    u_pid_lie: np.ndarray,
    manifold: StateManifold,
    manifold_cfg,
    q_hat_prev: np.ndarray | None,
    w: float,
    gamma: float,
    num_steps: int = 100,
    num_timesteps: int = 1000,
    kd_d: float = 0.0,
    ki_d: float = 0.0,
    integral_clamp_d: float = 1.0,
    normalizer_mean: np.ndarray | None = None,
    normalizer_std: np.ndarray | None = None,
    so3_normalizers: list[SO3SliceNormalizer] | None = None,
) -> torch.Tensor:
    """PID-guided Flow Matching Euler integration (t: 0 → 1).

    Analog of guided_sample() for flow_matching checkpoints.  The denoising-time PID
    structure is identical; only the guidance formula differs:

        DDPM:  ε̃  = ε − σ_τ · w · Γ ⊙ push_forward(q_ref, û_t)
        FM:    ṽ   = v + w · Γ ⊙ push_forward(q_ref, û_t) / max(1−t, 1e−4)

    Both produce the same Tweedie shift Δx̂₁ = +w · Γ ⊙ u_ambient (in expectation),
    keeping the interpretation of u_d identical across variants.

    FM Tweedie (Euclidean):
        x̂₁(t) = x_t + (1−t) · v_θ

    For tasks with SO(3) in the *q* representation (Shadow Hand, Adroit), the Tweedie
    for the q-slice should use the geodesic: q̂₁ = Exp_{q_t}(ω·(1−t)).
    Fetch tasks have all-Euclidean q, so the Euclidean Tweedie is exact here.

    SO(3) dims in the *action/step* representation (manifold_cfg.so3_slices) are stepped
    via the Riemannian Euler step, identical to the unguided flow_sample().

    Args:
        model:           TrajectoryDiffuser trained with fm_loss.
        z_t:             Current observation, shape (1, obs_dim).
        u_pid_lie:       Control-time PID signal in Lie algebra, shape (lie_dim,).
        manifold:        Task StateManifold — compute_error / push_forward.
        manifold_cfg:    ManifoldTrainingConfig — SO(3) slices and source distribution.
        q_hat_prev:      Previous planning step's q prediction, shape (ambient_dim,).
                         None on the first control step → guidance bypassed.
        w:               Guidance strength.
        gamma:           Horizon-decay base Γ.
        num_steps:       Euler integration steps (default 100; FM needs no DDIM trick).
        num_timesteps:   Must match T used during FM training.
        kd_d, ki_d:      Denoising-time PID gains (same semantics as guided_sample).
        integral_clamp_d: Anti-windup clamp.
    """
    from src.diffuser.training.manifold_ops import (
        quat_exp_step,
        quat_pull_back_batch,
        random_unit_quaternions,
    )

    device = z_t.device
    horizon = model.horizon
    batch = z_t.shape[0]
    dt = 1.0 / num_steps

    # Normalizer slices (same semantics as guided_sample)
    q_dim = model.q_ambient_dim
    if normalizer_mean is not None:
        q_std_np  = normalizer_std[:q_dim]
        q_mean_np = normalizer_mean[:q_dim]
    else:
        q_std_np = q_mean_np = None

    bypass = q_hat_prev is None or np.linalg.norm(u_pid_lie) < 1e-9
    q_ref = (
        np.zeros(manifold.ambient_dim, dtype=np.float32)
        if q_hat_prev is None
        else q_hat_prev
    )

    gamma_vec = horizon_decay(horizon, gamma, device=device)

    e_prev_lie: np.ndarray | None = None
    integral_lie = np.zeros(manifold.lie_dim, dtype=np.float32)

    # ── Source distribution ───────────────────────────────────────────────────
    x_t = torch.randn(batch, horizon, model.step_dim, device=device, dtype=z_t.dtype)
    for sl_cfg in manifold_cfg.so3_slices:
        x_t[..., sl_cfg.step_slice] = random_unit_quaternions(
            (batch, horizon), device=device, dtype=z_t.dtype
        )

    # ── Euler ODE integration ─────────────────────────────────────────────────
    for i in range(num_steps):
        t_float = i * dt
        one_minus_t = max(1.0 - t_float, 1e-4)

        t_int = torch.tensor(
            [int(t_float * (num_timesteps - 1))], dtype=torch.long, device=device
        ).expand(batch)

        v = model(x_t, t_int, z_t)  # (batch, H, step_dim)

        # ------------------------------------------------------------------ #
        # FM Tweedie: x̂₁ ≈ x_t + (1−t)·v  (Euclidean — exact for Fetch q)  #
        # ------------------------------------------------------------------ #
        x_hat_1 = x_t + one_minus_t * v  # (batch, H, step_dim)

        # ------------------------------------------------------------------ #
        # Denoising-time PID (identical structure to DDPM guided_sample)      #
        # ------------------------------------------------------------------ #
        if bypass:
            u_d = u_pid_lie
        else:
            q_hat_t = x_hat_1[0, 0, : model.q_ambient_dim].cpu().numpy()
            if q_std_np is not None:
                q_hat_t = q_hat_t * q_std_np + q_mean_np
            if so3_normalizers:
                for n in so3_normalizers:
                    if n.slice_start < q_dim:
                        sl = n.step_slice
                        q_hat_t[sl] = n.denormalize_np(q_hat_t[sl].reshape(1, 4)).reshape(4)
            corr_t = manifold.compute_error(q_hat_t, q_ref)
            e_t = u_pid_lie - corr_t
            u_d = e_t.copy()

            if ki_d != 0.0:
                integral_lie += e_t
                integral_lie[:] = np.clip(integral_lie, -integral_clamp_d, integral_clamp_d)
                u_d = u_d + ki_d * integral_lie

            if kd_d != 0.0 and e_prev_lie is not None:
                u_d = u_d + kd_d * (e_t - e_prev_lie)

            e_prev_lie = e_t

        # ------------------------------------------------------------------ #
        # Push-forward and modify velocity field                              #
        # ------------------------------------------------------------------ #
        u_ambient = compute_guidance_u_ambient(
            manifold, q_ref, u_d,
            so3_normalizers=so3_normalizers or [],
            euc_q_std=q_std_np,
        )
        u_ambient_t = torch.as_tensor(u_ambient, dtype=torch.float32, device=device)

        guidance_per_step = gamma_vec.unsqueeze(-1) * u_ambient_t.unsqueeze(0)
        guidance_bias = torch.zeros(1, horizon, model.step_dim, device=device)
        guidance_bias[0, :, : model.q_ambient_dim] = guidance_per_step

        # ṽ = v + w · Γ ⊙ push_forward(q_ref, û_t) / (1−t)
        v_tilde = v + w * guidance_bias / one_minus_t

        # ------------------------------------------------------------------ #
        # Euler step — Euclidean + SO(3) geodesic for step-space SO(3) dims  #
        # ------------------------------------------------------------------ #
        x_t_new = x_t + v_tilde * dt

        for sl_cfg in manifold_cfg.so3_slices:
            sl = sl_cfg.step_slice
            v_lie = quat_pull_back_batch(x_t[..., sl], v_tilde[..., sl])
            x_t_new[..., sl] = quat_exp_step(x_t[..., sl], v_lie * dt)

        x_t = x_t_new

    # Denormalize to original data space before returning.
    if normalizer_mean is not None:
        mean_t = torch.as_tensor(normalizer_mean, dtype=x_t.dtype, device=device)
        std_t  = torch.as_tensor(normalizer_std,  dtype=x_t.dtype, device=device)
        x_t = x_t * std_t + mean_t
    if so3_normalizers:
        denormalize_x_so3(x_t, so3_normalizers, device)

    # Renormalize q quaternion slices (no-op for Fetch, which has Euclidean q).
    # Must happen after denormalization.
    q_hat_np = x_t[0, 0, : model.q_ambient_dim].cpu().numpy()
    q_hat_np = manifold.renormalize(q_hat_np)
    x_t[0, 0, : model.q_ambient_dim] = torch.as_tensor(
        q_hat_np, dtype=x_t.dtype, device=device
    )

    return x_t
