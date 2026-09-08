"""LoRA-based observation normalizer for test-time dynamics adaptation (WOLF).

Architecture
------------
obs^perturbed  →  LoRAObsNormalizer  →  obs^nominal-like  →  frozen diffuser

The normalizer applies a low-rank perturbation to the observation vector:
    z' = z + z @ A @ B   (W' = I + AB^T, B initialized to zero → identity initially)

Adaptation signal
-----------------
When the frozen diffuser's prediction uncertainty exceeds a threshold (measured as
variance across multiple denoising samples), the normalizer parameters (A, B) are
updated via gradient descent on:

    L = E_t [ ||eps_theta(x_t, t, lora(z)) - eps||^2 ]  +  lambda * ||lora(z) - z||^2
         ────────────────────────────────────────────────    ─────────────────────────
         DDPM self-consistency (frozen diffuser as oracle)    identity regularization

The diffuser weights are frozen; only A and B receive gradient updates.

Usage in evaluation
-------------------
Select with  --correction_method lora  in test_diffuser.py.
Combine with any ErrorMode (manifold, euclidean, …); LoRA acts at the observation
encoding stage, independently of the guidance/error-computation method.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn

from src.diffuser.modules.noise_schedule import NoiseSchedule
from src.diffuser.modules.trajectory_diffusion import TrajectoryDiffuser


# ---------------------------------------------------------------------------
# LoRA observation normalizer
# ---------------------------------------------------------------------------


class LoRAObsNormalizer(nn.Module):
    """Low-rank observation adapter: z' = z + z @ A @ B.

    B is initialized to zero so the initial map is the identity.
    A is initialized with small random values to break symmetry.

    Parameters
    ----------
    obs_dim : Dimension of the flat observation vector (= z_t.shape[-1]).
    rank    : LoRA rank r.  Larger r → more expressive, more parameters.
              Typical values: 4–16.
    device  : Torch device.
    """

    def __init__(self, obs_dim: int, rank: int = 8, device: str = "cpu"):
        super().__init__()
        self.obs_dim = obs_dim
        self.rank = rank
        self.A = nn.Parameter(
            torch.randn(obs_dim, rank, device=device) * 0.01
        )
        self.B = nn.Parameter(
            torch.zeros(rank, obs_dim, device=device)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Apply low-rank perturbation.  z: (..., obs_dim) → (..., obs_dim)."""
        return z + z @ self.A @ self.B

    def adapt_step(
        self,
        z_perturbed: torch.Tensor,       # (N, obs_dim)
        frozen_model: TrajectoryDiffuser,
        frozen_schedule: NoiseSchedule,
        x_hat_0: torch.Tensor | None = None,   # (N, H, step_dim), optional Tweedie seed
        lambda_id: float = 0.1,
        lr: float = 1e-3,
        n_steps: int = 5,
    ) -> float:
        """One adaptation mini-batch: gradient-descend A, B with diffuser frozen.

        If x_hat_0 is not provided, it is estimated from the frozen model by running
        a single denoising step at a mid-noise level.

        Returns the mean loss over gradient steps.
        """
        T = frozen_schedule.num_timesteps
        device = z_perturbed.device
        N = z_perturbed.shape[0]

        # Ensure frozen model does not accumulate gradients
        for p in frozen_model.parameters():
            p.requires_grad_(False)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        total_loss = 0.0

        with torch.no_grad():
            if x_hat_0 is None:
                # Quick Tweedie estimate at mid noise for use as the "clean" trajectory
                tau_mid = T // 2
                alpha_bar_mid = frozen_schedule.alpha_bars[tau_mid].to(device)
                sigma_mid = torch.sqrt(1.0 - alpha_bar_mid)
                x_noise_init = torch.randn(N, frozen_model.horizon, frozen_model.step_dim, device=device)
                tau_batch_mid = torch.full((N,), tau_mid, dtype=torch.long, device=device)
                # Use current LoRA-normalized z for the seed estimate
                z_seed = self.forward(z_perturbed)
                eps_seed = frozen_model(x_noise_init, tau_batch_mid, z_seed)
                x_hat_0 = ((x_noise_init - sigma_mid * eps_seed) / torch.sqrt(alpha_bar_mid)).detach()

        for _ in range(n_steps):
            optimizer.zero_grad()

            z_norm = self.forward(z_perturbed)   # grads flow through A, B

            # Sample random noise levels
            t_idx = torch.randint(0, T, (N,), device=device)
            alpha_bars_t = frozen_schedule.alpha_bars[t_idx].to(device)      # (N,)
            sigmas_t = torch.sqrt(1.0 - alpha_bars_t)                        # (N,)
            sqrt_ab_t = torch.sqrt(alpha_bars_t)                              # (N,)

            noise = torch.randn_like(x_hat_0)
            x_noisy = (
                sqrt_ab_t.view(N, 1, 1) * x_hat_0
                + sigmas_t.view(N, 1, 1) * noise
            )

            # Noise prediction with frozen weights, conditioned on LoRA-normalized obs
            eps_pred = frozen_model(x_noisy, t_idx, z_norm)

            loss_ddpm = ((eps_pred - noise) ** 2).mean()
            loss_id = lambda_id * ((z_norm - z_perturbed.detach()) ** 2).mean()
            loss = loss_ddpm + loss_id

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Re-enable gradients for the model (leave as-is for caller)
        for p in frozen_model.parameters():
            p.requires_grad_(True)

        return total_loss / n_steps


# ---------------------------------------------------------------------------
# Uncertainty monitor
# ---------------------------------------------------------------------------


class UncertaintyMonitor:
    """Estimates diffusion prediction uncertainty via inter-sample variance.

    Runs the frozen diffuser n_samples times with different random noise
    realizations at a fixed noise level tau_eval.  High variance indicates
    the observation z is out-of-distribution for the learned prior.

    Parameters
    ----------
    n_samples  : Number of independent noise realizations to compare.
    tau_eval   : Noise level at which to query the model.  Mid-range values
                 (T//4 to T//2) are more informative than very low or very
                 high noise.
    """

    def __init__(self, n_samples: int = 5, tau_eval: int = 100):
        self.n_samples = n_samples
        self.tau_eval = tau_eval

    @torch.no_grad()
    def measure(
        self,
        model: TrajectoryDiffuser,
        schedule: NoiseSchedule,
        z_t: torch.Tensor,       # (1, obs_dim) — current (possibly normalized) obs
    ) -> float:
        """Return scalar uncertainty estimate (mean variance over trajectory dimensions)."""
        device = z_t.device
        batch = z_t.shape[0]
        tau = self.tau_eval
        alpha_bar = schedule.alpha_bars[tau].to(device)
        sigma = torch.sqrt(1.0 - alpha_bar)

        tau_batch = torch.full((batch,), tau, dtype=torch.long, device=device)

        preds = []
        for _ in range(self.n_samples):
            x_noise = torch.randn(batch, model.horizon, model.step_dim, device=device)
            eps_pred = model(x_noise, tau_batch, z_t)
            x_hat_0 = (x_noise - sigma * eps_pred) / torch.sqrt(alpha_bar)
            preds.append(x_hat_0)

        preds_t = torch.stack(preds, dim=0)          # (n_samples, batch, H, step_dim)
        variance = preds_t.var(dim=0).mean().item()
        return variance


# ---------------------------------------------------------------------------
# LoRA-augmented controller
# ---------------------------------------------------------------------------


class LoRAController:
    """Wraps an existing TestTimeController with online LoRA obs normalization.

    At each control step:
      1. The raw obs is normalized via LoRAObsNormalizer before being encoded.
      2. Uncertainty is measured periodically (every lora_adapt_every steps).
      3. When uncertainty exceeds lora_uncertainty_threshold, A and B are updated
         using observations buffered since the last adaptation.

    Parameters
    ----------
    inner_controller :
        An already-constructed TestTimeController (or LocoController).
        Its _encode() is NOT called directly; LoRAController re-implements it.
    obs_dim          : Dimension of the flat observation vector.
    lora_rank        : LoRA rank (default 8).
    uncertainty_threshold :
        Scalar threshold on UncertaintyMonitor.measure().  Triggers adaptation
        when exceeded.  Tune per-task; typical range 0.1–2.0.
    lora_adapt_every : Check uncertainty and possibly adapt every N env steps.
    lora_lambda_id   : Identity-regularization weight λ in the adaptation loss.
    lora_lr          : Learning rate for LoRA parameters.
    lora_adapt_steps : Gradient steps per adaptation trigger.
    lora_buffer_size : Max obs to buffer between adaptations.
    uncertainty_tau_eval :
        Noise level used by UncertaintyMonitor.measure().
    uncertainty_n_samples :
        Number of noise samples for variance estimation.
    device           : Torch device.
    """

    def __init__(
        self,
        inner_controller,
        obs_dim: int,
        lora_rank: int = 8,
        uncertainty_threshold: float = 0.5,
        lora_adapt_every: int = 20,
        lora_lambda_id: float = 0.1,
        lora_lr: float = 1e-3,
        lora_adapt_steps: int = 5,
        lora_buffer_size: int = 64,
        uncertainty_tau_eval: int = 100,
        uncertainty_n_samples: int = 5,
        device: str = "cpu",
    ):
        self.ctrl = inner_controller
        self.device = device

        self.lora = LoRAObsNormalizer(obs_dim, rank=lora_rank, device=device)
        self.uncertainty_monitor = UncertaintyMonitor(
            n_samples=uncertainty_n_samples,
            tau_eval=uncertainty_tau_eval,
        )

        self.uncertainty_threshold = uncertainty_threshold
        self.lora_adapt_every = lora_adapt_every
        self.lora_lambda_id = lora_lambda_id
        self.lora_lr = lora_lr
        self.lora_adapt_steps = lora_adapt_steps

        # Ring buffer of raw z tensors collected since last adaptation
        self._obs_buffer: deque[torch.Tensor] = deque(maxlen=lora_buffer_size)
        self._step_count = 0
        self._last_uncertainty: float = 0.0

    # -------------------------------------------------------------------------
    # Public interface (mirrors TestTimeController / LocoController)
    # -------------------------------------------------------------------------

    def reset(self) -> None:
        self.ctrl.reset()
        self._obs_buffer.clear()
        self._step_count = 0

    def act(self, obs: dict) -> np.ndarray:
        """Encode with LoRA normalization, act, and periodically adapt."""
        self._step_count += 1

        # Encode raw z for buffering and uncertainty measurement
        z_raw = self._encode_raw(obs)          # (1, obs_dim)
        self._obs_buffer.append(z_raw.detach())

        # Periodically measure uncertainty and adapt
        if self._step_count % self.lora_adapt_every == 0:
            self._last_uncertainty = self.uncertainty_monitor.measure(
                self.ctrl.model, self.ctrl.schedule, z_raw
            )
            if (
                self._last_uncertainty > self.uncertainty_threshold
                and len(self._obs_buffer) >= 4
            ):
                self._adapt()

        # Replace inner controller's _encode with LoRA-normalized version
        _orig_encode = self.ctrl._encode
        self.ctrl._encode = lambda _obs: self.lora(self._encode_raw(_obs))
        try:
            action = self.ctrl.act(obs)
        finally:
            self.ctrl._encode = _orig_encode

        return action

    @property
    def last_uncertainty(self) -> float:
        return self._last_uncertainty

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _encode_raw(self, obs: dict) -> torch.Tensor:
        """Encode obs to flat z WITHOUT LoRA normalization."""
        flat = self.ctrl.spec.obs_to_z(obs)
        z = torch.as_tensor(flat, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.ctrl._z_mean_t is not None:
            z = (z - self.ctrl._z_mean_t) / self.ctrl._z_std_t
        return z

    def _adapt(self) -> None:
        """Gradient-descent step on buffered raw observations."""
        z_batch = torch.cat(list(self._obs_buffer), dim=0)   # (N, obs_dim)
        loss = self.lora.adapt_step(
            z_batch,
            frozen_model=self.ctrl.model,
            frozen_schedule=self.ctrl.schedule,
            lambda_id=self.lora_lambda_id,
            lr=self.lora_lr,
            n_steps=self.lora_adapt_steps,
        )
        print(
            f"  [LoRA] step={self._step_count:5d}  "
            f"uncertainty={self._last_uncertainty:.4f}  "
            f"adapt_loss={loss:.4f}  "
            f"buffer={len(self._obs_buffer)}"
        )
        self._obs_buffer.clear()
