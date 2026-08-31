"""Standard DDPM noise schedule (WOLF README Section 2, "Score-Based Diffusion SDEs
and Guidance"): beta(tau), alpha(tau) = 1 - beta(tau), alpha_bar(tau) = prod alpha.

This is $g(\\tau)$ from the README's SDE, e.g. for a Variance-Preserving schedule
$g(\\tau) = \\sqrt{\\beta(\\tau)}$. The same schedule is used both to train the diffuser
(`train_diffuser.py`) and to run the guided discrete ancestral sampler at test time
(`correction/guided_sampler.py`) - one object, shared by both.
"""

from __future__ import annotations

import torch


class NoiseSchedule:
    def __init__(self, num_timesteps: int = 1000, schedule: str = "cosine"):
        self.num_timesteps = num_timesteps
        self.schedule = schedule
        self.betas = self._make_betas()
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def _make_betas(self) -> torch.Tensor:
        if self.schedule == "cosine":
            steps = self.num_timesteps + 1
            s = 0.008
            t = torch.linspace(0, self.num_timesteps, steps) / self.num_timesteps
            f = torch.cos((t + s) / (1 + s) * torch.pi / 2) ** 2
            alpha_bars = f / f[0]
            betas = 1 - (alpha_bars[1:] / alpha_bars[:-1])
            return betas.clamp(max=0.999)
        raise NotImplementedError(f"schedule={self.schedule!r} not implemented")

    def sigma(self, tau: int) -> torch.Tensor:
        """Sigma_tau, used in the guided-epsilon formula (Section 3.2, Discrete Form)."""
        return torch.sqrt(1.0 - self.alpha_bars[tau])
