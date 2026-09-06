"""Lie-algebra normalizer for SO(3) slices in the step vector.

For each SO(3) slice (a 4-D unit quaternion):

  1. Compute the Fréchet mean q̄ on S³  (Riemannian gradient descent).
  2. Map each sample to the tangent space at q̄ via the Log map:
         v_i = Log_{q̄}(q_i)  ∈  ℝ³
  3. Compute per-component std:  σ  ∈  ℝ³.

  Normalization:   q  →  Exp_{q̄}(Log_{q̄}(q) / σ)   — still a unit quaternion.
  Denormalization: q_n →  Exp_{q̄}(Log_{q̄}(q_n) * σ) — restores original scale.

The normalized quaternion is always on S³.  The model never sees raw ℝ⁴ values;
it still operates on unit quaternions but with a more isotropic distribution that
matches the diffusion prior (DDPM: N(0,I) in the small-rotation regime; igso3:
isotropic Gaussian on SO(3); FM: uniform source, shorter geodesic paths).

Usage in TrajectoryWindowDataset
---------------------------------
    from src.diffuser.training.so3_normalizer import SO3SliceNormalizer
    from src.diffuser.training.manifold_config import get_manifold_config

    manifold_cfg = get_manifold_config(task)
    so3_norms = SO3SliceNormalizer.build_list(all_x, manifold_cfg)  # one per so3_slice

    # In __getitem__:
    for n in so3_norms:
        sl = n.step_slice
        x0[:, sl] = n.normalize_np(x0[:, sl])  # (H, 4) → (H, 4)

Usage in guided_sample / guided_flow_sample
--------------------------------------------
    # q_hat_tau from Tweedie (shape q_ambient_dim) — partial denorm for guidance:
    q_hat_tau_orig = n.denorm_slice(q_hat_tau_norm, q_ambient_dim)

    # Full-trajectory denorm at the end:
    x_tau = SO3SliceNormalizer.denormalize_tensor(x_tau, so3_norms, device)

    # Guidance-bias scaling into normalized space:
    u_ambient_norm = SO3SliceNormalizer.scale_guidance(
        manifold, q_ref, u_d, so3_norms, euc_q_std
    )
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.diffuser.training.manifold_config import ManifoldTrainingConfig, SO3Slice


# ---------------------------------------------------------------------------
# Low-level SO(3) helpers (numpy, wxyz convention)
# ---------------------------------------------------------------------------

def _quat_inv_wxyz(q: np.ndarray) -> np.ndarray:
    """Conjugate of a unit quaternion (w, x, y, z) → (w, -x, -y, -z)."""
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Quaternion product (wxyz), batch-compatible (..., 4)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=-1)


def _log_map_np(q_bar: np.ndarray, quats: np.ndarray) -> np.ndarray:
    """Log_{q_bar}(quats) → (..., 3) axis-angle tangent vectors.

    Args:
        q_bar:  (4,) reference unit quaternion, wxyz.
        quats:  (..., 4) unit quaternions, wxyz.
    """
    # q_rel = q_bar^{-1} ⊗ quats  — rotation from q_bar to each q
    q_bar_inv = _quat_inv_wxyz(q_bar)                 # (4,)
    q_rel = _quat_mul_wxyz(q_bar_inv, quats)          # (..., 4)

    # Shortest arc: ensure positive w
    q_rel = np.where(q_rel[..., :1] < 0.0, -q_rel, q_rel)

    # Extract axis-angle:  q_rel = (cos θ/2, sin θ/2 · n̂)  ⟹  log = θ · n̂
    xyz = q_rel[..., 1:]                              # (..., 3)
    sin_half = np.linalg.norm(xyz, axis=-1, keepdims=True).clip(0.0)  # (..., 1)
    cos_half = q_rel[..., :1].clip(-1.0, 1.0)
    theta = 2.0 * np.arctan2(sin_half, cos_half)      # (..., 1)

    safe = sin_half > 1e-7
    axis_angle = np.where(safe, xyz / sin_half * theta, 2.0 * xyz)
    return axis_angle.astype(np.float32)


def _exp_map_np(q_bar: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    """Exp_{q_bar}(vecs) → (..., 4) unit quaternions (wxyz).

    Args:
        q_bar:  (4,) reference unit quaternion, wxyz.
        vecs:   (..., 3) axis-angle tangent vectors.
    """
    angle = np.linalg.norm(vecs, axis=-1, keepdims=True).clip(0.0)  # (..., 1)
    safe = angle > 1e-8
    axis = np.where(safe, vecs / angle, vecs)  # (..., 3)

    w_d = np.cos(angle / 2.0)                         # (..., 1)
    xyz_d = np.sin(angle / 2.0) * axis                # (..., 3)
    delta_q = np.concatenate([w_d, xyz_d], axis=-1)   # (..., 4)
    norms = np.linalg.norm(delta_q, axis=-1, keepdims=True).clip(1e-8)
    delta_q = delta_q / norms

    result = _quat_mul_wxyz(q_bar, delta_q)
    norms2 = np.linalg.norm(result, axis=-1, keepdims=True).clip(1e-8)
    return (result / norms2).astype(np.float32)


def _to_wxyz(q: np.ndarray, convention: str) -> np.ndarray:
    """Convert to wxyz if xyzw."""
    if convention == "xyzw":
        return q[..., [3, 0, 1, 2]]
    return q


def _from_wxyz(q: np.ndarray, convention: str) -> np.ndarray:
    """Convert from wxyz back to original convention."""
    if convention == "xyzw":
        return q[..., [1, 2, 3, 0]]
    return q


# ---------------------------------------------------------------------------
# Fréchet mean on S³
# ---------------------------------------------------------------------------

def _frechet_mean(quats_wxyz: np.ndarray, max_iter: int = 50, tol: float = 1e-7) -> np.ndarray:
    """Iterative Riemannian gradient descent for the Fréchet mean on S³.

    Args:
        quats_wxyz: (N, 4) unit quaternions, wxyz convention.
    Returns:
        (4,) mean quaternion, unit norm, wxyz.
    """
    q_mean = quats_wxyz[0].copy().astype(np.float64)
    q_mean /= np.linalg.norm(q_mean)

    quats = quats_wxyz.astype(np.float64)
    # Canonicalize to same hemisphere as initial guess
    dot = (quats * q_mean).sum(-1, keepdims=True)
    quats = np.where(dot < 0.0, -quats, quats)

    for _ in range(max_iter):
        v = _log_map_np(q_mean.astype(np.float32), quats.astype(np.float32)).astype(np.float64)
        mean_v = v.mean(0)  # (3,)
        if np.linalg.norm(mean_v) < tol:
            break
        # Geodesic step: q̄ ← Exp_{q̄}(mean_v)
        q_mean = _exp_map_np(q_mean.astype(np.float32), mean_v.reshape(1, 3).astype(np.float32))
        q_mean = q_mean.reshape(4).astype(np.float64)
        q_mean /= np.linalg.norm(q_mean)

    return q_mean.astype(np.float32)


# ---------------------------------------------------------------------------
# SO3SliceNormalizer
# ---------------------------------------------------------------------------

@dataclass
class SO3SliceNormalizer:
    """Lie-algebra normalizer for one SO(3) quaternion slice in the step vector.

    Attributes
    ----------
    slice_start, slice_stop:
        Indices into step_dim (= q_ambient_dim + action_dim).
    convention:
        'wxyz' or 'xyzw' — stored as-is in the dataset.
    q_bar:
        (4,) Fréchet mean in wxyz convention (always).
    sigma_lie:
        (3,) per-component Lie algebra std; floored to avoid division by zero.
    """

    slice_start: int
    slice_stop: int
    convention: str
    q_bar: np.ndarray      # (4,) wxyz
    sigma_lie: np.ndarray  # (3,)

    @property
    def step_slice(self) -> slice:
        return slice(self.slice_start, self.slice_stop)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_data(
        cls,
        all_x: np.ndarray,
        sl: SO3Slice,
        min_sigma: float = 0.01,
    ) -> "SO3SliceNormalizer":
        """Build normalizer from the full dataset array (N, step_dim)."""
        quats = all_x[:, sl.start : sl.stop].astype(np.float32)   # (N, 4)

        # Convert to wxyz for all internal ops
        quats_wxyz = _to_wxyz(quats, sl.convention)

        # Unit-normalize (robustness against near-zero rows)
        norms = np.linalg.norm(quats_wxyz, axis=-1, keepdims=True).clip(1e-8)
        quats_wxyz = quats_wxyz / norms

        q_bar = _frechet_mean(quats_wxyz)   # (4,) wxyz

        # Log map all samples
        v = _log_map_np(q_bar, quats_wxyz)  # (N, 3)
        sigma = v.std(axis=0).astype(np.float32)
        sigma = np.where(sigma < min_sigma, 1.0, sigma).astype(np.float32)

        return cls(
            slice_start=sl.start,
            slice_stop=sl.stop,
            convention=sl.convention,
            q_bar=q_bar,
            sigma_lie=sigma,
        )

    @classmethod
    def build_list(
        cls,
        all_x: np.ndarray,
        manifold_cfg: ManifoldTrainingConfig,
        min_sigma: float = 0.01,
    ) -> "list[SO3SliceNormalizer]":
        """Build one normalizer per SO(3) slice in manifold_cfg."""
        return [
            cls.from_data(all_x, sl, min_sigma=min_sigma)
            for sl in manifold_cfg.so3_slices
        ]

    # ------------------------------------------------------------------
    # Normalize / Denormalize (numpy, works on any leading shape)
    # ------------------------------------------------------------------

    def normalize_np(self, quats: np.ndarray) -> np.ndarray:
        """(..., 4) → (..., 4)  unit quaternions, Lie-algebra-normalized."""
        shape = quats.shape
        q = _to_wxyz(quats.reshape(-1, 4), self.convention)
        v = _log_map_np(self.q_bar, q)               # (N, 3)
        v_norm = v / self.sigma_lie                   # (N, 3)
        q_norm = _exp_map_np(self.q_bar, v_norm)      # (N, 4) wxyz
        return _from_wxyz(q_norm, self.convention).reshape(shape)

    def denormalize_np(self, quats_norm: np.ndarray) -> np.ndarray:
        """(..., 4) → (..., 4)  unit quaternions, original scale."""
        shape = quats_norm.shape
        q = _to_wxyz(quats_norm.reshape(-1, 4), self.convention)
        v_norm = _log_map_np(self.q_bar, q)           # (N, 3)
        v = v_norm * self.sigma_lie                   # (N, 3)
        q_orig = _exp_map_np(self.q_bar, v)           # (N, 4) wxyz
        return _from_wxyz(q_orig, self.convention).reshape(shape)

    # ------------------------------------------------------------------
    # Denormalize a torch tensor in-place (inference)
    # ------------------------------------------------------------------

    def denormalize_tensor_slice(
        self, x: torch.Tensor, device: str | torch.device
    ) -> torch.Tensor:
        """Denormalize the SO3 slice of x (..., step_dim) in-place and return x."""
        sl = self.step_slice
        q_np = x[..., sl].detach().cpu().numpy().astype(np.float32)
        q_orig_np = self.denormalize_np(q_np)
        x[..., sl] = torch.as_tensor(q_orig_np, dtype=x.dtype, device=device)
        return x

    # ------------------------------------------------------------------
    # Guidance-bias scaling into normalized space
    # ------------------------------------------------------------------

    def scale_u_ambient(
        self,
        q_ref_so3: np.ndarray,  # (4,) in original (+ convention) space
        u_lie_so3: np.ndarray,  # (3,) Lie algebra correction for this slice
    ) -> np.ndarray:
        """Compute push_forward in normalized SO3 space.

        Returns u_ambient (4,) in wxyz / original convention that, when
        subtracted from ε in the DDPM guidance formula, shifts x̂₀ by
        push_forward(q_ref_orig, u_lie_so3) in original space.

          u_lie_norm = u_lie_so3 / σ
          q_ref_norm = Exp_{q̄}(Log_{q̄}(q_ref) / σ)
          u_ambient_norm = ½ q_ref_norm ⊗ (0, u_lie_norm)
        """
        from src.correction.manifold import quat_push_forward  # avoid circular import
        q_ref_norm = self.normalize_np(q_ref_so3.reshape(1, 4)).reshape(4)
        u_lie_norm = u_lie_so3 / self.sigma_lie
        return quat_push_forward(q_ref_norm, u_lie_norm, convention=self.convention)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "slice_start": self.slice_start,
            "slice_stop": self.slice_stop,
            "convention": self.convention,
            "q_bar": self.q_bar.tolist(),
            "sigma_lie": self.sigma_lie.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SO3SliceNormalizer":
        return cls(
            slice_start=d["slice_start"],
            slice_stop=d["slice_stop"],
            convention=d["convention"],
            q_bar=np.array(d["q_bar"], dtype=np.float32),
            sigma_lie=np.array(d["sigma_lie"], dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# Helpers used by guided_sampler
# ---------------------------------------------------------------------------

def denormalize_x_so3(
    x: torch.Tensor,
    so3_normalizers: list[SO3SliceNormalizer],
    device: str | torch.device,
) -> torch.Tensor:
    """Denormalize all SO(3) slices of x (..., step_dim) in-place."""
    for n in so3_normalizers:
        n.denormalize_tensor_slice(x, device)
    return x


def compute_guidance_u_ambient(
    manifold,
    q_ref: np.ndarray,
    u_d: np.ndarray,
    so3_normalizers: list[SO3SliceNormalizer],
    euc_q_std: np.ndarray | None,
) -> np.ndarray:
    """Compute guidance bias in the model's normalized space.

    For Euclidean q dims:
        u_ambient_norm = u_ambient_orig / euc_q_std
    For SO(3) dims:
        u_ambient_norm = push_forward(q_ref_norm, u_lie / σ_lie)

    Args:
        manifold:        StateManifold for push_forward and component iteration.
        q_ref:           (ambient_dim,) reference q in original space.
        u_d:             (lie_dim,) denoising PID correction in Lie algebra.
        so3_normalizers: list of SO3SliceNormalizer (may be empty).
        euc_q_std:       (q_ambient_dim,) Euclidean std (1.0 for SO3 dims).
    Returns:
        (q_ambient_dim,) guidance bias in normalized space.
    """
    # Base: push forward in original space
    u_ambient = manifold.push_forward(q_ref, u_d)  # (ambient_dim,)

    # Scale Euclidean dims to normalized space
    if euc_q_std is not None:
        u_ambient = u_ambient / euc_q_std  # SO3 dims have std=1.0 → no-op here

    # Override SO(3) dims with correct normalized push_forward
    if so3_normalizers:
        from src.correction.manifold import SO3Component
        lie_off = 0
        for comp in manifold.components:
            if isinstance(comp, SO3Component):
                # Find matching normalizer by ambient start index
                n = next(
                    (n for n in so3_normalizers if n.slice_start == comp.ambient_slice.start),
                    None,
                )
                if n is not None:
                    u_lie_so3 = u_d[lie_off : lie_off + comp.lie_dim]  # (3,)
                    q_ref_so3 = q_ref[comp.ambient_slice]               # (4,)
                    u_ambient[comp.ambient_slice] = n.scale_u_ambient(q_ref_so3, u_lie_so3)
            lie_off += comp.lie_dim

    return u_ambient
