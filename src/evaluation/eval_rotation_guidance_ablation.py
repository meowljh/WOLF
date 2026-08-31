"""WOLF README Appendix A, "Method Ablation" - INACTIVE, same status as
`correction/rotation_guidance.py`: no Fetch task has a rotational state dimension, so
this has nothing to evaluate until scope extends to one. Kept here, implemented
against `correction.rotation_guidance.RotationGuidanceMethod`, so the comparison is
ready to run the moment such a task exists, rather than needing to be designed then.

Three-way comparison:
  1. RotationGuidanceMethod.NONE - no rotation guidance (baseline; rotation-tracking
     error is left uncorrected entirely).
  2. RotationGuidanceMethod.LOG_MAP_PUSH_FORWARD - hand-derived tangent-space PID +
     push-forward (README Appendix A, Method 1).
  3. RotationGuidanceMethod.SCALAR_ENERGY_AUTODIFF - single geodesic-distance energy,
     differentiated by autograd (README Appendix A, Method 2).

Expected comparison axes (fill in once runnable): tracking accuracy (rotation error
over an episode), unit-norm drift before renormalization (diagnostic for whether a
method is pushing samples further off-manifold), and wall-clock cost per guided step
(Method 2 requires an extra backward pass through the quaternion->rotation-matrix
conversion; Method 1 does not).
"""

from __future__ import annotations

from src.correction.rotation_guidance import RotationGuidanceMethod


def evaluate_rotation_guidance_ablation(task: str, sweep_yaml: str, episodes_per_spec: int) -> dict:
    """Runs all three `RotationGuidanceMethod` values under the same evaluation sweep
    and returns per-method tracking accuracy, off-manifold drift, and step latency.

    Precondition (not yet satisfied by any in-scope task, README Section 1): `task`'s
    `q` must include a quaternion-valued dimension for this to be meaningful.
    """
    raise NotImplementedError(
        f"No in-scope task has a rotational state dimension; this evaluates "
        f"{[m.value for m in RotationGuidanceMethod]} once one does."
    )
