"""Error mode definitions for WOLF's e(t) ablation study.

Four modes vary two orthogonal axes:
  - How e(t) is computed (Euclidean vs. manifold-aware)
  - Where the correction is applied (score guidance vs. direct action)

See README Appendix A for the ablation design and evaluation protocol.
"""

from enum import Enum


class ErrorMode(str, Enum):
    NONE      = "none"        # 0: plain diffuser, no guidance at all  [baseline]
    EUCLIDEAN = "euclidean"   # A: flat subtraction everywhere (SO3 gets xyz-diff, not Log)
    MANIFOLD  = "manifold"    # B: SO(3) Log map for rotation components  [DEFAULT]
    ACTION    = "action"      # C: manifold e(t), action-space correction only (no score guidance)
    COMBINED  = "combined"    # D: manifold e(t), score guidance + action correction
