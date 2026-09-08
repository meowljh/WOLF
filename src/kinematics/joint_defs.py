"""Dataclasses describing anatomical joint groupings and kinematic configurations.

Design:
  JointGroup   — one anatomical entity (1-DOF scalar or 2-DOF SO(3) quaternion)
  ExtraField   — non-joint part of q (object position, object quaternion, etc.)
  KinematicsConfig — complete spec for one task, maps obs dict → SMPL-like q

q vector layout: [group_0 | group_1 | ... | extra_0 | extra_1 | ...]
  SO(3) group → 4-dim unit quaternion (wxyz)
  scalar group → 1 or more float scalars
  ExtraField  → sliced directly from obs["observation"]
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class JointGroup:
    """One anatomical joint: one or more sequential hinge DOFs.

    For 1-DOF joints (PIP, DIP, IP): is_so3=False, joint_indices has 1 element.
    For 2-DOF joints (MCP abduction+flexion, wrist): is_so3=True,
        joint_indices has 2 elements, axes encodes each hinge axis.

    axes values:
        "X"      — rotation about local X axis
        "Y"      — rotation about local Y axis
        "Z"      — rotation about local Z axis
        "negZ"   — rotation about -Z axis (THJ4 in Shadow Hand)
        "oblique"— fixed oblique axis (LFJ4 in Shadow Hand: 0.571,0,0.821)
    """

    name: str
    joint_indices: list[int]  # indices into obs_joint_vector (not raw obs)
    axes: list[str]           # one axis per DOF
    is_so3: bool              # True → 4-dim quat output, False → scalar output

    @property
    def ambient_dim(self) -> int:
        return 4 if self.is_so3 else len(self.joint_indices)

    def __post_init__(self) -> None:
        if len(self.joint_indices) != len(self.axes):
            raise ValueError(
                f"JointGroup {self.name!r}: "
                f"joint_indices ({len(self.joint_indices)}) != axes ({len(self.axes)})"
            )
        if self.is_so3 and len(self.joint_indices) < 2:
            raise ValueError(
                f"JointGroup {self.name!r}: SO(3) group requires ≥2 DOFs"
            )


@dataclass
class ExtraField:
    """Non-joint component appended to q after all JointGroups.

    Examples:
        ExtraField("obj_pos", slice(54, 57), is_so3=False)   # ℝ³
        ExtraField("obj_rot", slice(57, 61), is_so3=True, convention="wxyz")
    """

    name: str
    obs_slice: slice       # slice into obs["observation"]
    is_so3: bool           # True → treat as a quaternion SO(3) component
    convention: str = "wxyz"  # only relevant when is_so3=True

    @property
    def ambient_dim(self) -> int:
        return self.obs_slice.stop - self.obs_slice.start


@dataclass
class KinematicsConfig:
    """Complete kinematic specification for one task's q representation.

    Determines:
      - Which slice of obs["observation"] contains joint scalars
      - How those scalars are grouped into anatomical tokens
      - What extra fields (object pose, etc.) are appended to q

    q_ambient_dim is computed automatically from groups + extra_fields.
    """

    task_key: str
    xml_path: str            # path to robot XML (for inspection / parser)
    obs_joint_slice: slice   # obs["observation"][this] → joint scalar vector
    groups: list[JointGroup]
    extra_fields: list[ExtraField] = field(default_factory=list)

    @property
    def q_ambient_dim(self) -> int:
        return (
            sum(g.ambient_dim for g in self.groups)
            + sum(f.ambient_dim for f in self.extra_fields)
        )

    @property
    def so3_slices(self) -> list[tuple[int, int, str]]:
        """(start, stop, convention) for every SO(3) component in q."""
        result: list[tuple[int, int, str]] = []
        offset = 0
        for g in self.groups:
            if g.is_so3:
                result.append((offset, offset + 4, "wxyz"))
            offset += g.ambient_dim
        for f in self.extra_fields:
            if f.is_so3:
                result.append((offset, offset + f.ambient_dim, f.convention))
            offset += f.ambient_dim
        return result

    @property
    def joint_names(self) -> list[str]:
        """Token names in q order (for attention visualization axis labels)."""
        names = [g.name for g in self.groups]
        names += [f.name for f in self.extra_fields]
        return names
