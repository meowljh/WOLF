"""Parse MuJoCo XML files to extract joint and kinematic tree information.

Usage:
    joints = parse_mujoco_xml("path/to/robot.xml")
    for j in joints:
        print(j.name, j.joint_type, j.axis, j.range_low, j.range_high, j.body)

    # Print a grouped, readable summary
    print_kinematic_summary("path/to/robot.xml")

    # Get a first-cut KinematicsConfig draft (SO3 groups for Y+X pairs)
    config = infer_kinematics_config(joints, task_key="my_task")
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from xml.etree import ElementTree as ET


@dataclass
class MuJoCoJoint:
    """One joint element parsed from MuJoCo XML."""

    name: str
    joint_type: str        # "hinge", "ball", "slide", "free"
    axis: tuple[float, float, float]  # unit direction vector (or (0,0,0) for free)
    range_low: float       # lower limit in radians (0 if unlimited)
    range_high: float      # upper limit in radians
    body: str              # parent body name
    body_parent: str       # grandparent body name (empty string for root bodies)
    obs_index: int = -1    # set by caller when mapping to observation vector


def _parse_axis(axis_str: str | None) -> tuple[float, float, float]:
    if axis_str is None:
        return (0.0, 0.0, 0.0)
    parts = axis_str.strip().split()
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _parse_range(range_str: str | None) -> tuple[float, float]:
    if range_str is None:
        return (0.0, 0.0)
    parts = range_str.strip().split()
    return (float(parts[0]), float(parts[1]))


def _collect_joints(
    element: ET.Element,
    body_name: str,
    parent_body: str,
    result: list[MuJoCoJoint],
) -> None:
    """Recursively walk the body tree, collecting joint elements."""
    for child in element:
        if child.tag == "body":
            child_body = child.get("name", body_name)
            _collect_joints(child, child_body, body_name, result)
        elif child.tag == "joint":
            name = child.get("name", "")
            jtype = child.get("type", "hinge")
            axis = _parse_axis(child.get("axis"))
            rng = _parse_range(child.get("range"))
            result.append(
                MuJoCoJoint(
                    name=name,
                    joint_type=jtype,
                    axis=axis,
                    range_low=rng[0],
                    range_high=rng[1],
                    body=body_name,
                    body_parent=parent_body,
                )
            )


def _resolve_includes(xml_path: str) -> ET.Element:
    """Parse XML, resolving <include file="..."> elements relative to xml_path."""
    base_dir = os.path.dirname(os.path.abspath(xml_path))
    tree = ET.parse(xml_path)
    root = tree.getroot()

    def resolve(element: ET.Element, base: str) -> None:
        for child in list(element):
            if child.tag == "include":
                inc_file = child.get("file", "")
                inc_path = os.path.join(base, inc_file)
                inc_base = os.path.dirname(inc_path)
                try:
                    inc_tree = ET.parse(inc_path)
                    inc_root = inc_tree.getroot()
                    resolve(inc_root, inc_base)
                    idx = list(element).index(child)
                    element.remove(child)
                    for i, sub in enumerate(inc_root):
                        element.insert(idx + i, sub)
                except (FileNotFoundError, ET.ParseError):
                    pass  # skip unresolvable includes silently
            else:
                resolve(child, base)

    resolve(root, base_dir)
    return root


def parse_mujoco_xml(xml_path: str) -> list[MuJoCoJoint]:
    """Parse a MuJoCo XML file and return all joints in tree-traversal order.

    Handles <include file="..."> references (one level deep).
    Returns joints under the <worldbody> element only.
    """
    root = _resolve_includes(xml_path)
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = root  # some files start directly with bodies

    joints: list[MuJoCoJoint] = []
    _collect_joints(worldbody, body_name="", parent_body="", result=joints)
    return joints


def axis_to_label(axis: tuple[float, float, float]) -> str:
    """Map a unit axis vector to a short human-readable label."""
    ax, ay, az = [round(v, 3) for v in axis]
    if ax == 1.0 and ay == 0.0 and az == 0.0:
        return "X"
    if ax == -1.0 and ay == 0.0 and az == 0.0:
        return "-X"
    if ax == 0.0 and ay == 1.0 and az == 0.0:
        return "Y"
    if ax == 0.0 and ay == -1.0 and az == 0.0:
        return "-Y"
    if ax == 0.0 and ay == 0.0 and az == 1.0:
        return "Z"
    if ax == 0.0 and ay == 0.0 and az == -1.0:
        return "-Z"
    return f"({ax},{ay},{az})"


def print_kinematic_summary(xml_path: str) -> None:
    """Print a human-readable table of joints parsed from xml_path."""
    joints = parse_mujoco_xml(xml_path)
    print(f"\n{'idx':>4}  {'name':<30}  {'type':<6}  {'axis':<14}  "
          f"{'range':>14}  {'body'}")
    print("-" * 90)
    for i, j in enumerate(joints):
        axis_str = axis_to_label(j.axis)
        rng_str = f"[{j.range_low:.3f}, {j.range_high:.3f}]"
        print(f"{i:>4}  {j.name:<30}  {j.joint_type:<6}  {axis_str:<14}  "
              f"{rng_str:>14}  {j.body}")


def infer_kinematics_config(
    joints: list[MuJoCoJoint],
    task_key: str,
    obs_joint_slice: slice | None = None,
) -> str:
    """Generate a draft KinematicsConfig as a Python code string.

    Heuristic:
      - Consecutive Y-axis + X-axis hinges on parent→child bodies → SO(3) pair
      - All other hinges → scalar
      - Ball joints → SO(3) singleton (not currently produced by Shadow/Adroit)

    Returns Python source code (print it, review it, copy to task_configs/).
    """
    if obs_joint_slice is None:
        obs_joint_slice = slice(0, len(joints))

    lines = [
        f'from ..joint_defs import JointGroup, KinematicsConfig, ExtraField',
        f'',
        f'GROUPS = [',
    ]

    i = 0
    while i < len(joints):
        j = joints[i]
        ax = axis_to_label(j.axis)

        # Heuristic: Y-hinge followed by X-hinge on child body → SO(3) MCP pair
        if (
            j.joint_type == "hinge"
            and ax == "Y"
            and i + 1 < len(joints)
            and joints[i + 1].joint_type == "hinge"
            and axis_to_label(joints[i + 1].axis) == "X"
            and joints[i + 1].body_parent == j.body
        ):
            j2 = joints[i + 1]
            short = j.name.replace("robot0:", "")
            lines.append(
                f'    JointGroup("{short}_mcp", [{i}, {i+1}], ["Y","X"], is_so3=True),'
            )
            i += 2
        elif j.joint_type == "ball":
            short = j.name.replace("robot0:", "")
            lines.append(
                f'    JointGroup("{short}", [{i}], ["ball"], is_so3=True),   # ball joint'
            )
            i += 1
        else:
            short = j.name.replace("robot0:", "")
            ax_label = ax if ax not in ("X", "Y", "Z", "-Z") else f'"{ax}"'
            lines.append(
                f'    JointGroup("{short}", [{i}], [{ax_label}], is_so3=False),'
            )
            i += 1

    lines += [
        f'],',
        f'',
        f'CONFIG = KinematicsConfig(',
        f'    task_key={task_key!r},',
        f'    xml_path="<fill in>",',
        f'    obs_joint_slice=slice({obs_joint_slice.start}, {obs_joint_slice.stop}),',
        f'    groups=GROUPS,',
        f'    extra_fields=[],  # add ExtraField entries for object pose etc.',
        f')',
    ]
    return "\n".join(lines)
