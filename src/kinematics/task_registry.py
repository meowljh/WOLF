"""Registry: task key → KinematicsConfig.

Add new tasks here as task_configs/ entries are created.
Tasks not in this registry return None from get_kinematics_config(),
which preserves backward-compatible scalar obs_to_q behaviour.
"""

from __future__ import annotations

from .joint_defs import KinematicsConfig
from .task_configs.shadow_hand import SHADOW_MANIPULATE_CONFIG
from .task_configs.adroit import (
    ADROIT_PEN_CONFIG,
    ADROIT_DOOR_CONFIG,
    ADROIT_HAMMER_CONFIG,
    ADROIT_RELOCATE_CONFIG,
)
from .task_configs.franka_kitchen import FRANKA_KITCHEN_CONFIG

TASK_KINEMATICS: dict[str, KinematicsConfig] = {
    # Shadow Hand manipulation
    "shadow_manipulate_block": SHADOW_MANIPULATE_CONFIG,
    "shadow_manipulate_egg":   SHADOW_MANIPULATE_CONFIG,
    "shadow_manipulate_pen":   SHADOW_MANIPULATE_CONFIG,
    # Adroit hand tasks
    "adroit_pen":              ADROIT_PEN_CONFIG,
    "adroit_door":             ADROIT_DOOR_CONFIG,
    "adroit_hammer":           ADROIT_HAMMER_CONFIG,
    "adroit_relocate":         ADROIT_RELOCATE_CONFIG,
    # Franka Kitchen (same q dims as before; arm joints now individually tokenised)
    "franka_kitchen":          FRANKA_KITCHEN_CONFIG,
}


def get_kinematics_config(task: str) -> KinematicsConfig | None:
    """Return the KinematicsConfig for task, or None if not yet defined."""
    return TASK_KINEMATICS.get(task)
