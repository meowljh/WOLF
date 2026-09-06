"""Translates WOLF's disruption-sweep YAML schema into Robust-Gymnasium's
`robust_config` argparse Namespace (WOLF README Section 4, "Robust-Gymnasium's Role:
Evaluation Only"). Used only to build the evaluation sweep for the four Fetch tasks
(README Section 1, Section 8) - never to build training data.

Robust-Gymnasium is configured by mutating fields on an `argparse.Namespace` returned
by `robust_gymnasium.configs.robust_setting.get_config()`, not by a clean config
object. This module is the single place that translation happens, so the rest of the
codebase only ever deals with plain YAML/dict specs.

Reference (from `Robust-Gymnasium/robust_gymnasium/configs/robust_setting.py`):
    --noise-factor : state | action | reward | cost | dynamics | robust_force | robust_shape
    --noise-type   : gauss | uniform | shift | Non_stationary
    --noise-mu / --noise-sigma, --robust-force-mu/-sigma, --robust-shape-mu/-sigma, ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import yaml
from robust_gymnasium.configs.robust_setting import get_config


@dataclass
class DisruptionSpec:
    """One point in a disruption sweep (WOLF README Section 4, "Example disruption parameters")."""

    env_name: str
    robust_type: str                              # "state" | "action" | "reward" | "dynamics"
    noise_factor: str                              # robust_gymnasium's args.noise_factor value
    noise_type: str = "gauss"                       # "gauss" | "uniform" | "shift" | "Non_stationary"
    overrides: dict[str, Any] = field(default_factory=dict)  # any other args.* field to override
    name: str | None = None                         # human-readable id, for dataset bookkeeping
    make_kwargs: dict[str, Any] = field(default_factory=dict)  # kwargs forwarded to gym.make
                                                                # e.g. {"torso_len": 0.3} for
                                                                # HopperTransfer morphology perturb


def build_robust_args(spec: DisruptionSpec):
    """Build a Robust-Gymnasium `robust_config` Namespace from a `DisruptionSpec`.

    Returns:
        argparse.Namespace suitable for `robust_input["robust_config"]` in
        `envs/robust_env.py`.
    """
    args = get_config().parse_args([])
    args.env_name = spec.env_name
    args.noise_factor = spec.noise_factor
    args.noise_type = spec.noise_type
    for key, value in spec.overrides.items():
        setattr(args, key, value)
    return args


def load_sweep(yaml_path: str) -> list[DisruptionSpec]:
    """Load a disruption-sweep YAML file (`configs/disruption_sweeps/*.yaml`) into a
    list of `DisruptionSpec`, one per (parameter, magnitude) combination.

    Expected YAML shape:
        env_name: Ant-v5
        sweep:
          - name: friction_low
            robust_type: dynamics
            noise_factor: dynamics
            noise_type: gauss
            overrides: {noise_sigma: 0.05}
          - name: friction_high
            robust_type: dynamics
            noise_factor: dynamics
            noise_type: gauss
            overrides: {noise_sigma: 0.2}
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    env_name = raw["env_name"]
    specs = []
    for entry in raw["sweep"]:
        specs.append(
            DisruptionSpec(
                env_name=entry.get("env_name", env_name),  # per-entry override allowed
                robust_type=entry["robust_type"],
                noise_factor=entry["noise_factor"],
                noise_type=entry.get("noise_type", "gauss"),
                overrides=entry.get("overrides", {}),
                name=entry.get("name"),
                make_kwargs=entry.get("make_kwargs", {}),
            )
        )
    return specs
