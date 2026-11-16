from copy import copy
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path

import yaml

_PROFILE = json.loads(Path(__file__).with_name("frax_repair.json").read_text())


def _profile_fields(profile):
    """Unpack display groups. The window solver keeps its own override mapping."""
    fields = {}
    for key, value in profile.items():
        if key in _PROFILE and key != "window_solver":
            if not isinstance(value, dict) or value.keys() - _PROFILE[key].keys():
                raise ValueError(f"Expected known settings inside {key}")
            entries = value
        else:
            entries = {key: value}  # Also accepts flat keys from older profiles.
        duplicates = fields.keys() & entries.keys()
        if duplicates:
            raise ValueError(f"Repeated repair settings: {', '.join(sorted(duplicates))}")
        fields.update(entries)
    return fields


_DEFAULTS = _profile_fields(_PROFILE)


@dataclass(frozen=True)
class MotionCheckConfig:
    """G1 motion check and repair thresholds."""

    self_collision: bool = _DEFAULTS["self_collision"]
    self_margin_mm: float = _DEFAULTS["self_margin_mm"]
    ground: bool = _DEFAULTS["ground"]
    ground_z_m: float = _DEFAULTS["ground_z_m"]
    ground_margin_mm: float = _DEFAULTS["ground_margin_mm"]
    joint_limit_margin_rad: float = _DEFAULTS["joint_limit_margin_rad"]
    max_joint_speed_rad_s: float | None = _DEFAULTS["max_joint_speed_rad_s"]
    max_joint_acceleration_rad_s2: float = _DEFAULTS["max_joint_acceleration_rad_s2"]
    max_root_change_m: float = _DEFAULTS["max_root_change_m"]
    max_joint_change_rad: float = _DEFAULTS["max_joint_change_rad"]

    max_correction_speed: float = _DEFAULTS["max_correction_speed"]
    max_correction_acceleration: float = _DEFAULTS["max_correction_acceleration"]
    correction_acceptance_scale: float = _DEFAULTS["correction_acceptance_scale"]
    max_support_drift_m: float = _DEFAULTS["max_support_drift_m"]
    correction_acceleration_acceptance_scale: float | None = _DEFAULTS["correction_acceleration_acceptance_scale"]

    collision_seed_levels: int = _DEFAULTS["collision_seed_levels"]
    verification_fps: float = _DEFAULTS["verification_fps"]
    transition_seconds: float = _DEFAULTS["transition_seconds"]
    ik_block_stride_seconds: float = _DEFAULTS["ik_block_stride_seconds"]
    refinement_padding_seconds: float = _DEFAULTS["refinement_padding_seconds"]

    window_solver: dict | None = field(default_factory=lambda: copy(_DEFAULTS["window_solver"]))

    def window_config(self):
        return replace(self, window_solver=None, **self.window_solver) if self.window_solver else self

    def __post_init__(self):
        if self.window_solver is not None:
            allowed = {"collision_seed_levels", "max_joint_change_rad", "max_root_change_m", "max_support_drift_m", "max_correction_speed",
                       "max_correction_acceleration", "correction_acceptance_scale", "correction_acceleration_acceptance_scale"}
            if not isinstance(self.window_solver, dict) or self.window_solver.keys() - allowed:
                raise ValueError("Unsupported window_solver setting")
            self.window_config()

        if type(self.collision_seed_levels) is not int or self.collision_seed_levels < 0:
            raise ValueError("collision_seed_levels must be a nonnegative integer")
        if type(self.self_collision) is not bool or type(self.ground) is not bool:
            raise ValueError("self_collision and ground must be booleans")
        for value in (self.self_margin_mm, self.ground_margin_mm, self.ground_z_m, self.joint_limit_margin_rad):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Margins and ground height must be finite numbers")
        if min(self.self_margin_mm, self.ground_margin_mm, self.joint_limit_margin_rad) < 0:
            raise ValueError("Margins must be nonnegative")
        for field in ("max_joint_speed_rad_s", "max_joint_acceleration_rad_s2",
                      "max_root_change_m", "max_joint_change_rad", "max_correction_speed",
                      "max_correction_acceleration", "correction_acceptance_scale", "max_support_drift_m",
                      "correction_acceleration_acceptance_scale", "verification_fps", "transition_seconds",
                      "ik_block_stride_seconds", "refinement_padding_seconds"):
            value = getattr(self, field)
            if value is None and field in ("max_joint_speed_rad_s", "correction_acceleration_acceptance_scale"):
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be a positive finite number")

    @classmethod
    def load(cls, path):
        path = Path(path)
        content = path.read_text()
        try:
            fields = json.loads(content) if path.suffix.lower() == ".json" else yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
        if not isinstance(fields, dict):
            raise ValueError("Expected a mapping for motion check settings")
        fields = _profile_fields(fields)
        fields.pop("fps", None)  # Older profiles included a BVH output rate.
        if "correction_acceptance_scale" in fields:
            fields.setdefault("correction_acceleration_acceptance_scale", None)
        return cls(**fields)
