"""Load shared velocity-safety parameters from parallel/config/safety.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "safety.json"


@dataclass(frozen=True)
class SafetyParams:
    decision_dt: float
    physics_dt: float
    max_decision_steps: int
    max_episode_steps: int
    pursuer_horizontal: float
    pursuer_vertical: float
    max_yaw_rate: float
    body_radius: float
    body_contact: float
    min_altitude: float
    max_altitude: float
    brake_accel: float
    response_time: float
    safety_buffer: float
    halfspace_iterations: int
    column_clear_iterations: int
    peer_clear_iterations: int
    half_extent_x: float
    half_extent_y: float
    legacy: dict


@lru_cache(maxsize=1)
def load_safety_params(path: str | None = None) -> SafetyParams:
    cfg_path = Path(path) if path else CONFIG_PATH
    raw = json.loads(cfg_path.read_text())
    legacy = dict(raw.get("legacy_safety_controller") or {})
    return SafetyParams(
        decision_dt=float(raw["decision_dt"]),
        physics_dt=float(raw["physics_dt"]),
        max_decision_steps=int(raw["max_decision_steps"]),
        max_episode_steps=int(raw["max_episode_steps"]),
        pursuer_horizontal=float(raw["pursuer_horizontal_m_s"]),
        pursuer_vertical=float(raw["pursuer_vertical_m_s"]),
        max_yaw_rate=float(raw["max_yaw_rate_rad_s"]),
        body_radius=float(raw["body_radius_m"]),
        body_contact=float(raw["body_contact_m"]),
        min_altitude=float(raw["min_altitude_m"]),
        max_altitude=float(raw["max_altitude_m"]),
        brake_accel=float(raw["brake_accel_m_s2"]),
        response_time=float(raw["response_time_s"]),
        safety_buffer=float(raw["safety_buffer_m"]),
        halfspace_iterations=int(raw["halfspace_iterations"]),
        column_clear_iterations=int(raw["column_clear_iterations"]),
        peer_clear_iterations=int(raw["peer_clear_iterations"]),
        half_extent_x=float(raw["boundary_half_extent_x_m"]),
        half_extent_y=float(raw["boundary_half_extent_y_m"]),
        legacy=legacy,
    )
