"""goal_avoid evader used by Isaac training, without an Isaac environment.

Horizontal command matches ``parallel.examples.evader_baselines`` (goal
attraction, cylinder and pursuer repulsion, wall repulsion). Vertical command
matches ``radar5_guidance.evader_command``: dodge pursuers and return to the
5 m flight band. Speed defaults are the MAPPO cold-start medium level.
"""

from __future__ import annotations

import math

LEVEL_SPEED = {
    "medium": (1.46, 0.84),
    "hard": (1.52, 0.88),
    "severe": (1.72, 1.00),
}
CRUISE_ALTITUDE_M = 5.0
MAX_YAW_RATE = 1.4


def _unit(x: float, y: float) -> tuple[float, float]:
    norm = math.hypot(x, y)
    if norm < 1e-6:
        return 0.0, 0.0
    return x / norm, y / norm


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def goal_avoid_velocity(
    position_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    circles: list[tuple[float, float, float]],
    *,
    robot_radius: float,
    half_extent_x: float,
    half_extent_y: float,
    speed: float,
) -> tuple[float, float]:
    """World ENU horizontal velocity, m/s. ``circles`` are (x, y, radius)."""
    desired_x, desired_y = _unit(goal_xy[0] - position_xy[0], goal_xy[1] - position_xy[1])
    for cx, cy, radius in circles:
        delta_x = position_xy[0] - cx
        delta_y = position_xy[1] - cy
        clearance = math.hypot(delta_x, delta_y) - radius - robot_radius
        strength = _clamp(1.0 - clearance / 2.0, 0.0, 2.0)
        away_x, away_y = _unit(delta_x, delta_y)
        desired_x += away_x * strength
        desired_y += away_y * strength
    for axis, bound, coord in (
        (0, half_extent_x, position_xy[0]),
        (1, half_extent_y, position_xy[1]),
    ):
        gap = bound - robot_radius - abs(coord)
        push = _clamp(1.0 - gap / 1.0, 0.0, 2.0)
        sign = 1.0 if coord >= 0.0 else -1.0
        if axis == 0:
            desired_x -= sign * push
        else:
            desired_y -= sign * push
    direction_x, direction_y = _unit(desired_x, desired_y)
    return direction_x * speed, direction_y * speed


def vertical_velocity(
    position: tuple[float, float, float],
    pursuers: list[tuple[float, float, float]],
    limit: float,
) -> float:
    """Dodge nearby pursuers, then pull the altitude back to the 5 m band."""
    vertical = 0.0
    level_count = 0
    for px, py, pz in pursuers:
        delta_x = position[0] - px
        delta_y = position[1] - py
        delta_z = position[2] - pz
        distance = max(math.sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z), 1e-6)
        influence = _clamp(1.0 - distance / 8.0, 0.0, 1.0)
        vertical += delta_z / distance * influence
        if distance < 8.0 and abs(delta_z) < 0.4:
            level_count += 1
    vertical += level_count * limit
    vertical = _clamp(vertical, -limit, limit)
    restore = _clamp(CRUISE_ALTITUDE_M - position[2], -limit, limit)
    vertical = 0.55 * vertical + 0.45 * restore
    if position[2] < 2.0:
        vertical = max(vertical, 0.7)
    if position[2] > 10.0:
        vertical = min(vertical, -0.7)
    return _clamp(vertical, -limit, limit)


def yaw_rate(velocity_xy: tuple[float, float], yaw_rad: float) -> float:
    if math.hypot(*velocity_xy) <= 1e-6:
        return 0.0
    desired = math.atan2(velocity_xy[1], velocity_xy[0])
    error = math.atan2(math.sin(desired - yaw_rad), math.cos(desired - yaw_rad))
    return _clamp(2.0 * error, -MAX_YAW_RATE, MAX_YAW_RATE)
