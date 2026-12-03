"""Coordinate helpers between simulation ENU and PX4 NED.

Simulation / SAGE stack uses a local ENU-like world frame (x forward-east,
y north, z up) for velocity commands. PX4 `TrajectorySetpoint.velocity`
is NED (x north, y east, z down) when using standard PX4 ROS 2 interfaces.
"""

from __future__ import annotations

import numpy as np


def enu_velocity_to_ned(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
    """ENU (vx east, vy north, vz up) → NED (vn north, ve east, vd down)."""
    return float(vy), float(vx), float(-vz)


def ned_velocity_to_enu(vn: float, ve: float, vd: float) -> tuple[float, float, float]:
    return float(ve), float(vn), float(-vd)


def enu_yaw_rate_to_ned(yaw_rate_enu: float) -> float:
    """Yaw about +z (up) equals yaw about -down; rate sign matches for z-up vs z-down if both right-handed about up… 

    PX4 yaw is heading from north about down-axis in NED. A positive ENU yaw-rate
    (CCW about up) is a **negative** NED yaw-rate (CW about down). Flip sign.
    """
    return float(-yaw_rate_enu)


def ned_odometry_to_enu_pose(x_n: float, y_e: float, z_d: float) -> np.ndarray:
    """NED position → ENU xyz."""
    return np.array([y_e, x_n, -z_d], dtype=np.float64)
