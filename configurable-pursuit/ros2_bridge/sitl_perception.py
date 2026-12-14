"""Per-pursuer SITL perception aligned with Isaac MID-360 + obstacle slots.

Training uses ``parallel.env.mid360.Mid360Tracks`` (noise, FOV, occlusion,
10 Hz scan, coast/drop). The shared ``/sage/obstacle_slots`` topic is relative
to one publisher ego and must not be reused by every pursuer.

This module rebuilds, for each pursuer:
  - ego-relative nearest cylinder slots (shield + actor obstacle nodes)
  - a MID-360-style target track from world-truth evader pose (no policy GT bypass)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch

from parallel.env import mid360
from parallel.env.perception_protocol import ObstacleSlot, TargetTrack
from ros2_bridge.scene_publisher_node import cylinders_from_layout, nearest_obstacle_slots
from ros2_bridge.scene_publisher_node import EgoENU


def obstacle_slots_for_ego(
    ego_xyz: tuple[float, float, float] | torch.Tensor,
    cylinders: list[tuple[float, float, float, float]],
    *,
    max_slots: int = 3,
    body_radius: float = 0.3,
) -> list[ObstacleSlot]:
    """Nearest cylinders as ObstacleSlot list in ego-relative convention."""
    if torch.is_tensor(ego_xyz):
        x, y, z = (float(v) for v in ego_xyz.reshape(-1)[:3].tolist())
    else:
        x, y, z = float(ego_xyz[0]), float(ego_xyz[1]), float(ego_xyz[2])
    flat = nearest_obstacle_slots(EgoENU(x, y, z), cylinders, max_slots=max_slots, body_radius=body_radius)
    slots: list[ObstacleSlot] = []
    for i in range(0, len(flat) - 4, 5):
        slots.append(
            ObstacleSlot(
                relative_xy=torch.tensor([flat[i], flat[i + 1]], dtype=torch.float32),
                gap_m=float(flat[i + 2]),
                radius_m=float(flat[i + 3]),
                dynamic=float(flat[i + 4]),
                valid=float(flat[i + 3]) > 0.0,
            )
        )
    return slots


def _visible(
    origin: tuple[float, float, float],
    target: tuple[float, float, float],
    yaw: float,
    cylinders_xyr: list[tuple[float, float, float]],
) -> bool:
    ox, oy, oz = origin
    tx, ty, tz = target
    dx, dy, dz = tx - ox, ty - oy, tz - oz
    c, s = math.cos(yaw), math.sin(yaw)
    local = (c * dx + s * dy, -s * dx + c * dy, dz)
    distance = math.sqrt(local[0] ** 2 + local[1] ** 2 + local[2] ** 2)
    if not mid360.MIN_RANGE <= distance <= mid360.MAX_RANGE:
        return False
    azimuth = math.degrees(math.atan2(local[1], local[0]))
    elevation = math.degrees(math.atan2(local[2], max(math.hypot(local[0], local[1]), 1e-12)))
    if abs(azimuth) > mid360.HORIZONTAL_FOV_DEG / 2.0:
        return False
    if not mid360.VERTICAL_MIN_DEG <= elevation <= mid360.VERTICAL_MAX_DEG:
        return False
    if mid360.cylinders_block(
        (ox, oy, oz),
        (tx, ty, tz),
        cylinders_xyr,
    ):
        return False
    return True


@dataclass
class SitlMid360Track:
    """One pursuer's MID-360 target track (truth → noisy onboard estimate)."""

    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    measured: tuple[float, float, float] = (0.0, 0.0, 0.0)
    valid: bool = False
    last_measure_s: float = -1.0e9
    time_s: float = 0.0
    steps: int = 0
    scan_index: int = -1
    rng_seed: int = 0
    _rng: object = field(default=None, repr=False, init=False)

    def __post_init__(self) -> None:
        import numpy as np

        self._rng = np.random.default_rng(self.rng_seed)

    def update(
        self,
        dt: float,
        *,
        origin: tuple[float, float, float],
        yaw: float,
        target_truth: tuple[float, float, float],
        cylinders: list[tuple[float, float, float, float]],
    ) -> tuple[TargetTrack, list[ObstacleSlot]]:
        import numpy as np

        assert self._rng is not None
        self.time_s += dt
        self.steps += 1
        if self.valid:
            self.position = (
                self.position[0] + self.velocity[0] * dt,
                self.position[1] + self.velocity[1] * dt,
                self.position[2] + self.velocity[2] * dt,
            )
        period = max(1, int(round(1.0 / (dt * mid360.SCAN_HZ))))
        scan = self.steps // period
        cyl_xyr = [(c[0], c[1], c[2]) for c in cylinders]
        if scan != self.scan_index:
            self.scan_index = scan
            visible = _visible(origin, target_truth, yaw, cyl_xyr)
            detected = visible and (float(self._rng.random()) < mid360.DETECTION_PROBABILITY)
            if detected:
                distance = math.dist(origin, target_truth)
                sigma = mid360.NOISE_STD + mid360.NOISE_PER_METER * distance
                noise = self._rng.normal(0.0, sigma, size=3)
                measurement = (
                    target_truth[0] + float(noise[0]),
                    target_truth[1] + float(noise[1]),
                    target_truth[2] + float(noise[2]),
                )
                elapsed = max(self.time_s - self.last_measure_s, 1.0 / mid360.SCAN_HZ)
                if self.valid:
                    raw = (
                        (measurement[0] - self.measured[0]) / elapsed,
                        (measurement[1] - self.measured[1]) / elapsed,
                        (measurement[2] - self.measured[2]) / elapsed,
                    )
                    horiz = max(math.hypot(raw[0], raw[1]), 1e-6)
                    scale = min(1.0, mid360.TRACK_SPEED_H / horiz)
                    raw = (
                        raw[0] * scale,
                        raw[1] * scale,
                        max(-mid360.TRACK_SPEED_V, min(mid360.TRACK_SPEED_V, raw[2])),
                    )
                    a = mid360.TRACK_VEL_ALPHA
                    self.velocity = (
                        (1.0 - a) * self.velocity[0] + a * raw[0],
                        (1.0 - a) * self.velocity[1] + a * raw[1],
                        (1.0 - a) * self.velocity[2] + a * raw[2],
                    )
                else:
                    self.velocity = (0.0, 0.0, 0.0)
                self.measured = measurement
                self.position = measurement
                self.valid = True
                self.last_measure_s = self.time_s

        age = self.time_s - self.last_measure_s
        if self.valid and age > mid360.TRACK_COAST_S:
            self.velocity = (0.0, 0.0, 0.0)
        if age > mid360.TRACK_DROP_S:
            self.valid = False

        # Obstacle slots: only cylinders that are geometrically visible (same FOV/range).
        visible_cyls: list[tuple[float, float, float, float]] = []
        for cx, cy, radius, dyn in cylinders:
            # Approximate center height at ego height for elevation check.
            center = (cx, cy, origin[2])
            if _visible(origin, center, yaw, []):
                # Occlusion by other columns (cheap: skip self).
                others = [(x, y, r) for x, y, r, _d in cylinders if (x, y, r) != (cx, cy, radius)]
                if not mid360.cylinders_block(origin, center, others):
                    visible_cyls.append((cx, cy, radius, dyn))
        # Fall back to range-sorted nearest if FOV cull emptied the list (shield needs walls).
        use = visible_cyls if visible_cyls else cylinders
        slots = obstacle_slots_for_ego(origin, use)

        return (
            TargetTrack(
                position_xyz=torch.tensor(self.position, dtype=torch.float32),
                velocity_xyz=torch.tensor(self.velocity, dtype=torch.float32),
                valid=torch.tensor(bool(self.valid)),
                forecast_15=torch.zeros(15),
            ),
            slots,
        )


def pack_cylinder_world(cylinders: list[tuple[float, float, float, float]]) -> list[float]:
    """Flat list x y radius dynamic for /sage/cylinder_world."""
    flat: list[float] = []
    for x, y, r, d in cylinders:
        flat.extend([float(x), float(y), float(r), float(d)])
    return flat


def unpack_cylinder_world(data: list[float]) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = []
    for i in range(0, len(data) - 3, 4):
        out.append((float(data[i]), float(data[i + 1]), float(data[i + 2]), float(data[i + 3])))
    return out
