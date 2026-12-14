"""Isaac free_3d episode rules for PX4 SITL bring-up.

Matches ``parallel.env.task.resolve_termination`` for free_3d:

- Capture: 3-D swept contact between the evader and any living pursuer
  (radius = 2 * body = 0.6 m).
- A pursuer that hits a cylinder, peer, boundary, or physical envelope is
  disabled; the episode continues unless every pursuer is down.
- Episode ends on: capture, evader obstacle/boundary/physical failure,
  all pursuers crashed, evader goal success, or timeout.

Timeout uses the Radar5 decision budget: 320 decisions × 0.2 s = 64 s after
the chase phase starts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

BODY_RADIUS = 0.3
CONTACT_RADIUS = 2.0 * BODY_RADIUS  # 0.6 m, same as task.py free_3d
GOAL_RADIUS = 0.75
EPISODE_TIMEOUT_S = 320 * 0.2
# Radar5 free_3d physical window (not the planar 1.2–1.8 m lock).
MIN_HEIGHT = 0.5
MAX_HEIGHT = 14.0
MAX_HORIZONTAL_SPEED = 4.0

OUTCOME_NAMES = {
    0: "ongoing",
    1: "captured",
    2: "evader_static_collision",
    3: "evader_dynamic_collision",
    4: "evader_boundary",
    5: "evader_physical_failure",
    6: "evader_goal",
    7: "timeout",
    8: "all_pursuers_crashed",
}


def _segment_clearance_2d(start, end, radius: float) -> float:
    """Signed gap of a 2-D segment to the origin circle of the given radius."""
    sx, sy = start
    ex, ey = end
    dx, dy = ex - sx, ey - sy
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        return math.hypot(sx, sy) - radius
    t = max(0.0, min(1.0, -(sx * dx + sy * dy) / denom))
    cx, cy = sx + t * dx, sy + t * dy
    return math.hypot(cx, cy) - radius


def _sphere_sweep_gap(a0, a1, b0, b1, radius: float) -> float:
    """Min centre distance along two 3-D sweeps, minus contact radius."""
    sx = a0[0] - b0[0]
    sy = a0[1] - b0[1]
    sz = a0[2] - b0[2]
    dx = (a1[0] - b1[0]) - sx
    dy = (a1[1] - b1[1]) - sy
    dz = (a1[2] - b1[2]) - sz
    denom = dx * dx + dy * dy + dz * dz
    t = 0.0 if denom < 1e-12 else max(0.0, min(1.0, -(sx * dx + sy * dy + sz * dz) / denom))
    cx, cy, cz = sx + t * dx, sy + t * dy, sz + t * dz
    return math.sqrt(cx * cx + cy * cy + cz * cz) - radius


@dataclass
class EpisodeConfig:
    half_extent_x: float = 10.5
    half_extent_y: float = 13.0
    goal_xy: tuple[float, float] = (0.0, 11.0)
    goal_height: float = 5.0
    goal_radius: float = GOAL_RADIUS
    body_radius: float = BODY_RADIUS
    contact_radius: float = CONTACT_RADIUS
    timeout_s: float = EPISODE_TIMEOUT_S
    min_height: float = MIN_HEIGHT
    max_height: float = MAX_HEIGHT
    max_horizontal_speed: float = MAX_HORIZONTAL_SPEED
    cylinders: list[tuple[float, float, float]] = field(default_factory=list)  # x,y,r


@dataclass
class EpisodeState:
    active_pursuers: list[bool]
    previous_evader: tuple[float, float, float] | None = None
    previous_pursuers: list[tuple[float, float, float]] | None = None
    started: bool = False
    start_s: float = 0.0
    terminated: bool = False
    truncated: bool = False
    outcome: int = 0
    reason: str = "ongoing"
    capture_pursuer: int = -1


def episode_config_from_layout(layout: dict) -> EpisodeConfig:
    cylinders = [
        (float(c["x"]), float(c["y"]), float(c["radius"]))
        for c in layout.get("static_cylinders", [])
    ]
    cylinders += [
        (float(c["x"]), float(c["y"]), float(c["radius"]))
        for c in layout.get("dynamic_cylinders", [])
    ]
    return EpisodeConfig(
        half_extent_x=float(layout["bounds"]["half_extent_x"]),
        half_extent_y=float(layout["bounds"]["half_extent_y"]),
        goal_xy=(float(layout["goal_xy"][0]), float(layout["goal_xy"][1])),
        goal_height=float(layout["agents"]["evader"]["spawn_enu"][2]),
        cylinders=cylinders,
    )


class EpisodeReferee:
    def __init__(self, cfg: EpisodeConfig, n_pursuers: int):
        self.cfg = cfg
        self.state = EpisodeState(active_pursuers=[True] * n_pursuers)

    def start(self, now_s: float) -> None:
        if not self.state.started:
            self.state.started = True
            self.state.start_s = float(now_s)

    def _outside(self, xy: tuple[float, float]) -> bool:
        return (
            abs(xy[0]) > self.cfg.half_extent_x - self.cfg.body_radius
            or abs(xy[1]) > self.cfg.half_extent_y - self.cfg.body_radius
        )

    def _column_hit(self, p0: tuple[float, float, float], p1: tuple[float, float, float]) -> bool:
        for cx, cy, radius in self.cfg.cylinders:
            gap = _segment_clearance_2d(
                (p0[0] - cx, p0[1] - cy),
                (p1[0] - cx, p1[1] - cy),
                radius + self.cfg.body_radius,
            )
            if gap <= 0.0:
                return True
        return False

    def _physical_fail(self, position, velocity_xy: tuple[float, float] | None) -> bool:
        if position[2] < self.cfg.min_height or position[2] > self.cfg.max_height:
            return True
        if velocity_xy is not None and math.hypot(*velocity_xy) > self.cfg.max_horizontal_speed:
            return True
        return False

    def step(
        self,
        now_s: float,
        evader: tuple[float, float, float],
        pursuers: list[tuple[float, float, float]],
        *,
        evader_velocity_xy: tuple[float, float] | None = None,
        pursuer_velocities_xy: list[tuple[float, float] | None] | None = None,
    ) -> EpisodeState:
        st = self.state
        if st.terminated or st.truncated:
            return st
        if not st.started:
            return st
        if st.previous_evader is None:
            st.previous_evader = evader
            st.previous_pursuers = list(pursuers)
            return st

        prev_e = st.previous_evader
        prev_p = st.previous_pursuers or list(pursuers)
        n = len(pursuers)
        if pursuer_velocities_xy is None:
            pursuer_velocities_xy = [None] * n

        # Disable individual pursuers on contact / OOB / physical failure.
        for i in range(n):
            if not st.active_pursuers[i]:
                continue
            hit = self._column_hit(prev_p[i], pursuers[i])
            hit = hit or self._outside(pursuers[i][:2]) or self._outside(prev_p[i][:2])
            hit = hit or self._physical_fail(pursuers[i], pursuer_velocities_xy[i])
            for j in range(n):
                if i == j or not st.active_pursuers[j]:
                    continue
                if _sphere_sweep_gap(prev_p[i], pursuers[i], prev_p[j], pursuers[j], self.cfg.contact_radius) <= 0.0:
                    hit = True
                    st.active_pursuers[j] = False
            if hit:
                st.active_pursuers[i] = False

        # Capture: any living pursuer swept contact with the evader.
        for i in range(n):
            if not st.active_pursuers[i]:
                continue
            if _sphere_sweep_gap(prev_e, evader, prev_p[i], pursuers[i], self.cfg.contact_radius) <= 0.0:
                st.terminated = True
                st.outcome = 1
                st.reason = OUTCOME_NAMES[1]
                st.capture_pursuer = i
                break

        if not st.terminated:
            evader_static = self._column_hit(prev_e, evader)
            evader_boundary = self._outside(evader[:2]) or self._outside(prev_e[:2])
            evader_physical = self._physical_fail(evader, evader_velocity_xy)
            if evader_static:
                st.terminated, st.outcome = True, 2
            elif evader_boundary:
                st.terminated, st.outcome = True, 4
            elif evader_physical:
                st.terminated, st.outcome = True, 5
            elif all(not alive for alive in st.active_pursuers):
                st.terminated, st.outcome = True, 8
            else:
                goal_dist = math.sqrt(
                    (evader[0] - self.cfg.goal_xy[0]) ** 2
                    + (evader[1] - self.cfg.goal_xy[1]) ** 2
                    + (evader[2] - self.cfg.goal_height) ** 2
                )
                if goal_dist < self.cfg.goal_radius:
                    st.terminated, st.outcome = True, 6
                elif now_s - st.start_s >= self.cfg.timeout_s:
                    st.truncated, st.outcome = True, 7

            if st.terminated or st.truncated:
                st.reason = OUTCOME_NAMES[st.outcome]

        st.previous_evader = evader
        st.previous_pursuers = list(pursuers)
        return st
