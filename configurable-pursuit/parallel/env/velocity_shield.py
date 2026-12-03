"""Env-independent half-space velocity shield (PEG / radar5 semantics).

Simulation wraps this with Isaac geometry; ROS2 / offline replay call it with
explicit cylinder tracks so the same projection runs onboard.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from parallel.env.geometry import segment_clearance
from parallel.env.safety_config import SafetyParams, load_safety_params
from parallel.env.safety_types import SafetyResult, build_safety_result


@dataclass
class ShieldGeometry:
    """Local geometry for one shield call. Cylinder arrays are [N, P, K, ...]."""

    cylinder_xy: torch.Tensor  # [N, P, K, 2]
    cylinder_radius: torch.Tensor  # [N, P, K]
    cylinder_motion_xy: torch.Tensor  # [N, P, K, 2]
    cylinder_valid: torch.Tensor | None  # [N, P, K] bool
    half_extent_x: float
    half_extent_y: float
    min_altitude: float
    max_altitude: float


def _unit(vector: torch.Tensor) -> torch.Tensor:
    return vector / torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-6)


def clip_speed(velocity: torch.Tensor, horizontal, vertical) -> torch.Tensor:
    limited = velocity.clone()
    speed = torch.linalg.vector_norm(limited[..., :2], dim=-1, keepdim=True)
    cap = horizontal if torch.is_tensor(horizontal) else speed.new_tensor(float(horizontal))
    while cap.ndim < speed.ndim:
        cap = cap.unsqueeze(-1)
    up = vertical if torch.is_tensor(vertical) else limited.new_tensor(float(vertical))
    while up.ndim < limited[..., 2].ndim:
        up = up.unsqueeze(-1)
    limited[..., :2] = limited[..., :2] * torch.clamp(cap / speed.clamp_min(1e-6), max=1.0)
    limited[..., 2] = limited[..., 2].clamp(-up, up)
    return limited


def _stay_inside(velocity, points, geom: ShieldGeometry, params: SafetyParams):
    half_x = float(geom.half_extent_x) - params.body_radius - params.safety_buffer
    half_y = float(geom.half_extent_y) - params.body_radius - params.safety_buffer
    limited = velocity.clone()
    end = points + limited * params.decision_dt
    bands = (
        (0, -half_x, half_x),
        (1, -half_y, half_y),
        (2, geom.min_altitude + params.safety_buffer, geom.max_altitude - params.safety_buffer),
    )
    for index, low, high in bands:
        over = end[..., index] - high
        under = low - end[..., index]
        limited[..., index] = torch.where(over > 0, (high - points[..., index]) / params.decision_dt, limited[..., index])
        limited[..., index] = torch.where(under > 0, (low - points[..., index]) / params.decision_dt, limited[..., index])
    return limited


def _clear_columns(velocity, points, centers, radii, valid, horizontal, vertical, params: SafetyParams):
    if centers.shape[2] == 0:
        return velocity
    limited = velocity
    for _ in range(params.column_clear_iterations):
        end = points + limited * params.decision_dt
        gap = segment_clearance(
            points[:, :, None, :2] - centers,
            end[:, :, None, :2] - centers,
            radii + params.body_radius,
        )
        if valid is not None:
            gap = gap.masked_fill(~valid, float("inf"))
        worst = gap.argmin(dim=-1)
        gap_n = gap.gather(-1, worst.unsqueeze(-1)).squeeze(-1)
        if bool((gap_n >= params.safety_buffer).all()):
            break
        chosen = centers.gather(2, worst.unsqueeze(-1).unsqueeze(-1).expand(*worst.shape, 1, 2)).squeeze(2)
        outward = _unit(torch.cat((points[..., :2] - chosen, torch.zeros_like(points[..., 2:3])), dim=-1))
        inward = (limited * outward).sum(-1, keepdim=True)
        limited = limited - inward.clamp(max=0.0) * outward
        limited = limited + ((params.safety_buffer - gap_n).clamp(min=0.0) / params.decision_dt).unsqueeze(-1) * outward
        limited = clip_speed(limited, horizontal, vertical)
    return limited


def _clear_peers(velocity, points, horizontal, vertical, params: SafetyParams):
    limited = velocity
    count = points.shape[1]
    eye = torch.eye(count, device=points.device, dtype=torch.bool)
    for _ in range(params.peer_clear_iterations):
        delta = points[:, :, None, :] - points[:, None, :, :]
        moved = delta[..., :2] + (limited[:, :, None, :2] - limited[:, None, :, :2]) * params.decision_dt
        gap = segment_clearance(delta[..., :2], moved, params.body_contact)
        gap = gap.masked_fill(eye, float("inf"))
        worst = gap.argmin(dim=-1)
        gap_n = gap.gather(-1, worst.unsqueeze(-1)).squeeze(-1)
        if bool((gap_n >= params.safety_buffer).all()):
            break
        chosen = delta.gather(2, worst.view(*worst.shape, 1, 1).expand(*worst.shape, 1, 3)).squeeze(2)
        outward = _unit(chosen)
        inward = (limited * outward).sum(-1, keepdim=True)
        limited = limited - inward.clamp(max=0.0) * outward
        limited = limited + ((params.safety_buffer - gap_n).clamp(min=0.0) / params.decision_dt).unsqueeze(-1) * outward
        limited = clip_speed(limited, horizontal, vertical)
    return limited


def shield_velocity_from_geometry(
    velocity: torch.Tensor,
    points: torch.Tensor,
    geom: ShieldGeometry,
    *,
    peers: bool,
    horizontal: float | torch.Tensor | None = None,
    vertical: float | torch.Tensor | None = None,
    params: SafetyParams | None = None,
) -> torch.Tensor:
    """Project nominal velocity through brake half-spaces + sweep clearance."""
    params = params or load_safety_params()
    horizontal = params.pursuer_horizontal if horizontal is None else horizontal
    vertical = params.pursuer_vertical if vertical is None else vertical
    limited = clip_speed(velocity, horizontal, vertical)
    normals, clearances, offsets = [], [], []
    centers = geom.cylinder_xy
    radii = geom.cylinder_radius
    motion = geom.cylinder_motion_xy
    valid = geom.cylinder_valid
    if centers.shape[2]:
        delta = points[:, :, None, :2] - centers
        radial = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1e-6)
        outward = delta / radial.unsqueeze(-1)
        normal = torch.cat((outward, torch.zeros_like(points[:, :, None, 2:3]).expand(*outward.shape[:3], 1)), dim=-1)
        clearance = radial - radii - params.body_radius
        if valid is not None:
            clearance = torch.where(valid, clearance, torch.full_like(clearance, 1.0e3))
        normals.append(normal)
        clearances.append(clearance)
        offsets.append((outward * motion).sum(-1))
    half_x = float(geom.half_extent_x)
    half_y = float(geom.half_extent_y)
    wall = (
        ((1.0, 0.0, 0.0), points[..., 0] + half_x - params.body_radius),
        ((-1.0, 0.0, 0.0), half_x - params.body_radius - points[..., 0]),
        ((0.0, 1.0, 0.0), points[..., 1] + half_y - params.body_radius),
        ((0.0, -1.0, 0.0), half_y - params.body_radius - points[..., 1]),
        ((0.0, 0.0, 1.0), points[..., 2] - geom.min_altitude),
        ((0.0, 0.0, -1.0), geom.max_altitude - points[..., 2]),
    )
    for direction, gap in wall:
        normals.append(points.new_tensor(direction).view(1, 1, 1, 3).expand(*points.shape[:2], 1, 3))
        clearances.append(gap.unsqueeze(-1))
        offsets.append(torch.zeros_like(gap).unsqueeze(-1))
    if peers and points.shape[1] > 1:
        delta = points[:, :, None, :] - points[:, None, :, :]
        distance = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1e-6)
        normal = delta / distance.unsqueeze(-1)
        eye = torch.eye(points.shape[1], device=points.device, dtype=torch.bool)
        normals.append(normal)
        clearances.append(torch.where(eye, torch.full_like(distance, 10.0), distance - params.body_contact))
        offsets.append(torch.zeros_like(distance))
    if normals:
        normal = torch.cat(normals, dim=2)
        clearance = torch.cat(clearances, dim=2)
        offset = torch.cat(offsets, dim=2)
        delay = params.response_time + params.decision_dt
        gap = (clearance - params.safety_buffer).clamp(min=0.0)
        allowed = torch.sqrt((params.brake_accel * delay) ** 2 + 2.0 * params.brake_accel * gap) - params.brake_accel * delay
        push = ((params.safety_buffer - clearance).clamp(min=0.0) / delay).clamp(max=0.3)
        lower = offset - allowed + push
        for _ in range(params.halfspace_iterations):
            closing = (normal * limited[:, :, None, :]).sum(-1)
            violation = (lower - closing).clamp(min=0.0)
            limited = limited + (violation.unsqueeze(-1) * normal).sum(2)
            limited = clip_speed(limited, horizontal, vertical)
    limited = _clear_columns(limited, points, centers, radii, valid, horizontal, vertical, params)
    if peers:
        limited = _clear_peers(limited, points, horizontal, vertical, params)
    limited = _stay_inside(limited, points, geom, params)
    return clip_speed(limited, horizontal, vertical)


def clearances_from_geometry(points: torch.Tensor, geom: ShieldGeometry, params: SafetyParams | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Min static / dynamic gap per environment (meters). Dynamic uses moving flag via radius slots with motion."""
    params = params or load_safety_params()
    xy = points[..., :2]
    centers = geom.cylinder_xy
    radii = geom.cylinder_radius
    valid = geom.cylinder_valid
    if centers.shape[2]:
        delta = xy[:, :, None, :] - centers
        gap = torch.linalg.vector_norm(delta, dim=-1) - radii - params.body_radius
        if valid is not None:
            gap = gap.masked_fill(~valid, 1.0e3)
        static_gap = gap.amin(-1)
    else:
        static_gap = torch.full(points.shape[:2], 1.0e3, device=points.device, dtype=points.dtype)
    walls = torch.stack(
        (
            points[..., 0] + geom.half_extent_x - params.body_radius,
            geom.half_extent_x - params.body_radius - points[..., 0],
            points[..., 1] + geom.half_extent_y - params.body_radius,
            geom.half_extent_y - params.body_radius - points[..., 1],
            points[..., 2] - geom.min_altitude,
            geom.max_altitude - points[..., 2],
        ),
        dim=-1,
    ).amin(-1)
    static_gap = torch.minimum(static_gap, walls)
    # Without an explicit static/dynamic split, report dynamic as +inf placeholder.
    dynamic_gap = torch.full(points.shape[:2], 1.0e3, device=points.device, dtype=points.dtype)
    min_static = static_gap.amin(-1)
    min_dynamic = dynamic_gap.amin(-1)
    return min_static, min_dynamic


def apply_shield_command(
    nominal_command: torch.Tensor,
    points: torch.Tensor,
    geom: ShieldGeometry,
    *,
    peers: bool = True,
    params: SafetyParams | None = None,
) -> SafetyResult:
    """Filter [..., 4] (vx,vy,vz,yaw_rate); yaw_rate is kept from nominal."""
    params = params or load_safety_params()
    safe = shield_velocity_from_geometry(
        nominal_command[..., :3],
        points,
        geom,
        peers=peers,
        horizontal=params.pursuer_horizontal,
        vertical=params.pursuer_vertical,
        params=params,
    )
    executed = nominal_command.clone()
    executed[..., :3] = safe
    min_static, min_dynamic = clearances_from_geometry(points, geom, params)
    recovery = torch.zeros(nominal_command.shape[0], dtype=torch.bool, device=nominal_command.device)
    return build_safety_result(nominal_command, executed, min_static, min_dynamic, recovery)


def geometry_from_tracks(
    *,
    cylinder_xy: torch.Tensor,
    cylinder_radius: torch.Tensor,
    cylinder_motion_xy: torch.Tensor | None = None,
    cylinder_valid: torch.Tensor | None = None,
    half_extent_x: float | None = None,
    half_extent_y: float | None = None,
    min_altitude: float | None = None,
    max_altitude: float | None = None,
    params: SafetyParams | None = None,
) -> ShieldGeometry:
    """Build ShieldGeometry from onboard / replay tracks. Accepts [N,K,*] or [N,P,K,*]."""
    params = params or load_safety_params()

    def _expand(t: torch.Tensor, name: str) -> torch.Tensor:
        if t.ndim == 3 and name.endswith("xy"):
            # [N, K, 2] -> [N, 1, K, 2]
            return t.unsqueeze(1)
        if t.ndim == 2 and not name.endswith("xy"):
            return t.unsqueeze(1)
        return t

    xy = _expand(cylinder_xy, "xy")
    rad = cylinder_radius if cylinder_radius.ndim == 3 else cylinder_radius.unsqueeze(1)
    if cylinder_motion_xy is None:
        motion = torch.zeros_like(xy)
    else:
        motion = _expand(cylinder_motion_xy, "xy")
    valid = None if cylinder_valid is None else (cylinder_valid if cylinder_valid.ndim == 3 else cylinder_valid.unsqueeze(1))
    return ShieldGeometry(
        cylinder_xy=xy,
        cylinder_radius=rad,
        cylinder_motion_xy=motion,
        cylinder_valid=valid,
        half_extent_x=float(params.half_extent_x if half_extent_x is None else half_extent_x),
        half_extent_y=float(params.half_extent_y if half_extent_y is None else half_extent_y),
        min_altitude=float(params.min_altitude if min_altitude is None else min_altitude),
        max_altitude=float(params.max_altitude if max_altitude is None else max_altitude),
    )
