"""Perception / observation contracts shared by simulation and onboard bridges.

Shapes match `hetero.graph_observation` consumers. Single-UAV sim2real fills
peer slots as invalid (zeros + alive=0) so a 64-D trained Actor can run without
teammate communication.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from parallel.env.radar5_contract import PURSUER_HORIZONTAL, PURSUER_VERTICAL
from parallel.training.hetero import (
    BLIND,
    K_OBSTACLES,
    OBSTACLE_DIM,
    PEER_DIM,
    SELF_DIM,
    TARGET_DIM,
    observation_slices,
)

N_PURSUERS_TRAINED = 3
OBS_DIM = SELF_DIM + TARGET_DIM + (N_PURSUERS_TRAINED - 1) * PEER_DIM + K_OBSTACLES * OBSTACLE_DIM  # 64
POS_SCALE = (20.0, 20.0, 12.0)
TARGET_SPEED_SCALE = (1.52, 1.52, 0.88)
OWN_SPEED_SCALE = (PURSUER_HORIZONTAL, PURSUER_HORIZONTAL, PURSUER_VERTICAL)


@dataclass(frozen=True)
class TargetTrack:
    """World-frame target track used to fill the target node."""

    position_xyz: torch.Tensor  # [3] or [B, 3]
    velocity_xyz: torch.Tensor
    valid: torch.Tensor  # bool [] or [B]
    forecast_15: torch.Tensor | None = None  # [15] or [B, 15]; EPN output or zeros


@dataclass(frozen=True)
class ObstacleSlot:
    """One obstacle node in the actor graph (relative horizontal geometry)."""

    relative_xy: torch.Tensor  # [2] ego - center, meters before scale
    gap_m: float
    radius_m: float
    dynamic: float  # 0 static / 1 dynamic
    valid: bool


@dataclass(frozen=True)
class PeerSlot:
    """One teammate node. relative_xyz = peer_world - ego_world (matches hetero._peers)."""

    relative_xyz: torch.Tensor  # [3] meters before scale
    velocity_xyz: torch.Tensor  # [3] world-frame peer velocity
    alive: bool = True


def empty_peer_block(batch: int, device, dtype) -> torch.Tensor:
    """Two invalid peer nodes (alive flag 0), width 2 * PEER_DIM."""
    return torch.zeros(batch, (N_PURSUERS_TRAINED - 1) * PEER_DIM, device=device, dtype=dtype)


def pack_peer_slots(peers: list[PeerSlot], batch: int, device, dtype) -> torch.Tensor:
    """Pack up to N_PURSUERS_TRAINED-1 peers, nearest-first by horizontal distance."""
    if batch != 1:
        raise ValueError("list[PeerSlot] packing currently supports batch=1")
    n_slots = N_PURSUERS_TRAINED - 1
    block = torch.zeros(batch, n_slots, PEER_DIM, device=device, dtype=dtype)
    ranked: list[tuple[float, PeerSlot]] = []
    for peer in peers:
        if not peer.alive:
            continue
        rel = peer.relative_xyz.to(device=device, dtype=dtype).reshape(3)
        ranked.append((float(torch.linalg.vector_norm(rel[:2])), peer))
    ranked.sort(key=lambda t: t[0])
    pos_scale = torch.tensor(POS_SCALE, device=device, dtype=dtype)
    own_scale = torch.tensor(OWN_SPEED_SCALE, device=device, dtype=dtype)
    for index, (_, peer) in enumerate(ranked[:n_slots]):
        rel = peer.relative_xyz.to(device=device, dtype=dtype).reshape(3)
        vel = peer.velocity_xyz.to(device=device, dtype=dtype).reshape(3)
        block[0, index, 0:3] = rel / pos_scale
        block[0, index, 3:6] = vel / own_scale
        block[0, index, 6] = 1.0
    return block.reshape(batch, n_slots * PEER_DIM)


def pack_obstacle_slots(slots: list[ObstacleSlot], batch: int, device, dtype) -> torch.Tensor:
    """Pack up to K_OBSTACLES slots into a flat [B, K*6] block."""
    block = torch.zeros(batch, K_OBSTACLES, OBSTACLE_DIM, device=device, dtype=dtype)
    for index, slot in enumerate(slots[:K_OBSTACLES]):
        if not slot.valid:
            continue
        rel = slot.relative_xy.to(device=device, dtype=dtype).reshape(2)
        if batch != 1:
            raise ValueError("list[ObstacleSlot] packing currently supports batch=1; pass tensors for batched use")
        block[0, index, 0] = rel[0] / 20.0
        block[0, index, 1] = rel[1] / 20.0
        block[0, index, 2] = float(slot.gap_m) / 5.0
        block[0, index, 3] = float(slot.radius_m) / 2.0
        block[0, index, 4] = float(slot.dynamic)
        block[0, index, 5] = 1.0
    return block.reshape(batch, K_OBSTACLES * OBSTACLE_DIM)


def build_single_agent_obs(
    *,
    velocity_xyz: torch.Tensor,
    yaw_rad: torch.Tensor,
    height_m: torch.Tensor,
    alive: torch.Tensor,
    track: TargetTrack,
    obstacle_slots: list[ObstacleSlot] | torch.Tensor,
    role_index: int = 0,
    peer_slots: list[PeerSlot] | torch.Tensor | None = None,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Build one 64-D observation.

    Peer slots default to invalid zeros (single-UAV). Pass `peer_slots` for multi-UAV.
    Returns shape [B, 64]. `role_index` selects which of the three one-hot role
    bits is set (training used three shared roles).
    """
    vel = velocity_xyz.reshape(-1, 3)
    batch = vel.shape[0]
    device = device or vel.device
    dtype = dtype or vel.dtype
    yaw = yaw_rad.reshape(batch, 1).to(device=device, dtype=dtype)
    height = height_m.reshape(batch, 1).to(device=device, dtype=dtype)
    alive_f = alive.reshape(batch, 1).to(device=device, dtype=dtype)

    own_scale = vel.new_tensor(OWN_SPEED_SCALE)
    identity = torch.zeros(batch, N_PURSUERS_TRAINED, device=device, dtype=dtype)
    if not 0 <= int(role_index) < N_PURSUERS_TRAINED:
        raise ValueError(f"role_index must be in [0, {N_PURSUERS_TRAINED})")
    identity[:, int(role_index)] = 1.0

    tgt_pos = track.position_xyz.reshape(batch, 3).to(device=device, dtype=dtype)
    tgt_vel = track.velocity_xyz.reshape(batch, 3).to(device=device, dtype=dtype)
    valid = track.valid.reshape(batch).to(device=device, dtype=torch.bool)
    # Ego-relative target: caller may pass world target; relative = ego - target
    # is filled by providing ego position via height/velocity only — require
    # relative already if position is relative. Convention: position_xyz is
    # WORLD target; ego XY unknown here → callers should pass relative via
    # a dedicated path. For onboard we accept WORLD and require ego_xyz.
    raise_if_world = False  # documented: use build_single_agent_obs_from_ego

    if raise_if_world:
        pass

    # This helper expects track.position_xyz / velocity already relative to ego
    # when used without ego_xyz; see build_single_agent_obs_from_ego below.
    pos_scale = vel.new_tensor(POS_SCALE)
    speed_scale = vel.new_tensor(TARGET_SPEED_SCALE)
    relative = tgt_pos / pos_scale
    relative = torch.where(valid.unsqueeze(-1), relative, torch.full_like(relative, BLIND))
    tgt_vel_n = torch.where(valid.unsqueeze(-1), tgt_vel / speed_scale, torch.zeros_like(tgt_vel))
    if track.forecast_15 is None:
        forecast = vel.new_zeros(batch, 15)
    else:
        forecast = track.forecast_15.reshape(batch, 15).to(device=device, dtype=dtype)
    forecast = torch.where(valid.unsqueeze(-1), forecast, torch.zeros_like(forecast))
    detected = valid.unsqueeze(-1).to(dtype)

    self_node = torch.cat((vel / own_scale, yaw / torch.pi, height / 12.0, alive_f, detected, identity), dim=-1)
    target_node = torch.cat((relative, tgt_vel_n, forecast, detected), dim=-1)
    if peer_slots is None:
        peer_node = empty_peer_block(batch, device, dtype)
    elif torch.is_tensor(peer_slots):
        peer_node = peer_slots.reshape(batch, (N_PURSUERS_TRAINED - 1) * PEER_DIM).to(device=device, dtype=dtype)
    else:
        peer_node = pack_peer_slots(peer_slots, batch, device, dtype)
    if torch.is_tensor(obstacle_slots):
        obstacle_node = obstacle_slots.reshape(batch, K_OBSTACLES * OBSTACLE_DIM).to(device=device, dtype=dtype)
    else:
        obstacle_node = pack_obstacle_slots(obstacle_slots, batch, device, dtype)
    obs = torch.cat((self_node, target_node, peer_node, obstacle_node), dim=-1)
    if obs.shape[-1] != OBS_DIM:
        raise RuntimeError(f"expected obs dim {OBS_DIM}, got {obs.shape[-1]}")
    return obs


def build_single_agent_obs_from_ego(
    *,
    ego_xyz: torch.Tensor,
    velocity_xyz: torch.Tensor,
    yaw_rad: torch.Tensor,
    alive: torch.Tensor,
    world_track: TargetTrack,
    obstacle_slots: list[ObstacleSlot] | torch.Tensor,
    role_index: int = 0,
    peer_slots: list[PeerSlot] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Same as build_single_agent_obs but converts world target to ego-relative."""
    ego = ego_xyz.reshape(-1, 3)
    batch = ego.shape[0]
    tgt = world_track.position_xyz.reshape(batch, 3)
    vel_t = world_track.velocity_xyz.reshape(batch, 3)
    relative = ego - tgt
    # Relative target velocity in world = target_vel - ego_vel is NOT what training
    # stores: training stores sensed target velocity / speed_scale (world track vel).
    # Keep world track velocity to match graph_observation.
    track = TargetTrack(
        position_xyz=relative,
        velocity_xyz=vel_t,
        valid=world_track.valid,
        forecast_15=world_track.forecast_15,
    )
    height = ego[..., 2:3]
    return build_single_agent_obs(
        velocity_xyz=velocity_xyz,
        yaw_rad=yaw_rad,
        height_m=height,
        alive=alive,
        track=track,
        obstacle_slots=obstacle_slots,
        role_index=role_index,
        peer_slots=peer_slots,
    )


def observation_layout() -> dict:
    """Human-readable layout for onboard docs and bag schema."""
    slices = observation_slices(N_PURSUERS_TRAINED)
    return {
        "obs_dim": OBS_DIM,
        "n_pursuers_trained": N_PURSUERS_TRAINED,
        "slices": {name: {"start": s, "stop": e, "width": w} for name, (s, e, w) in slices.items()},
        "single_uav_peers": "zero-filled invalid peers (alive=0)",
        "decision_dt": 0.2,
        "max_decision_steps": 320,
    }
