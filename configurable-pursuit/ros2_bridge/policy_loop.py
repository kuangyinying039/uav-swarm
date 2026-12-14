"""Isaac-free 50 Hz policy hold loop with shared velocity shield.

Decision period: 0.2 s (10 ticks). Between decisions the last executed command
is held — same contract as `mappo.hold_decision`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from parallel.env.perception_protocol import (
    OBS_DIM,
    ObstacleSlot,
    PeerSlot,
    TargetTrack,
    build_single_agent_obs_from_ego,
)
from parallel.env.safety_config import load_safety_params
from parallel.env.safety_types import SafetyResult
from parallel.env.velocity_shield import apply_shield_command, geometry_from_tracks
from parallel.tools.export_policy import PolicyMeanCommand, load_actor
from ros2_bridge.frames import enu_velocity_to_ned, enu_yaw_rate_to_ned


@dataclass
class EgoState:
    xyz_enu: torch.Tensor  # [3]
    vel_enu: torch.Tensor  # [3]
    yaw_rad: float
    alive: bool = True


@dataclass
class PerceptionSnapshot:
    track: TargetTrack
    obstacles: list[ObstacleSlot] = field(default_factory=list)
    peers: list[PeerSlot] = field(default_factory=list)
    stamp_s: float = 0.0


@dataclass
class LoopDiagnostics:
    tick: int = 0
    decision_index: int = 0
    last_nominal: torch.Tensor | None = None
    last_executed: torch.Tensor | None = None
    last_result: SafetyResult | None = None
    failsafe: bool = False
    failsafe_reason: str = ""


class SingleUAVPolicyLoop:
    def __init__(
        self,
        checkpoint: Path | None = None,
        torchscript: Path | None = None,
        *,
        role_index: int = 0,
        control_hz: float = 50.0,
        max_perception_age_s: float = 0.5,
    ):
        self.params = load_safety_params()
        self.control_hz = float(control_hz)
        self.ticks_per_decision = max(1, int(round(self.params.decision_dt * self.control_hz)))
        self.max_perception_age_s = float(max_perception_age_s)
        self.role_index = int(role_index)
        self.diag = LoopDiagnostics()
        self._policy: Callable[[torch.Tensor], torch.Tensor]
        if torchscript is not None and Path(torchscript).is_file():
            scripted = torch.jit.load(str(torchscript), map_location="cpu")
            self._policy = lambda obs: scripted(obs)
        elif checkpoint is not None and Path(checkpoint).is_file():
            actor = load_actor(Path(checkpoint), torch.device("cpu"))
            wrapper = PolicyMeanCommand(actor).eval()
            self._policy = lambda obs: wrapper(obs)
        else:
            raise ValueError("provide checkpoint or torchscript")
        self._held = torch.zeros(4)
        self._tick_in_decision = 0

    def _failsafe(self, reason: str) -> torch.Tensor:
        self.diag.failsafe = True
        self.diag.failsafe_reason = reason
        self._held = torch.zeros(4)
        self.diag.last_executed = self._held.clone()
        return self._held.clone()

    def step(
        self,
        ego: EgoState,
        perception: PerceptionSnapshot | None,
        now_s: float,
        *,
        publish_ned: bool = True,
    ) -> dict:
        """One 50 Hz tick. Returns dict with enu/ned commands and diagnostics."""
        self.diag.tick += 1
        self.diag.failsafe = False
        self.diag.failsafe_reason = ""

        if perception is None or (now_s - perception.stamp_s) > self.max_perception_age_s:
            cmd = self._failsafe("perception_timeout")
        elif not ego.alive:
            cmd = self._failsafe("ego_not_alive")
        else:
            if self._tick_in_decision == 0:
                obs = build_single_agent_obs_from_ego(
                    ego_xyz=ego.xyz_enu,
                    velocity_xyz=ego.vel_enu,
                    yaw_rad=torch.tensor(float(ego.yaw_rad)),
                    alive=torch.tensor(1.0 if ego.alive else 0.0),
                    world_track=perception.track,
                    obstacle_slots=perception.obstacles,
                    role_index=self.role_index,
                    peer_slots=perception.peers or None,
                )
                if obs.shape[-1] != OBS_DIM:
                    cmd = self._failsafe("bad_obs_dim")
                else:
                    with torch.no_grad():
                        nominal = self._policy(obs)[0].cpu()
                    # Obstacles + peers as cylinders. Only the ego point is checked
                    # against arena walls — bundling peer poses into `points` made
                    # one out-of-bounds teammate mark every vehicle unresolved.
                    xy: list[torch.Tensor] = []
                    radii: list[float] = []
                    valid: list[bool] = []
                    if perception.obstacles:
                        for slot in perception.obstacles[:3]:
                            center = ego.xyz_enu[:2] - slot.relative_xy.to(dtype=torch.float32)
                            xy.append(center)
                            radii.append(float(slot.radius_m))
                            valid.append(bool(slot.valid))
                    peer_r = float(self.params.body_contact) * 0.5
                    for peer in perception.peers:
                        if not peer.alive:
                            continue
                        peer_xy = (
                            ego.xyz_enu[:2]
                            + peer.relative_xyz.to(dtype=torch.float32).reshape(3)[:2]
                        )
                        xy.append(peer_xy)
                        radii.append(peer_r)
                        valid.append(True)
                    if xy:
                        cyl_xy = torch.stack(xy, dim=0).unsqueeze(0)
                        cyl_r = torch.tensor([radii], dtype=torch.float32)
                        cyl_v = torch.tensor([valid], dtype=torch.bool)
                    else:
                        cyl_xy = torch.zeros(1, 0, 2)
                        cyl_r = torch.zeros(1, 0)
                        cyl_v = None
                    geom = geometry_from_tracks(
                        cylinder_xy=cyl_xy,
                        cylinder_radius=cyl_r,
                        cylinder_valid=cyl_v,
                        params=self.params,
                    )
                    points = ego.xyz_enu.reshape(1, 1, 3)
                    result = apply_shield_command(
                        nominal.reshape(1, 1, 4),
                        points,
                        geom,
                        peers=False,
                        params=self.params,
                    )
                    if bool(result.unresolved[0]):
                        cmd = self._failsafe("shield_unresolved")
                    else:
                        self.diag.last_nominal = nominal.clone()
                        self.diag.last_result = result
                        self._held = result.executed[0, 0].cpu().clone()
                        self.diag.last_executed = self._held.clone()
                        self.diag.decision_index += 1
                        cmd = self._held.clone()
            else:
                cmd = self._held.clone()
            self._tick_in_decision = (self._tick_in_decision + 1) % self.ticks_per_decision

        enu = {
            "vx": float(cmd[0]),
            "vy": float(cmd[1]),
            "vz": float(cmd[2]),
            "yaw_rate": float(cmd[3]),
        }
        ned_v = enu_velocity_to_ned(enu["vx"], enu["vy"], enu["vz"])
        out = {
            "enu": enu,
            "ned": {
                "vx": ned_v[0],
                "vy": ned_v[1],
                "vz": ned_v[2],
                "yaw_rate": enu_yaw_rate_to_ned(enu["yaw_rate"]),
            },
            "failsafe": self.diag.failsafe,
            "failsafe_reason": self.diag.failsafe_reason,
            "decision_index": self.diag.decision_index,
            "tick": self.diag.tick,
            "hold_tick": self._tick_in_decision,
            "publish_frame": "ned" if publish_ned else "enu",
        }
        return out


def dry_run_demo(steps: int = 25) -> list[dict]:
    """No ROS required: hold timing smoke test against repo-relative export weights."""
    from ros2_bridge.paths import resolve_policy_assets

    ckpt, ts = resolve_policy_assets()
    if ckpt is None and ts is None:
        raise FileNotFoundError(
            "No MAPPO export found. Expected results/mappo-bc-rl/export/policy_mean_command.ts "
            "(or mappo_eval.pt) under the uav-swarm repo root. Run git pull on the VM."
        )
    loop = SingleUAVPolicyLoop(checkpoint=ckpt, torchscript=ts)
    ego = EgoState(
        xyz_enu=torch.tensor([0.0, 0.0, 5.0]),
        vel_enu=torch.zeros(3),
        yaw_rad=0.0,
    )
    track = TargetTrack(
        position_xyz=torch.tensor([3.0, 0.0, 5.0]),
        velocity_xyz=torch.zeros(3),
        valid=torch.tensor(True),
        forecast_15=torch.zeros(15),
    )
    perc = PerceptionSnapshot(track=track, obstacles=[], stamp_s=0.0)
    rows = []
    for i in range(steps):
        now = i / loop.control_hz
        perc.stamp_s = now
        rows.append(loop.step(ego, perc, now_s=now))
    return rows
