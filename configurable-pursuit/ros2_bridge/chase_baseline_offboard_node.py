"""Stable multi-pursuer bring-up: climb, then chase /sage/target_track.

No MAPPO and no velocity shield. Commands are clipped to the Radar5 pursuer
speed limits with soft wall / peer repulsion so Gazebo shows a clear chase
before the learned policy is re-enabled.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ros2_bridge.episode_referee import EpisodeReferee, episode_config_from_layout
from ros2_bridge.frames import enu_velocity_to_ned, enu_yaw_rate_to_ned, ned_odometry_to_enu_pose, ned_velocity_to_enu
from ros2_bridge.offboard_fsm import (
    ARMING_STATE_ARMED,
    NAVIGATION_STATE_OFFBOARD,
    FsmConfig,
    OffboardFSM,
    OffboardPhase,
    SetpointENU,
    VehicleSnapshot,
)
from ros2_bridge.world_frame import flight_altitude_m, load_layout, spawn_xy, to_world

PURSUER_HORIZONTAL = 1.48
PURSUER_VERTICAL = 0.8
MAX_YAW_RATE = 1.4


def _unit(x: float, y: float, z: float = 0.0) -> tuple[float, float, float]:
    norm = math.sqrt(x * x + y * y + z * z)
    if norm < 1e-6:
        return 0.0, 0.0, 0.0
    return x / norm, y / norm, z / norm


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class VehicleSpec:
    namespace: str
    role_index: int
    sys_id: int


def parse_vehicles(spec: str) -> list[VehicleSpec]:
    out: list[VehicleSpec] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        bits = part.split(":")
        ns = bits[0].strip("/")
        role = int(bits[1]) if len(bits) > 1 else len(out)
        sys_id = int(bits[2]) if len(bits) > 2 else int(ns.rsplit("_", 1)[-1]) + 1
        out.append(VehicleSpec(ns, role, sys_id))
    return out


def chase_command(
    position: tuple[float, float, float],
    target: tuple[float, float, float],
    peers: list[tuple[float, float, float]],
    *,
    half_x: float,
    half_y: float,
    cruise_z: float,
) -> SetpointENU:
    aim_z = _clamp(target[2], 2.0, 10.0)
    dx, dy, dz = target[0] - position[0], target[1] - position[1], aim_z - position[2]
    ux, uy, uz = _unit(dx, dy, dz)
    vx, vy, vz = ux * PURSUER_HORIZONTAL, uy * PURSUER_HORIZONTAL, uz * PURSUER_VERTICAL
    # Soft peer separation.
    for px, py, pz in peers:
        rx, ry, rz = position[0] - px, position[1] - py, position[2] - pz
        dist = math.sqrt(rx * rx + ry * ry + rz * rz)
        if dist < 2.0 and dist > 1e-3:
            push = (2.0 - dist) / 2.0
            nx, ny, nz = rx / dist, ry / dist, rz / dist
            vx += nx * push * 0.8
            vy += ny * push * 0.8
            vz += nz * push * 0.4
    # Soft arena walls.
    for axis, coord, bound, add in (
        (0, position[0], half_x - 0.8, lambda g: (g, 0.0)),
        (1, position[1], half_y - 0.8, lambda g: (0.0, g)),
    ):
        gap = bound - abs(coord)
        if gap < 1.5:
            sign = 1.0 if coord >= 0 else -1.0
            strength = _clamp(1.5 - gap, 0.0, 1.5)
            gx, gy = add(-sign * strength)
            vx += gx
            vy += gy
    # Prefer the cruise band when far from the target altitude.
    vz = 0.7 * vz + 0.3 * _clamp(cruise_z - position[2], -PURSUER_VERTICAL, PURSUER_VERTICAL)
    speed = math.hypot(vx, vy)
    if speed > PURSUER_HORIZONTAL:
        vx *= PURSUER_HORIZONTAL / speed
        vy *= PURSUER_HORIZONTAL / speed
    vz = _clamp(vz, -PURSUER_VERTICAL, PURSUER_VERTICAL)
    return SetpointENU(vx, vy, vz, 0.0)


def run(
    vehicles: list[VehicleSpec],
    *,
    layout_path: Path,
    rate_hz: float,
    takeoff_height_m: float,
) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleOdometry, VehicleStatus
    from std_msgs.msg import Float32MultiArray

    layout = load_layout(layout_path)
    origins = spawn_xy(layout)
    half_x = float(layout["bounds"]["half_extent_x"])
    half_y = float(layout["bounds"]["half_extent_y"])
    cruise = float(takeoff_height_m)
    qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    @dataclass
    class Agent:
        spec: VehicleSpec
        fsm: OffboardFSM
        position: tuple[float, float, float] = (0.0, 0.0, 0.0)
        velocity_xy: tuple[float, float] = (0.0, 0.0)
        odom_ok: bool = False
        armed: bool = False
        offboard: bool = False
        reached_policy: bool = False
        pub_mode: object = None
        pub_sp: object = None
        pub_cmd: object = None
        pub_cmd_v1: object = None

    class ChaseBaseline(Node):
        def __init__(self) -> None:
            super().__init__("sage_chase_baseline")
            self.agents: list[Agent] = []
            self.target = (0.0, -11.0, cruise)
            self.target_vel = (0.0, 0.0)
            self.target_ok = False
            self.target_stamp = 0.0
            self.referee = EpisodeReferee(episode_config_from_layout(layout), n_pursuers=len(vehicles))
            self._episode_logged = False
            self.pub_episode = self.create_publisher(Float32MultiArray, "/sage/episode_status", 10)
            for spec in vehicles:
                agent = Agent(
                    spec=spec,
                    fsm=OffboardFSM(FsmConfig(rate_hz=rate_hz, takeoff_height_m=cruise)),
                )
                agent.fsm.request_start()
                origin = origins.get(spec.namespace, (0.0, 0.0))
                agent.position = (origin[0], origin[1], 0.3)
                ns = spec.namespace
                agent.pub_mode = self.create_publisher(OffboardControlMode, f"/{ns}/fmu/in/offboard_control_mode", qos)
                agent.pub_sp = self.create_publisher(TrajectorySetpoint, f"/{ns}/fmu/in/trajectory_setpoint", qos)
                agent.pub_cmd = self.create_publisher(VehicleCommand, f"/{ns}/fmu/in/vehicle_command", qos)
                agent.pub_cmd_v1 = self.create_publisher(VehicleCommand, f"/{ns}/fmu/in/vehicle_command_v1", qos)

                def _odom(a: Agent):
                    def cb(msg: VehicleOdometry) -> None:
                        local = ned_odometry_to_enu_pose(
                            float(msg.position[0]), float(msg.position[1]), float(msg.position[2])
                        )
                        vel = ned_velocity_to_enu(
                            float(msg.velocity[0]), float(msg.velocity[1]), float(msg.velocity[2])
                        )
                        a.position = to_world(
                            (float(local[0]), float(local[1]), float(local[2])),
                            origins.get(a.spec.namespace, (0.0, 0.0)),
                        )
                        a.velocity_xy = (float(vel[0]), float(vel[1]))
                        a.odom_ok = True

                    return cb

                def _status(a: Agent):
                    def cb(msg: VehicleStatus) -> None:
                        a.armed = int(msg.arming_state) == ARMING_STATE_ARMED
                        a.offboard = int(msg.nav_state) == NAVIGATION_STATE_OFFBOARD

                    return cb

                self.create_subscription(VehicleOdometry, f"/{ns}/fmu/out/vehicle_odometry", _odom(agent), qos)
                self.create_subscription(VehicleStatus, f"/{ns}/fmu/out/vehicle_status", _status(agent), qos)
                self.create_subscription(VehicleStatus, f"/{ns}/fmu/out/vehicle_status_v5", _status(agent), qos)
                self.agents.append(agent)

            self.create_subscription(Float32MultiArray, "/sage/target_track", self._on_target, 10)
            self.create_timer(1.0 / rate_hz, self._on_timer)
            self.get_logger().info(
                f"chase baseline vehicles={[a.spec.namespace for a in self.agents]} cruise={cruise}m "
                f"timeout={self.referee.cfg.timeout_s:.0f}s contact={self.referee.cfg.contact_radius}m"
            )

        def _on_target(self, msg: Float32MultiArray) -> None:
            data = list(msg.data)
            if len(data) < 7 or data[6] <= 0.5:
                return
            self.target = (float(data[0]), float(data[1]), float(data[2]))
            self.target_vel = (float(data[3]), float(data[4]))
            self.target_ok = True
            self.target_stamp = time.time()

        def _publish_cmd(self, agent: Agent, command: int, p1=0.0, p2=0.0) -> None:
            msg = VehicleCommand()
            msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
            msg.command = int(command)
            msg.param1 = float(p1)
            msg.param2 = float(p2)
            msg.target_system = int(agent.spec.sys_id)
            msg.target_component = 1
            msg.source_system = 1
            msg.source_component = 1
            msg.from_external = True
            agent.pub_cmd.publish(msg)
            agent.pub_cmd_v1.publish(msg)

        def _publish_episode(self, now: float) -> None:
            st = self.referee.state
            msg = Float32MultiArray()
            elapsed = 0.0 if not st.started else max(0.0, now - st.start_s)
            msg.data = [
                float(st.outcome),
                1.0 if st.terminated else 0.0,
                1.0 if st.truncated else 0.0,
                float(elapsed),
                float(st.capture_pursuer),
                *[1.0 if alive else 0.0 for alive in st.active_pursuers],
            ]
            self.pub_episode.publish(msg)

        def _on_timer(self) -> None:
            now = time.time()
            stale = (not self.target_ok) or (now - self.target_stamp > 1.0)
            for agent in self.agents:
                if agent.fsm.phase == OffboardPhase.RUN_POLICY:
                    agent.reached_policy = True

            # Start the Isaac clock only after takeoff, so climb does not trip height failure.
            if (
                not self.referee.state.started
                and self.target_ok
                and all(a.reached_policy and a.odom_ok for a in self.agents)
            ):
                self.referee.start(now)
                self.get_logger().info("episode clock started (free_3d termination rules)")

            if self.referee.state.started and not (self.referee.state.terminated or self.referee.state.truncated):
                self.referee.step(
                    now,
                    self.target,
                    [a.position for a in self.agents],
                    evader_velocity_xy=self.target_vel,
                    pursuer_velocities_xy=[a.velocity_xy for a in self.agents],
                )

            ended = self.referee.state.terminated or self.referee.state.truncated
            if ended and not self._episode_logged:
                self._episode_logged = True
                self.get_logger().warn(
                    f"EPISODE END reason={self.referee.state.reason} outcome={self.referee.state.outcome} "
                    f"active={self.referee.state.active_pursuers} capture_id={self.referee.state.capture_pursuer}"
                )
                for agent in self.agents:
                    agent.fsm.request_land(permanent=True, force_disarm=True)

            for index, agent in enumerate(self.agents):
                alive = self.referee.state.active_pursuers[index]
                if (
                    self.referee.state.started
                    and not alive
                    and not ended
                    and agent.fsm.phase
                    in (OffboardPhase.RUN_POLICY, OffboardPhase.TAKEOFF, OffboardPhase.HOLD)
                ):
                    agent.fsm.request_land(permanent=True, force_disarm=True)
                    self.get_logger().warn(
                        f"{agent.spec.namespace} disabled (collision/OOB/physical); landing",
                        throttle_duration_sec=2.0,
                    )
                snap = VehicleSnapshot(
                    armed=agent.armed,
                    nav_state_offboard=agent.offboard,
                    height_enu_m=agent.position[2],
                    odom_ok=agent.odom_ok,
                    now_s=now,
                )
                peers = [
                    other.position
                    for j, other in enumerate(self.agents)
                    if other is not agent and other.odom_ok and self.referee.state.active_pursuers[j]
                ]
                policy = None
                if (
                    agent.fsm.phase == OffboardPhase.RUN_POLICY
                    and not stale
                    and alive
                    and not ended
                ):
                    policy = chase_command(
                        agent.position,
                        self.target,
                        peers,
                        half_x=half_x,
                        half_y=half_y,
                        cruise_z=cruise,
                    )
                out = agent.fsm.step(snap, policy_sp=policy)
                for cmd in out.commands:
                    self._publish_cmd(agent, cmd.command, cmd.param1, cmd.param2)
                if out.engage_offboard_stream:
                    mode = OffboardControlMode()
                    mode.timestamp = int(self.get_clock().now().nanoseconds / 1000)
                    mode.velocity = True
                    agent.pub_mode.publish(mode)
                    sp = policy if out.allow_policy and policy is not None else out.setpoint
                    ned = enu_velocity_to_ned(sp.vx, sp.vy, sp.vz)
                    traj = TrajectorySetpoint()
                    traj.timestamp = mode.timestamp
                    traj.velocity = [ned[0], ned[1], ned[2]]
                    traj.yawspeed = enu_yaw_rate_to_ned(sp.yaw_rate)
                    traj.position = [float("nan"), float("nan"), float("nan")]
                    agent.pub_sp.publish(traj)

            self._publish_episode(now)
            if int(now) % 2 == 0 and not ended:
                parts = [f"{a.spec.namespace}=({a.position[0]:.1f},{a.position[1]:.1f},{a.position[2]:.1f})" for a in self.agents]
                active = self.referee.state.active_pursuers
                self.get_logger().info(
                    f"target=({self.target[0]:.1f},{self.target[1]:.1f},{self.target[2]:.1f}) "
                    f"active={active} " + " ".join(parts),
                    throttle_duration_sec=2.0,
                )

    rclpy.init()
    node = ChaseBaseline()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicles", default="px4_1:0,px4_2:1,px4_3:2")
    parser.add_argument("--layout", type=Path, default=None)
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--takeoff-height-m", type=float, default=None)
    parser.add_argument("--auto-start", action="store_true")
    args = parser.parse_args()
    if not args.auto_start:
        raise SystemExit("pass --auto-start")
    layout = args.layout or (Path(__file__).resolve().parent / "gazebo" / "sage_cylinders.json")
    height = args.takeoff_height_m if args.takeoff_height_m is not None else flight_altitude_m(load_layout(layout))
    # Silence unused import used by callers inspecting frames.
    _ = ned_velocity_to_enu
    run(parse_vehicles(args.vehicles), layout_path=layout, rate_hz=args.rate_hz, takeoff_height_m=height)


if __name__ == "__main__":
    main()
