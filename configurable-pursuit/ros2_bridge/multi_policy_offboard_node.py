"""Multi-UAV Offboard: shared MAPPO + per-vehicle FSM under PX4 DDS namespaces.

Example (3 pursuers after multi-SITL with PX4_UXRCE_DDS_NS=px4_N):

  python -m ros2_bridge.multi_policy_offboard_node \\
    --vehicles px4_1:0,px4_2:1,px4_3:2 \\
    --torchscript .../policy_mean_command.ts --auto-start

Dry-run (no ROS):

  python -m ros2_bridge.multi_policy_offboard_node --dry-run-fsm
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from parallel.env.perception_protocol import PeerSlot
from ros2_bridge.frames import enu_velocity_to_ned, enu_yaw_rate_to_ned, ned_odometry_to_enu_pose, ned_velocity_to_enu
from ros2_bridge.offboard_fsm import (
    ARMING_STATE_ARMED,
    NAVIGATION_STATE_OFFBOARD,
    FsmConfig,
    OffboardFSM,
    OffboardPhase,
    SetpointENU,
    VehicleSnapshot,
    simulate_sitl_handshake,
)
from ros2_bridge.episode_referee import EpisodeReferee, episode_config_from_layout
from ros2_bridge.paths import resolve_policy_assets
from ros2_bridge.policy_loop import EgoState, PerceptionSnapshot, SingleUAVPolicyLoop
from ros2_bridge.scene_publisher_node import cylinders_from_layout
from ros2_bridge.sitl_perception import SitlMid360Track, unpack_cylinder_world
from ros2_bridge.world_frame import load_layout, spawn_xy, to_world


@dataclass
class VehicleSpec:
    namespace: str  # e.g. px4_1 (no leading slash)
    role_index: int
    # PX4 SITL: MAV_SYS_ID == px4_instance + 1. VehicleCommand.target_system must match.
    sys_id: int = 1


def _default_sys_id(namespace: str) -> int:
    """px4_1 / uav_2 → prefer trailing digits as instance, sys_id = instance + 1."""
    digits = "".join(ch if ch.isdigit() else " " for ch in namespace).split()
    if not digits:
        return 1
    return int(digits[-1]) + 1


def parse_vehicles(spec: str) -> list[VehicleSpec]:
    """'px4_1:0,px4_2:1,px4_3:2' or 'px4_1:0:2' (ns:role[:sys_id]) → VehicleSpec list."""
    out: list[VehicleSpec] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        bits = part.split(":")
        if len(bits) not in (2, 3):
            raise ValueError(f"vehicle entry must be ns:role or ns:role:sys_id, got {part!r}")
        ns = bits[0].strip().strip("/")
        role = int(bits[1])
        sys_id = int(bits[2]) if len(bits) == 3 else _default_sys_id(ns)
        out.append(VehicleSpec(namespace=ns, role_index=role, sys_id=sys_id))
    if not out:
        raise ValueError("empty --vehicles")
    roles = [v.role_index for v in out]
    if len(set(roles)) != len(roles):
        raise ValueError(f"duplicate role_index in {roles}")
    return out


def _topic(ns: str, suffix: str) -> str:
    return f"/{ns}/{suffix.lstrip('/')}"


def run_dry_run_fsm(n: int = 3) -> None:
    tails = []
    for i in range(n):
        rows = simulate_sitl_handshake()
        tails.append({"role": i, "final_phase": rows[-1]["phase"], "n": len(rows)})
        if rows[-1]["phase"] != "RUN_POLICY":
            raise SystemExit(f"role {i} FSM failed: {rows[-1]}")
    print(json.dumps({"vehicles": tails}, indent=2))


def run_ros(
    vehicles: list[VehicleSpec],
    *,
    checkpoint: Path | None,
    torchscript: Path | None,
    rate_hz: float,
    auto_start: bool,
    takeoff_height_m: float,
    enable_policy: bool,
    layout_path: Path | None = None,
) -> None:
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    except ImportError as exc:
        raise SystemExit("rclpy required for ROS mode; use --dry-run-fsm") from exc

    from px4_msgs.msg import (  # type: ignore
        OffboardControlMode,
        TrajectorySetpoint,
        VehicleCommand,
        VehicleOdometry,
        VehicleStatus,
    )
    from std_msgs.msg import Float32MultiArray

    qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    @dataclass
    class _Agent:
        spec: VehicleSpec
        fsm: OffboardFSM
        loop: SingleUAVPolicyLoop | None
        mid360: SitlMid360Track
        ego: EgoState = field(
            default_factory=lambda: EgoState(xyz_enu=torch.zeros(3), vel_enu=torch.zeros(3), yaw_rad=0.0)
        )
        odom_ok: bool = False
        armed: bool = False
        offboard: bool = False
        reached_policy: bool = False
        last_failsafe: str = ""
        pub_mode: object = None
        pub_sp: object = None
        pub_cmd: object = None
        pub_cmd_v1: object = None
        pub_diag: object = None

    class MultiPolicyOffboard(Node):
        def __init__(self) -> None:
            super().__init__("sage_multi_policy_offboard")
            self.rate_hz = rate_hz
            self.enable_policy = enable_policy
            self._layout = load_layout(layout_path)
            self._origins = spawn_xy(self._layout)
            self._t0 = time.time()
            self._last_tick_s = self._t0
            # Truth target from evader bridge (for MID-360 measurement only).
            self._target_truth: tuple[float, float, float] | None = None
            self._target_truth_vel = (0.0, 0.0, 0.0)
            self._target_truth_ok = False
            self._cylinders_world: list[tuple[float, float, float, float]] = cylinders_from_layout(
                self._layout, now_s=0.0
            )
            self.agents: list[_Agent] = []
            self.referee = EpisodeReferee(episode_config_from_layout(self._layout), n_pursuers=len(vehicles))
            self._episode_logged = False
            self.pub_episode = self.create_publisher(Float32MultiArray, "/sage/episode_status", 10)

            for spec in vehicles:
                loop = None
                if enable_policy:
                    loop = SingleUAVPolicyLoop(
                        checkpoint=checkpoint if checkpoint and checkpoint.is_file() else None,
                        torchscript=torchscript if torchscript and Path(torchscript).is_file() else None,
                        role_index=spec.role_index,
                        control_hz=rate_hz,
                    )
                agent = _Agent(
                    spec=spec,
                    fsm=OffboardFSM(FsmConfig(rate_hz=rate_hz, takeoff_height_m=takeoff_height_m)),
                    loop=loop,
                    mid360=SitlMid360Track(rng_seed=1000 + spec.role_index),
                )
                ns = spec.namespace
                agent.pub_mode = self.create_publisher(
                    OffboardControlMode, _topic(ns, "fmu/in/offboard_control_mode"), qos
                )
                agent.pub_sp = self.create_publisher(
                    TrajectorySetpoint, _topic(ns, "fmu/in/trajectory_setpoint"), qos
                )
                agent.pub_cmd = self.create_publisher(VehicleCommand, _topic(ns, "fmu/in/vehicle_command"), qos)
                agent.pub_cmd_v1 = self.create_publisher(
                    VehicleCommand, _topic(ns, "fmu/in/vehicle_command_v1"), qos
                )
                agent.pub_diag = self.create_publisher(
                    Float32MultiArray, f"/sage/{ns}/offboard_diag", 10
                )

                def _mk_odom_cb(a: _Agent):
                    def _cb(msg: VehicleOdometry) -> None:
                        pos = ned_odometry_to_enu_pose(
                            float(msg.position[0]), float(msg.position[1]), float(msg.position[2])
                        )
                        vel = ned_velocity_to_enu(
                            float(msg.velocity[0]), float(msg.velocity[1]), float(msg.velocity[2])
                        )
                        world = to_world(
                            (float(pos[0]), float(pos[1]), float(pos[2])),
                            self._origins.get(a.spec.namespace, (0.0, 0.0)),
                        )
                        a.ego.xyz_enu = torch.tensor(world, dtype=torch.float32)
                        a.ego.vel_enu = torch.tensor(vel, dtype=torch.float32)
                        q = getattr(msg, "q", None)
                        if q is not None and len(q) == 4:
                            w, x, y, z = (float(v) for v in q)
                            # PX4 q is NED; yaw about down ≈ ENU yaw for planar heading.
                            a.ego.yaw_rad = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                        a.odom_ok = True

                    return _cb

                def _mk_status_cb(a: _Agent):
                    def _cb(msg: VehicleStatus) -> None:
                        a.armed = int(msg.arming_state) == ARMING_STATE_ARMED
                        a.offboard = int(msg.nav_state) == NAVIGATION_STATE_OFFBOARD

                    return _cb

                self.create_subscription(
                    VehicleOdometry, _topic(ns, "fmu/out/vehicle_odometry"), _mk_odom_cb(agent), qos
                )
                self.create_subscription(
                    VehicleStatus, _topic(ns, "fmu/out/vehicle_status"), _mk_status_cb(agent), qos
                )
                self.create_subscription(
                    VehicleStatus, _topic(ns, "fmu/out/vehicle_status_v5"), _mk_status_cb(agent), qos
                )
                self.agents.append(agent)

            self.create_subscription(Float32MultiArray, "/sage/target_track", self._on_target_truth, 10)
            self.create_subscription(Float32MultiArray, "/sage/cylinder_world", self._on_cylinders, 10)
            self.create_timer(1.0 / rate_hz, self._on_timer)

            if auto_start:
                for a in self.agents:
                    a.fsm.request_start()
            self.get_logger().info(
                f"multi Offboard vehicles={[ (a.spec.namespace, a.spec.role_index) for a in self.agents ]} "
                f"policy={enable_policy} takeoff={takeoff_height_m}m "
                f"timeout={self.referee.cfg.timeout_s:.0f}s contact={self.referee.cfg.contact_radius}m "
                f"perception=per-ego MID-360"
            )

        def _on_target_truth(self, msg: Float32MultiArray) -> None:
            """Evader bridge truth — only used as MID-360 measurement source, not actor GT."""
            data = list(msg.data)
            if len(data) < 7:
                return
            self._target_truth = (float(data[0]), float(data[1]), float(data[2]))
            self._target_truth_vel = (float(data[3]), float(data[4]), float(data[5]))
            self._target_truth_ok = bool(data[6] > 0.5)

        def _on_cylinders(self, msg: Float32MultiArray) -> None:
            cyl = unpack_cylinder_world(list(msg.data))
            if cyl:
                self._cylinders_world = cyl

        def _peers_for(self, agent: _Agent) -> list[PeerSlot]:
            peers: list[PeerSlot] = []
            for index, other in enumerate(self.agents):
                if other is agent or not other.odom_ok:
                    continue
                alive = True
                if self.referee.state.started:
                    alive = bool(self.referee.state.active_pursuers[index])
                rel = other.ego.xyz_enu - agent.ego.xyz_enu
                peers.append(
                    PeerSlot(
                        relative_xyz=rel.to(dtype=torch.float32),
                        velocity_xyz=other.ego.vel_enu.to(dtype=torch.float32),
                        alive=alive,
                    )
                )
            return peers

        def _perception_for(self, agent: _Agent, dt: float, now: float) -> PerceptionSnapshot | None:
            if not self._target_truth_ok or self._target_truth is None or not agent.odom_ok:
                return None
            origin = tuple(float(x) for x in agent.ego.xyz_enu.tolist())
            track, slots = agent.mid360.update(
                dt,
                origin=origin,
                yaw=float(agent.ego.yaw_rad),
                target_truth=self._target_truth,
                cylinders=self._cylinders_world
                or cylinders_from_layout(self._layout, now_s=now - self._t0),
            )
            return PerceptionSnapshot(
                track=track,
                obstacles=slots,
                peers=self._peers_for(agent),
                stamp_s=now,
            )

        def _publish_cmd(self, agent: _Agent, command: int, p1=0.0, p2=0.0, p3=0.0, p4=0.0, p5=0.0, p6=0.0, p7=0.0) -> None:
            msg = VehicleCommand()
            msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
            msg.command = int(command)
            msg.param1 = float(p1)
            msg.param2 = float(p2)
            msg.param3 = float(p3)
            msg.param4 = float(p4)
            msg.param5 = float(p5)
            msg.param6 = float(p6)
            msg.param7 = float(p7)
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
            dt = max(1e-3, min(0.05, now - self._last_tick_s))
            self._last_tick_s = now
            # Refresh cylinder motion from layout if topic is quiet.
            self._cylinders_world = cylinders_from_layout(self._layout, now_s=now - self._t0) or self._cylinders_world

            for agent in self.agents:
                if agent.fsm.phase == OffboardPhase.RUN_POLICY:
                    agent.reached_policy = True

            track_ok = self._target_truth_ok and self._target_truth is not None
            # Wait until the evader is also airborne; otherwise grounded truth (arm
            # timeout) immediately trips physical_failure (z < 0.5 m).
            evader_airborne = bool(
                track_ok and self._target_truth is not None and self._target_truth[2] >= 0.8 * takeoff_height_m
            )
            if (
                not self.referee.state.started
                and track_ok
                and evader_airborne
                and all(a.reached_policy and a.odom_ok for a in self.agents)
            ):
                self.referee.start(now)
                self.get_logger().info("episode clock started (free_3d + MAPPO + MID-360)")

            if self.referee.state.started and not (self.referee.state.terminated or self.referee.state.truncated):
                assert self._target_truth is not None
                self.referee.step(
                    now,
                    self._target_truth,
                    [tuple(float(x) for x in a.ego.xyz_enu.tolist()) for a in self.agents],
                    evader_velocity_xy=self._target_truth_vel[:2],
                    pursuer_velocities_xy=[
                        (float(a.ego.vel_enu[0]), float(a.ego.vel_enu[1])) for a in self.agents
                    ],
                )

            ended = self.referee.state.terminated or self.referee.state.truncated
            if ended and not self._episode_logged:
                self._episode_logged = True
                self.get_logger().warn(
                    f"EPISODE END reason={self.referee.state.reason} outcome={self.referee.state.outcome} "
                    f"active={self.referee.state.active_pursuers} capture_id={self.referee.state.capture_pursuer}"
                )
                for agent in self.agents:
                    # Capture / crash often coincides with Gazebo body clash;
                    # cut motors immediately instead of a soft LAND descent.
                    agent.fsm.request_land(permanent=True, force_disarm=True)

            for index, agent in enumerate(self.agents):
                height = float(agent.ego.xyz_enu[2])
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
                    height_enu_m=height,
                    odom_ok=agent.odom_ok,
                    now_s=now,
                )
                policy_sp = SetpointENU()
                intervention = 0.0
                if (
                    self.enable_policy
                    and agent.loop is not None
                    and agent.fsm.phase == OffboardPhase.RUN_POLICY
                    and alive
                    and not ended
                ):
                    perc = self._perception_for(agent, dt, now)
                    out = agent.loop.step(agent.ego, perc, now_s=now, publish_ned=False)
                    if out["failsafe"]:
                        agent.last_failsafe = out["failsafe_reason"]
                        policy_sp = SetpointENU()
                    else:
                        agent.last_failsafe = ""
                        enu = out["enu"]
                        policy_sp = SetpointENU(enu["vx"], enu["vy"], enu["vz"], enu["yaw_rate"])
                    if agent.loop.diag.last_result is not None:
                        intervention = float(agent.loop.diag.last_result.intervention_norm.reshape(-1)[0])

                fsm_out = agent.fsm.step(
                    snap, policy_sp=policy_sp if agent.fsm.phase == OffboardPhase.RUN_POLICY else None
                )
                sp = policy_sp if fsm_out.allow_policy else fsm_out.setpoint
                for cmd in fsm_out.commands:
                    self._publish_cmd(
                        agent,
                        cmd.command,
                        cmd.param1,
                        cmd.param2,
                        cmd.param3,
                        cmd.param4,
                        cmd.param5,
                        cmd.param6,
                        cmd.param7,
                    )
                if fsm_out.engage_offboard_stream:
                    mode = OffboardControlMode()
                    mode.timestamp = int(self.get_clock().now().nanoseconds / 1000)
                    mode.position = False
                    mode.velocity = True
                    mode.acceleration = False
                    mode.attitude = False
                    mode.body_rate = False
                    agent.pub_mode.publish(mode)
                    ned = enu_velocity_to_ned(sp.vx, sp.vy, sp.vz)
                    traj = TrajectorySetpoint()
                    traj.timestamp = mode.timestamp
                    traj.velocity = [ned[0], ned[1], ned[2]]
                    traj.yawspeed = enu_yaw_rate_to_ned(sp.yaw_rate)
                    traj.position = [float("nan"), float("nan"), float("nan")]
                    agent.pub_sp.publish(traj)

                diag = Float32MultiArray()
                phase_id = float(list(OffboardPhase).index(agent.fsm.phase))
                diag.data = [
                    phase_id,
                    height,
                    1.0 if agent.armed else 0.0,
                    1.0 if agent.offboard else 0.0,
                    intervention,
                    1.0 if agent.last_failsafe else 0.0,
                    sp.vx,
                    sp.vy,
                    sp.vz,
                    float(agent.spec.role_index),
                ]
                agent.pub_diag.publish(diag)
                if agent.fsm.phase == OffboardPhase.FAULT:
                    self.get_logger().error(
                        f"{agent.spec.namespace} FAULT: {agent.fsm.fault_reason}",
                        throttle_duration_sec=1.0,
                    )
                elif agent.last_failsafe:
                    self.get_logger().warn(
                        f"{agent.spec.namespace} policy failsafe: {agent.last_failsafe}",
                        throttle_duration_sec=1.0,
                    )
            self._publish_episode(now)
            if int(now) % 2 == 0 and not ended and track_ok and self._target_truth is not None:
                parts = [
                    f"{a.spec.namespace}=({float(a.ego.xyz_enu[0]):.1f},{float(a.ego.xyz_enu[1]):.1f},{float(a.ego.xyz_enu[2]):.1f})"
                    for a in self.agents
                ]
                t = self._target_truth
                self.get_logger().info(
                    f"truth=({t[0]:.1f},{t[1]:.1f},{t[2]:.1f}) "
                    f"active={self.referee.state.active_pursuers} " + " ".join(parts),
                    throttle_duration_sec=2.0,
                )

    rclpy.init()
    node = MultiPolicyOffboard()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vehicles",
        default="px4_1:0,px4_2:1,px4_3:2",
        help="comma list ns:role_index for pursuers",
    )
    parser.add_argument("--dry-run-fsm", action="store_true")
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--no-policy", action="store_true")
    parser.add_argument("--takeoff-height-m", type=float, default=2.0)
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--torchscript", type=Path, default=None)
    parser.add_argument("--layout", type=Path, default=None)
    args = parser.parse_args()

    if args.dry_run_fsm:
        run_dry_run_fsm(n=3)
        return

    ckpt, ts = resolve_policy_assets()
    checkpoint = args.checkpoint or ckpt
    torchscript = args.torchscript or ts
    vehicles = parse_vehicles(args.vehicles)
    layout = args.layout or (Path(__file__).resolve().parent / "gazebo" / "sage_cylinders.json")
    run_ros(
        vehicles,
        checkpoint=checkpoint,
        torchscript=torchscript,
        rate_hz=args.rate_hz,
        auto_start=args.auto_start,
        takeoff_height_m=args.takeoff_height_m,
        enable_policy=not args.no_policy,
        layout_path=layout,
    )


if __name__ == "__main__":
    main()
