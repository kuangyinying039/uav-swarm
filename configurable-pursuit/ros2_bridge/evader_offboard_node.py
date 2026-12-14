"""Fly the px4_0 evader with the Isaac goal_avoid law toward the north goal.

The vehicle arms and climbs to the scenario altitude, then tracks the same
horizontal potential and vertical dodge used in training. Pursuer positions
come from their world-frame odometry. Cylinders come from the fixed layout.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ros2_bridge.evader_policy import LEVEL_SPEED, goal_avoid_velocity, vertical_velocity, yaw_rate
from ros2_bridge.frames import enu_velocity_to_ned, enu_yaw_rate_to_ned, ned_odometry_to_enu_pose
from ros2_bridge.offboard_fsm import (
    ARMING_STATE_ARMED,
    NAVIGATION_STATE_OFFBOARD,
    FsmConfig,
    OffboardFSM,
    OffboardPhase,
    SetpointENU,
    VehicleSnapshot,
)
from ros2_bridge.scene_publisher_node import cylinders_from_layout
from ros2_bridge.world_frame import flight_altitude_m, load_layout, spawn_xy, to_world


def run(layout_path: Path, *, level: str, rate_hz: float, namespace: str) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleOdometry, VehicleStatus
    from std_msgs.msg import Float32MultiArray

    layout = load_layout(layout_path)
    origins = spawn_xy(layout)
    if namespace not in origins:
        raise SystemExit(f"{namespace} has no spawn in {layout_path}")
    goal_xy = (float(layout["goal_xy"][0]), float(layout["goal_xy"][1]))
    altitude = flight_altitude_m(layout)
    horizontal, vertical_limit = LEVEL_SPEED[level]
    half_x = float(layout["bounds"]["half_extent_x"])
    half_y = float(layout["bounds"]["half_extent_y"])
    robot_radius = float(layout.get("evader_radius", 0.3))
    pursuer_radius = 0.3
    pursuer_ns = [name for name in origins if name != namespace]
    sys_id = int(namespace.rsplit("_", 1)[-1]) + 1

    qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    class EvaderOffboard(Node):
        def __init__(self) -> None:
            super().__init__("sage_evader_offboard")
            # Quad-vehicle SITL often needs longer than 5 s for the 4th arm.
            self.fsm = OffboardFSM(
                FsmConfig(
                    rate_hz=rate_hz,
                    takeoff_height_m=altitude,
                    arm_timeout_s=20.0,
                    mode_timeout_s=15.0,
                )
            )
            self.fsm.request_start()
            self.origin = origins[namespace]
            self.position = (*self.origin, 0.3)
            self.yaw = 0.0
            self.odom_ok = False
            self.armed = False
            self.offboard = False
            self.pursuers: dict[str, tuple[float, float, float]] = {}
            self.episode_over = False
            self._last_arm_retry_s = 0.0
            self.t0 = time.time()
            prefix = f"/{namespace}/fmu"
            self.pub_mode = self.create_publisher(OffboardControlMode, f"{prefix}/in/offboard_control_mode", qos)
            self.pub_sp = self.create_publisher(TrajectorySetpoint, f"{prefix}/in/trajectory_setpoint", qos)
            self.pub_cmd = self.create_publisher(VehicleCommand, f"{prefix}/in/vehicle_command", qos)
            self.pub_cmd_v1 = self.create_publisher(VehicleCommand, f"{prefix}/in/vehicle_command_v1", qos)
            self.create_subscription(VehicleOdometry, f"{prefix}/out/vehicle_odometry", self._on_odom, qos)
            self.create_subscription(VehicleStatus, f"{prefix}/out/vehicle_status", self._on_status, qos)
            self.create_subscription(VehicleStatus, f"{prefix}/out/vehicle_status_v5", self._on_status, qos)
            self.create_subscription(Float32MultiArray, "/sage/episode_status", self._on_episode, 10)
            for name in pursuer_ns:
                self.create_subscription(
                    VehicleOdometry,
                    f"/{name}/fmu/out/vehicle_odometry",
                    lambda msg, ns=name: self._on_pursuer(ns, msg),
                    qos,
                )
            self.create_timer(1.0 / rate_hz, self._on_timer)
            self.get_logger().info(
                f"evader {namespace} spawn={self.origin} goal={goal_xy} altitude={altitude}m "
                f"level={level} speed={horizontal}/{vertical_limit}"
            )

        def _on_odom(self, msg: VehicleOdometry) -> None:
            local = ned_odometry_to_enu_pose(float(msg.position[0]), float(msg.position[1]), float(msg.position[2]))
            self.position = to_world((float(local[0]), float(local[1]), float(local[2])), self.origin)
            q = getattr(msg, "q", None)
            if q is not None and len(q) == 4:
                w, x, y, z = (float(v) for v in q)
                self.yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            self.odom_ok = True

        def _on_pursuer(self, ns: str, msg: VehicleOdometry) -> None:
            local = ned_odometry_to_enu_pose(float(msg.position[0]), float(msg.position[1]), float(msg.position[2]))
            self.pursuers[ns] = to_world((float(local[0]), float(local[1]), float(local[2])), origins[ns])

        def _on_status(self, msg: VehicleStatus) -> None:
            self.armed = int(msg.arming_state) == ARMING_STATE_ARMED
            self.offboard = int(msg.nav_state) == NAVIGATION_STATE_OFFBOARD

        def _on_episode(self, msg: Float32MultiArray) -> None:
            data = list(msg.data)
            if len(data) < 3:
                return
            if (data[1] > 0.5 or data[2] > 0.5) and not self.episode_over:
                self.episode_over = True
                outcome = int(data[0])
                self.get_logger().warn(f"episode ended (outcome={outcome}); force-disarm evader")
                self.fsm.request_land(permanent=True, force_disarm=True)
            elif self.episode_over and self.fsm.phase in (
                OffboardPhase.RUN_POLICY,
                OffboardPhase.TAKEOFF,
                OffboardPhase.HOLD,
                OffboardPhase.PRESTREAM,
                OffboardPhase.LAND,
            ):
                self.fsm.request_land(permanent=True, force_disarm=True)

        def _publish_cmd(self, command: int, p1=0.0, p2=0.0) -> None:
            msg = VehicleCommand()
            msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
            msg.command = int(command)
            msg.param1 = float(p1)
            msg.param2 = float(p2)
            msg.target_system = sys_id
            msg.target_component = 1
            msg.source_system = 1
            msg.source_component = 1
            msg.from_external = True
            self.pub_cmd.publish(msg)
            self.pub_cmd_v1.publish(msg)

        def _command(self) -> SetpointENU:
            circles = [
                (x, y, radius)
                for x, y, radius, _dyn in cylinders_from_layout(layout, now_s=time.time() - self.t0)
            ]
            circles.extend((px, py, pursuer_radius) for px, py, _pz in self.pursuers.values())
            vx, vy = goal_avoid_velocity(
                self.position[:2],
                goal_xy,
                circles,
                robot_radius=robot_radius,
                half_extent_x=half_x,
                half_extent_y=half_y,
                speed=horizontal,
            )
            vz = vertical_velocity(self.position, list(self.pursuers.values()), vertical_limit)
            return SetpointENU(vx, vy, vz, yaw_rate((vx, vy), self.yaw))

        def _on_timer(self) -> None:
            snap = VehicleSnapshot(
                armed=self.armed,
                nav_state_offboard=self.offboard,
                height_enu_m=self.position[2],
                odom_ok=self.odom_ok,
                now_s=time.time(),
            )
            policy = (
                self._command()
                if self.fsm.phase == OffboardPhase.RUN_POLICY and not self.episode_over
                else None
            )
            out = self.fsm.step(snap, policy_sp=policy)
            for cmd in out.commands:
                self._publish_cmd(cmd.command, cmd.param1, cmd.param2)
            if out.engage_offboard_stream:
                mode = OffboardControlMode()
                mode.timestamp = int(self.get_clock().now().nanoseconds / 1000)
                mode.velocity = True
                self.pub_mode.publish(mode)
                sp = policy if out.allow_policy and policy is not None else out.setpoint
                ned = enu_velocity_to_ned(sp.vx, sp.vy, sp.vz)
                traj = TrajectorySetpoint()
                traj.timestamp = mode.timestamp
                traj.velocity = [ned[0], ned[1], ned[2]]
                traj.yawspeed = enu_yaw_rate_to_ned(sp.yaw_rate)
                traj.position = [float("nan"), float("nan"), float("nan")]
                self.pub_sp.publish(traj)
            if self.fsm.phase == OffboardPhase.FAULT:
                reason = self.fsm.fault_reason
                self.get_logger().error(f"evader FAULT: {reason}", throttle_duration_sec=2.0)
                # SITL multi-vehicle: retry arm/offboard instead of dying forever.
                now_s = time.time()
                if ("arm" in reason or "offboard" in reason) and now_s - self._last_arm_retry_s > 4.0:
                    self._last_arm_retry_s = now_s
                    self.get_logger().warn("retrying Offboard/arm after FAULT")
                    self.fsm.request_start()
            elif int(time.time()) % 2 == 0:
                self.get_logger().info(
                    f"phase={self.fsm.phase.name} world=({self.position[0]:.1f},{self.position[1]:.1f},{self.position[2]:.1f}) "
                    f"pursuers={len(self.pursuers)}",
                    throttle_duration_sec=2.0,
                )

    rclpy.init()
    node = EvaderOffboard()
    try:
        rclpy.spin(node)
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, default=None)
    parser.add_argument("--level", choices=tuple(LEVEL_SPEED), default="medium")
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--ns", default="px4_0")
    parser.add_argument("--auto-start", action="store_true")
    args = parser.parse_args()
    if not args.auto_start:
        raise SystemExit("pass --auto-start to arm the evader and fly goal_avoid")
    layout = args.layout if args.layout is not None else Path(__file__).resolve().parent / "gazebo" / "sage_cylinders.json"
    run(layout, level=args.level, rate_hz=args.rate_hz, namespace=args.ns.strip("/"))


if __name__ == "__main__":
    main()
