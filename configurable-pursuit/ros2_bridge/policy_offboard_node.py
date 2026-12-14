"""ROS2 Offboard node: FSM (prestream→offboard→arm→takeoff→policy) + SAGE shield.

Without ROS (CI / workstation):

    python -m ros2_bridge.policy_offboard_node --dry-run
    python -m ros2_bridge.policy_offboard_node --dry-run-fsm

With ROS 2 + px4_msgs:

    python -m ros2_bridge.policy_offboard_node \\
        --torchscript .../policy_mean_command.ts --auto-start

Topics:
  pub  /fmu/in/offboard_control_mode
  pub  /fmu/in/trajectory_setpoint
  pub  /fmu/in/vehicle_command
  pub  /sage/offboard_diag          (Float32MultiArray debug)
  sub  /fmu/out/vehicle_odometry
  sub  /fmu/out/vehicle_status_v5   (also unversioned vehicle_status)
  sub  /sage/target_track
  sub  /sage/obstacle_slots
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from parallel.env.perception_protocol import ObstacleSlot, TargetTrack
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
from ros2_bridge.policy_loop import EgoState, PerceptionSnapshot, SingleUAVPolicyLoop, dry_run_demo


def run_dry_run_policy(steps: int) -> None:
    rows = dry_run_demo(steps=steps)
    summary = [
        {
            "tick": r["tick"],
            "decision_index": r["decision_index"],
            "hold_tick": r["hold_tick"],
            "ned_vx": r["ned"]["vx"],
            "failsafe": r["failsafe"],
        }
        for r in rows
    ]
    print(json.dumps(summary, indent=2))


def run_dry_run_fsm() -> None:
    rows = simulate_sitl_handshake()
    print(json.dumps({"n": len(rows), "final_phase": rows[-1]["phase"], "rows_tail": rows[-8:]}, indent=2))
    if rows[-1]["phase"] != "RUN_POLICY":
        raise SystemExit(f"FSM failed to reach RUN_POLICY: {rows[-1]}")


def _enu_to_ned_sp(sp: SetpointENU) -> tuple[list[float], float]:
    ned = enu_velocity_to_ned(sp.vx, sp.vy, sp.vz)
    return [ned[0], ned[1], ned[2]], enu_yaw_rate_to_ned(sp.yaw_rate)


def run_ros_node(
    checkpoint: Path,
    torchscript: Path | None,
    rate_hz: float,
    *,
    auto_start: bool,
    takeoff_height_m: float,
    enable_policy: bool,
) -> None:
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    except ImportError as exc:
        raise SystemExit(
            "rclpy not installed. Use --dry-run / --dry-run-fsm, or install ROS 2 + px4_msgs."
        ) from exc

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

    class PolicyOffboardNode(Node):
        def __init__(self):
            super().__init__("sage_policy_offboard")
            self.rate_hz = rate_hz
            self.enable_policy = enable_policy
            self.fsm = OffboardFSM(
                FsmConfig(rate_hz=rate_hz, takeoff_height_m=takeoff_height_m),
            )
            self.loop = None
            if enable_policy:
                self.loop = SingleUAVPolicyLoop(
                    checkpoint=checkpoint if checkpoint.is_file() else None,
                    torchscript=torchscript if torchscript and torchscript.is_file() else None,
                )
            self._ego = EgoState(
                xyz_enu=torch.tensor([0.0, 0.0, 0.0]),
                vel_enu=torch.zeros(3),
                yaw_rad=0.0,
            )
            self._perception: PerceptionSnapshot | None = None
            self._odom_ok = False
            self._armed = False
            self._offboard = False
            self._last_policy_failsafe = ""

            self.pub_mode = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
            self.pub_sp = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)
            # PX4 1.18 appends _vN when MESSAGE_VERSION > 0. This tree publishes
            # vehicle_command_v1 and vehicle_status_v5; unversioned names stay for older SITL.
            self.pub_cmd = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)
            self.pub_cmd_v1 = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command_v1", qos)
            self.pub_diag = self.create_publisher(Float32MultiArray, "/sage/offboard_diag", 10)

            self.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self._on_odom, qos)
            self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status", self._on_status, qos)
            self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status_v5", self._on_status, qos)
            self.create_subscription(Float32MultiArray, "/sage/target_track", self._on_target, 10)
            self.create_subscription(Float32MultiArray, "/sage/obstacle_slots", self._on_obstacles, 10)

            self.create_timer(1.0 / rate_hz, self._on_timer)
            if auto_start:
                self.fsm.request_start()
                self.get_logger().info("auto-start: PRESTREAM→OFFBOARD→ARM→TAKEOFF→POLICY")
            self.get_logger().info(
                f"FSM+Offboard ready rate={rate_hz}Hz takeoff={takeoff_height_m}m policy={enable_policy}"
            )

        def _on_odom(self, msg: VehicleOdometry) -> None:
            pos = ned_odometry_to_enu_pose(float(msg.position[0]), float(msg.position[1]), float(msg.position[2]))
            vel = ned_velocity_to_enu(float(msg.velocity[0]), float(msg.velocity[1]), float(msg.velocity[2]))
            self._ego.xyz_enu = torch.tensor(pos, dtype=torch.float32)
            self._ego.vel_enu = torch.tensor(vel, dtype=torch.float32)
            self._odom_ok = True

        def _on_status(self, msg: VehicleStatus) -> None:
            self._armed = int(msg.arming_state) == ARMING_STATE_ARMED
            self._offboard = int(msg.nav_state) == NAVIGATION_STATE_OFFBOARD

        def _on_target(self, msg: Float32MultiArray) -> None:
            data = list(msg.data)
            if len(data) < 7:
                return
            forecast = torch.zeros(15)
            if len(data) >= 22:
                forecast = torch.tensor(data[7:22], dtype=torch.float32)
            track = TargetTrack(
                position_xyz=torch.tensor(data[0:3], dtype=torch.float32),
                velocity_xyz=torch.tensor(data[3:6], dtype=torch.float32),
                valid=torch.tensor(bool(data[6] > 0.5)),
                forecast_15=forecast,
            )
            obstacles = [] if self._perception is None else self._perception.obstacles
            self._perception = PerceptionSnapshot(track=track, obstacles=obstacles, stamp_s=time.time())

        def _on_obstacles(self, msg: Float32MultiArray) -> None:
            data = list(msg.data)
            slots = []
            for i in range(0, len(data) - 4, 5):
                slots.append(
                    ObstacleSlot(
                        relative_xy=torch.tensor([data[i], data[i + 1]], dtype=torch.float32),
                        gap_m=float(data[i + 2]),
                        radius_m=float(data[i + 3]),
                        dynamic=float(data[i + 4]),
                        valid=float(data[i + 3]) > 0.0,
                    )
                )
            track = (
                self._perception.track
                if self._perception is not None
                else TargetTrack(
                    position_xyz=torch.zeros(3),
                    velocity_xyz=torch.zeros(3),
                    valid=torch.tensor(False),
                )
            )
            self._perception = PerceptionSnapshot(track=track, obstacles=slots, stamp_s=time.time())

        def _publish_vehicle_command(self, command: int, p1=0.0, p2=0.0, p3=0.0, p4=0.0, p5=0.0, p6=0.0, p7=0.0) -> None:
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
            msg.target_system = 1
            msg.target_component = 1
            msg.source_system = 1
            msg.source_component = 1
            msg.from_external = True
            self.pub_cmd.publish(msg)
            self.pub_cmd_v1.publish(msg)

        def _on_timer(self) -> None:
            now = time.time()
            height = float(self._ego.xyz_enu[2])
            snap = VehicleSnapshot(
                armed=self._armed,
                nav_state_offboard=self._offboard,
                height_enu_m=height,
                odom_ok=self._odom_ok,
                now_s=now,
            )

            policy_sp = SetpointENU()
            intervention = 0.0
            if (
                self.enable_policy
                and self.loop is not None
                and self.fsm.phase == OffboardPhase.RUN_POLICY
            ):
                out = self.loop.step(self._ego, self._perception, now_s=now, publish_ned=False)
                if out["failsafe"]:
                    self._last_policy_failsafe = out["failsafe_reason"]
                    policy_sp = SetpointENU()
                else:
                    self._last_policy_failsafe = ""
                    enu = out["enu"]
                    policy_sp = SetpointENU(enu["vx"], enu["vy"], enu["vz"], enu["yaw_rate"])
                if self.loop.diag.last_result is not None:
                    intervention = float(self.loop.diag.last_result.intervention_norm.reshape(-1)[0])

            fsm_out = self.fsm.step(snap, policy_sp=policy_sp if self.fsm.phase == OffboardPhase.RUN_POLICY else None)

            # If policy was not allowed, use FSM setpoint (takeoff/hold/land/prestream).
            sp = fsm_out.setpoint
            if fsm_out.allow_policy:
                sp = policy_sp

            for cmd in fsm_out.commands:
                self._publish_vehicle_command(
                    cmd.command, cmd.param1, cmd.param2, cmd.param3, cmd.param4, cmd.param5, cmd.param6, cmd.param7
                )

            if fsm_out.engage_offboard_stream:
                mode = OffboardControlMode()
                mode.timestamp = int(self.get_clock().now().nanoseconds / 1000)
                mode.position = False
                mode.velocity = True
                mode.acceleration = False
                mode.attitude = False
                mode.body_rate = False
                self.pub_mode.publish(mode)

                ned_v, yawspeed = _enu_to_ned_sp(sp)
                traj = TrajectorySetpoint()
                traj.timestamp = mode.timestamp
                traj.velocity = ned_v
                traj.yawspeed = yawspeed
                # NaN position → velocity control in PX4
                traj.position = [float("nan"), float("nan"), float("nan")]
                self.pub_sp.publish(traj)

            diag = Float32MultiArray()
            # phase_id, height, armed, offboard, intervention, failsafe_flag
            phase_id = float(list(OffboardPhase).index(self.fsm.phase))
            diag.data = [
                phase_id,
                height,
                1.0 if self._armed else 0.0,
                1.0 if self._offboard else 0.0,
                intervention,
                1.0 if self._last_policy_failsafe else 0.0,
                sp.vx,
                sp.vy,
                sp.vz,
            ]
            self.pub_diag.publish(diag)

            if self.fsm.phase == OffboardPhase.FAULT:
                self.get_logger().error(f"FAULT: {self.fsm.fault_reason}", throttle_duration_sec=1.0)
            elif self._last_policy_failsafe:
                self.get_logger().warn(f"policy failsafe: {self._last_policy_failsafe}", throttle_duration_sec=1.0)

    rclpy.init()
    node = PolicyOffboardNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="policy hold-loop smoke test")
    parser.add_argument("--dry-run-fsm", action="store_true", help="FSM handshake smoke test (no ROS)")
    parser.add_argument("--dry-run-steps", type=int, default=25)
    from ros2_bridge.paths import default_checkpoint, default_torchscript

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_checkpoint(),
    )
    parser.add_argument(
        "--torchscript",
        type=Path,
        default=default_torchscript(),
    )
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--auto-start", action="store_true", help="automatically start PRESTREAM→ARM sequence")
    parser.add_argument("--takeoff-height-m", type=float, default=2.0)
    parser.add_argument(
        "--no-policy",
        action="store_true",
        help="FSM only (takeoff/hold); useful first SITL bring-up without Actor",
    )
    args = parser.parse_args()
    if args.dry_run_fsm:
        run_dry_run_fsm()
        return
    if args.dry_run:
        run_dry_run_policy(args.dry_run_steps)
        return
    run_ros_node(
        args.checkpoint,
        args.torchscript,
        args.rate_hz,
        auto_start=args.auto_start,
        takeoff_height_m=args.takeoff_height_m,
        enable_policy=not args.no_policy,
    )


if __name__ == "__main__":
    main()
