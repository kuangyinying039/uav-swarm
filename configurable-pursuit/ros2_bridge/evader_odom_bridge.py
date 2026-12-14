"""Publish /sage/target_track from a real PX4 SITL evader namespace (default px4_0).

Turns the 4th x500 into the chase target for multi_policy_offboard_node.

  python -m ros2_bridge.evader_odom_bridge --ns px4_0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ros2_bridge.frames import ned_odometry_to_enu_pose, ned_velocity_to_enu
from ros2_bridge.world_frame import load_layout, spawn_xy, to_world


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns", default="px4_0", help="evader DDS namespace without slash")
    parser.add_argument("--layout", type=Path, default=None)
    parser.add_argument("--height-fallback-m", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    layout = load_layout(args.layout)
    origin = spawn_xy(layout).get(args.ns.strip("/"), (0.0, -11.0))
    height = args.height_fallback_m if args.height_fallback_m is not None else float(layout["agents"]["evader"]["spawn_enu"][2])

    if args.dry_run:
        print({"ns": args.ns, "topic_odom": f"/{args.ns}/fmu/out/vehicle_odometry"})
        return

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from px4_msgs.msg import VehicleOdometry  # type: ignore
    from std_msgs.msg import Float32MultiArray

    qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    class EvaderBridge(Node):
        def __init__(self) -> None:
            super().__init__("sage_evader_odom_bridge")
            self._origin = origin
            self._xyz = [origin[0], origin[1], height]
            self._vel = [0.0, 0.0, 0.0]
            self._ok = False
            self.pub = self.create_publisher(Float32MultiArray, "/sage/target_track", 10)
            self.create_subscription(
                VehicleOdometry,
                f"/{args.ns.strip('/')}/fmu/out/vehicle_odometry",
                self._on_odom,
                qos,
            )
            self.create_timer(0.05, self._tick)
            self.get_logger().info(f"bridging /{args.ns}/fmu/out/vehicle_odometry → /sage/target_track")

        def _on_odom(self, msg: VehicleOdometry) -> None:
            pos = ned_odometry_to_enu_pose(float(msg.position[0]), float(msg.position[1]), float(msg.position[2]))
            vel = ned_velocity_to_enu(float(msg.velocity[0]), float(msg.velocity[1]), float(msg.velocity[2]))
            world = to_world((float(pos[0]), float(pos[1]), float(pos[2])), self._origin)
            self._xyz = [world[0], world[1], world[2]]
            self._vel = [float(vel[0]), float(vel[1]), float(vel[2])]
            self._ok = True

        def _tick(self) -> None:
            msg = Float32MultiArray()
            valid = 1.0 if self._ok else 0.0
            msg.data = [
                self._xyz[0],
                self._xyz[1],
                self._xyz[2],
                self._vel[0],
                self._vel[1],
                self._vel[2],
                valid,
                *([0.0] * 15),
            ]
            self.pub.publish(msg)

    rclpy.init()
    node = EvaderBridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
