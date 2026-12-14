"""Publish fake ENU target track + optional obstacle slots for SITL / bench.

Without ROS:

    python -m ros2_bridge.fake_target_node --dry-run

With ROS 2:

    python -m ros2_bridge.fake_target_node \\
        --mode hover_ahead --ahead-m 5 --height-m 2 --rate-hz 20
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@dataclass
class FakeSceneConfig:
    mode: str = "hover_ahead"  # hover_ahead | orbit | static_world
    ahead_m: float = 5.0
    height_m: float = 2.0
    orbit_radius_m: float = 4.0
    orbit_period_s: float = 20.0
    target_speed_m_s: float = 0.0
    valid: bool = True
    # World-frame static target when mode=static_world
    world_xyz: tuple[float, float, float] = (5.0, 0.0, 2.0)
    # Optional single obstacle in world ENU (center x,y,z,radius); relative filled if ego known
    obstacle_world_xyr: tuple[float, float, float] | None = None  # x, y, radius


@dataclass
class EgoENU:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0


def target_track_array(cfg: FakeSceneConfig, ego: EgoENU, now_s: float) -> list[float]:
    """Float32MultiArray data: x y z vx vy vz valid [forecast×15 zeros]."""
    if cfg.mode == "static_world":
        x, y, z = cfg.world_xyz
        vx = vy = vz = 0.0
    elif cfg.mode == "orbit":
        omega = 2.0 * math.pi / max(cfg.orbit_period_s, 1e-3)
        x = ego.x + cfg.orbit_radius_m * math.cos(omega * now_s)
        y = ego.y + cfg.orbit_radius_m * math.sin(omega * now_s)
        z = cfg.height_m
        vx = -cfg.orbit_radius_m * omega * math.sin(omega * now_s)
        vy = cfg.orbit_radius_m * omega * math.cos(omega * now_s)
        vz = 0.0
    else:  # hover_ahead in body-forward (yaw) direction
        x = ego.x + cfg.ahead_m * math.cos(ego.yaw)
        y = ego.y + cfg.ahead_m * math.sin(ego.yaw)
        z = cfg.height_m
        vx = cfg.target_speed_m_s * math.cos(ego.yaw)
        vy = cfg.target_speed_m_s * math.sin(ego.yaw)
        vz = 0.0
    valid = 1.0 if cfg.valid else 0.0
    forecast = [0.0] * 15
    return [x, y, z, vx, vy, vz, valid, *forecast]


def obstacle_slots_array(cfg: FakeSceneConfig, ego: EgoENU) -> list[float]:
    """Groups of 5: rel_x rel_y gap radius dynamic (rel = ego - center)."""
    if cfg.obstacle_world_xyr is None:
        return []
    cx, cy, radius = cfg.obstacle_world_xyr
    rel_x = ego.x - cx
    rel_y = ego.y - cy
    gap = math.hypot(rel_x, rel_y) - radius - 0.3
    return [rel_x, rel_y, gap, radius, 0.0]


def run_dry_run(cfg: FakeSceneConfig, seconds: float, rate_hz: float) -> list[dict]:
    ego = EgoENU(z=cfg.height_m)
    rows = []
    dt = 1.0 / rate_hz
    t = 0.0
    while t < seconds:
        track = target_track_array(cfg, ego, t)
        slots = obstacle_slots_array(cfg, ego)
        rows.append({"t": t, "track": track[:7], "obstacles": slots})
        t += dt
    return rows


def run_ros(cfg: FakeSceneConfig, rate_hz: float) -> None:
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Float32MultiArray
    except ImportError as exc:
        raise SystemExit("rclpy required unless --dry-run") from exc

    try:
        from px4_msgs.msg import VehicleOdometry  # type: ignore
    except ImportError:
        VehicleOdometry = None  # type: ignore

    from ros2_bridge.frames import ned_odometry_to_enu_pose

    # Match PX4 uxrce_dds BEST_EFFORT + TRANSIENT_LOCAL; default depth-10
    # RELIABLE subscriptions are incompatible and receive nothing.
    px4_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    class FakeTargetNode(Node):
        def __init__(self):
            super().__init__("sage_fake_target")
            self.cfg = cfg
            self.ego = EgoENU(z=cfg.height_m)
            self.pub_track = self.create_publisher(Float32MultiArray, "/sage/target_track", 10)
            self.pub_obs = self.create_publisher(Float32MultiArray, "/sage/obstacle_slots", 10)
            if VehicleOdometry is not None:
                self.create_subscription(
                    VehicleOdometry, "/fmu/out/vehicle_odometry", self._on_odom, px4_qos
                )
            self.create_timer(1.0 / rate_hz, self._on_timer)
            self.get_logger().info(
                f"fake target mode={cfg.mode} ahead={cfg.ahead_m} h={cfg.height_m} "
                f"obstacle={cfg.obstacle_world_xyr}"
            )

        def _on_odom(self, msg) -> None:
            pos = ned_odometry_to_enu_pose(float(msg.position[0]), float(msg.position[1]), float(msg.position[2]))
            self.ego.x, self.ego.y, self.ego.z = float(pos[0]), float(pos[1]), float(pos[2])

        def _on_timer(self) -> None:
            now = time.time()
            track = Float32MultiArray()
            track.data = target_track_array(self.cfg, self.ego, now)
            self.pub_track.publish(track)
            slots = Float32MultiArray()
            slots.data = obstacle_slots_array(self.cfg, self.ego)
            self.pub_obs.publish(slots)

    rclpy.init()
    node = FakeTargetNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-seconds", type=float, default=2.0)
    parser.add_argument("--mode", choices=("hover_ahead", "orbit", "static_world"), default="hover_ahead")
    parser.add_argument("--ahead-m", type=float, default=5.0)
    parser.add_argument("--height-m", type=float, default=2.0)
    parser.add_argument("--orbit-radius-m", type=float, default=4.0)
    parser.add_argument("--orbit-period-s", type=float, default=20.0)
    parser.add_argument("--world-xyz", nargs=3, type=float, default=(5.0, 0.0, 2.0))
    parser.add_argument("--obstacle-xyr", nargs=3, type=float, default=None, help="world ENU center_x center_y radius")
    parser.add_argument("--invalid", action="store_true", help="publish valid=0")
    parser.add_argument("--rate-hz", type=float, default=20.0)
    args = parser.parse_args()
    cfg = FakeSceneConfig(
        mode=args.mode,
        ahead_m=args.ahead_m,
        height_m=args.height_m,
        orbit_radius_m=args.orbit_radius_m,
        orbit_period_s=args.orbit_period_s,
        world_xyz=tuple(args.world_xyz),  # type: ignore[arg-type]
        obstacle_world_xyr=tuple(args.obstacle_xyr) if args.obstacle_xyr else None,  # type: ignore[arg-type]
        valid=not args.invalid,
    )
    if args.dry_run:
        rows = run_dry_run(cfg, args.dry_run_seconds, args.rate_hz)
        print(json.dumps({"n": len(rows), "first": rows[0], "last": rows[-1]}, indent=2))
        return
    run_ros(cfg, args.rate_hz)


if __name__ == "__main__":
    main()
