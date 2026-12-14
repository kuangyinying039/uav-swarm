"""Publish SAGE scene tracks from sage_cylinders.json for SITL bring-up.

Publishes:
  /sage/target_track     — world ENU target (static or scripted)
  /sage/obstacle_slots   — up to 3 nearest cylinders as shield slots (publisher ego)
  /sage/cylinder_world   — all cylinders as world x y radius dynamic (for per-ego rebuild)
  /sage/peer_slots       — optional peer relative tracks (7 floats × N) for multi-UAV prep

Does not spawn Gazebo models; pair with gazebo/sage_cylinders.sdf for visuals
(16 static beige + 3 dynamic blue cylinders matching environment.json).

Examples:
  python -m ros2_bridge.scene_publisher_node --dry-run
  python -m ros2_bridge.scene_publisher_node --layout ros2_bridge/gazebo/sage_cylinders.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from ros2_bridge.frames import ned_odometry_to_enu_pose
from ros2_bridge.paths import repo_root
from ros2_bridge.world_frame import spawn_xy, to_world


@dataclass
class EgoENU:
    x: float = 0.0
    y: float = 0.0
    z: float = 2.0
    yaw: float = 0.0


def load_layout(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def cylinders_from_layout(
    layout: dict,
    *,
    now_s: float = 0.0,
) -> list[tuple[float, float, float, float]]:
    """Return (x, y, radius, dynamic_flag). Supports cylinder_arena + legacy shield_cylinders."""
    out: list[tuple[float, float, float, float]] = []
    for c in layout.get("static_cylinders", []):
        out.append((float(c["x"]), float(c["y"]), float(c["radius"]), 0.0))
    for c in layout.get("dynamic_cylinders", []):
        ax, ay = c.get("patrol_a", [c["x"], c["y"]])
        bx, by = c.get("patrol_b", [c["x"], c["y"]])
        speed = max(float(c.get("speed", 1.0)), 1e-3)
        span = math.hypot(float(bx) - float(ax), float(by) - float(ay))
        if span < 1e-3:
            x, y = float(c["x"]), float(c["y"])
        else:
            # ping-pong along patrol segment
            period = 2.0 * span / speed
            phase = (now_s % period) / period
            t = phase * 2.0 if phase < 0.5 else 2.0 - phase * 2.0
            x = _lerp(float(ax), float(bx), t)
            y = _lerp(float(ay), float(by), t)
        out.append((x, y, float(c["radius"]), 1.0))
    return out


def nearest_obstacle_slots(
    ego: EgoENU,
    cylinders: list[tuple[float, float, float, float]],
    *,
    max_slots: int = 3,
    body_radius: float = 0.3,
) -> list[float]:
    """Groups of 5: rel_x rel_y gap radius dynamic (rel = ego - center)."""
    ranked = []
    for cx, cy, radius, dyn in cylinders:
        rel_x = ego.x - cx
        rel_y = ego.y - cy
        gap = math.hypot(rel_x, rel_y) - radius - body_radius
        ranked.append((gap, [rel_x, rel_y, gap, radius, float(dyn)]))
    ranked.sort(key=lambda t: t[0])
    flat: list[float] = []
    for _, slot in ranked[:max_slots]:
        flat.extend(slot)
    return flat


def target_array(layout: dict, mode: str, now_s: float) -> list[float]:
    agents = layout["agents"]
    if mode == "goal":
        gx, gy = layout["goal_xy"]
        x, y, z = float(gx), float(gy), 2.0
        vx = vy = vz = 0.0
    elif mode == "evader_spawn":
        x, y, z = agents["evader"]["spawn_enu"]
        vx = vy = vz = 0.0
    else:  # orbit near goal
        gx, gy = layout["goal_xy"]
        r = 3.0
        omega = 2.0 * math.pi / 20.0
        x = float(gx) + r * math.cos(omega * now_s)
        y = float(gy) + r * math.sin(omega * now_s)
        z = 2.0
        vx = -r * omega * math.sin(omega * now_s)
        vy = r * omega * math.cos(omega * now_s)
        vz = 0.0
    return [x, y, z, vx, vy, vz, 1.0] + [0.0] * 15


def peer_slots_array(layout: dict, ego: EgoENU, self_id: int) -> list[float]:
    """7 floats per peer: rel_x rel_y rel_z vx vy vz valid.

    relative = peer_world - ego_world (matches hetero._peers / PeerSlot).
    """
    flat: list[float] = []
    for p in layout["agents"]["pursuers"]:
        if int(p["id"]) == self_id:
            continue
        sx, sy, sz = p["spawn_enu"]
        flat.extend([sx - ego.x, sy - ego.y, sz - ego.z, 0.0, 0.0, 0.0, 1.0])
    # pad / trim to 2 peers × 7 (MAPPO train slots)
    while len(flat) < 14:
        flat.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return flat[:14]


def run_dry_run(layout: dict, seconds: float = 1.0, rate_hz: float = 10.0) -> list[dict]:
    ego = EgoENU(*layout["agents"]["pursuers"][0]["spawn_enu"])
    rows = []
    t = 0.0
    dt = 1.0 / rate_hz
    while t < seconds:
        cyl = cylinders_from_layout(layout, now_s=t)
        rows.append(
            {
                "t": t,
                "n_cylinders": len(cyl),
                "track": target_array(layout, "evader_spawn", t)[:7],
                "obstacles": nearest_obstacle_slots(ego, cyl),
                "peers": peer_slots_array(layout, ego, 0),
            }
        )
        t += dt
    return rows


def run_ros(layout: Path, *, mode: str, self_id: int, rate_hz: float, publish_target: bool) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Float32MultiArray

    try:
        from px4_msgs.msg import VehicleOdometry  # type: ignore
    except ImportError:
        VehicleOdometry = None  # type: ignore

    data = load_layout(layout)
    spawn = data["agents"]["pursuers"][min(self_id, len(data["agents"]["pursuers"]) - 1)]["spawn_enu"]
    origin = spawn_xy(data)[f"px4_{min(self_id, len(data['agents']['pursuers']) - 1) + 1}"]
    n_cyl = len(cylinders_from_layout(data, now_s=0.0))
    px4_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    class ScenePublisher(Node):
        def __init__(self) -> None:
            super().__init__("sage_scene_publisher")
            self.ego = EgoENU(float(spawn[0]), float(spawn[1]), float(spawn[2]))
            self.pub_track = (
                self.create_publisher(Float32MultiArray, "/sage/target_track", 10) if publish_target else None
            )
            self.pub_obs = self.create_publisher(Float32MultiArray, "/sage/obstacle_slots", 10)
            self.pub_cyl = self.create_publisher(Float32MultiArray, "/sage/cylinder_world", 10)
            self.pub_peers = self.create_publisher(Float32MultiArray, "/sage/peer_slots", 10)
            self._origin = origin
            if VehicleOdometry is not None:
                ns = f"px4_{min(self_id, len(data['agents']['pursuers']) - 1) + 1}"
                self.create_subscription(VehicleOdometry, f"/{ns}/fmu/out/vehicle_odometry", self._on_odom, px4_qos)
            self.t0 = time.time()
            self.create_timer(1.0 / rate_hz, self._tick)
            self.get_logger().info(
                f"scene layout={layout} mode={mode} self_id={self_id} cylinders={n_cyl} publish_target={publish_target}"
            )

        def _on_odom(self, msg) -> None:
            pos = ned_odometry_to_enu_pose(float(msg.position[0]), float(msg.position[1]), float(msg.position[2]))
            world = to_world((float(pos[0]), float(pos[1]), float(pos[2])), self._origin)
            self.ego.x, self.ego.y, self.ego.z = world

        def _tick(self) -> None:
            now = time.time() - self.t0
            if self.pub_track is not None:
                track = Float32MultiArray()
                track.data = target_array(data, mode, now)
                self.pub_track.publish(track)
            cyl = cylinders_from_layout(data, now_s=now)
            obs = Float32MultiArray()
            obs.data = nearest_obstacle_slots(self.ego, cyl)
            self.pub_obs.publish(obs)
            world = Float32MultiArray()
            flat: list[float] = []
            for x, y, r, d in cyl:
                flat.extend([float(x), float(y), float(r), float(d)])
            world.data = flat
            self.pub_cyl.publish(world)
            peers = Float32MultiArray()
            peers.data = peer_slots_array(data, self.ego, self_id)
            self.pub_peers.publish(peers)

    rclpy.init()
    node = ScenePublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_layout = Path(__file__).resolve().parent / "gazebo" / "sage_cylinders.json"
    parser.add_argument("--layout", type=Path, default=default_layout)
    parser.add_argument("--mode", choices=("evader_spawn", "goal", "orbit_goal"), default="evader_spawn")
    parser.add_argument("--self-id", type=int, default=0)
    parser.add_argument("--rate-hz", type=float, default=20.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-seconds", type=float, default=1.0)
    parser.add_argument(
        "--no-target",
        action="store_true",
        help="Only publish obstacle/peer slots (use with evader_odom_bridge for target).",
    )
    args = parser.parse_args()
    fallback = repo_root() / "configurable-pursuit" / "ros2_bridge" / "gazebo" / "sage_cylinders.json"
    layout = args.layout if args.layout.is_file() else fallback
    data = load_layout(layout)
    if args.dry_run:
        rows = run_dry_run(data, seconds=args.dry_run_seconds, rate_hz=min(args.rate_hz, 10.0))
        print(json.dumps({"n": len(rows), "first": rows[0], "last": rows[-1]}, indent=2))
        return
    run_ros(layout, mode=args.mode, self_id=args.self_id, rate_hz=args.rate_hz, publish_target=not args.no_target)


if __name__ == "__main__":
    main()
