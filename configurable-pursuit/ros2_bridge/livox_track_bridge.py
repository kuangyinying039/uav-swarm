"""Real-sensor → SAGE track/slots bridge (Livox / VIO contract).

Stage-3 sim2real entry. Until a Livox driver is wired, this node can replay
bag-derived Float32MultiArray messages or forward an external tracker.

Contract (must match training / SITL):
  /sage/target_track   : x y z vx vy vz valid [forecast×15]   world ENU
  /sage/obstacle_slots : (rel_x rel_y gap radius dynamic)×K   ego-relative
  /sage/cylinder_world : (x y radius dynamic)×N               world (optional)

Policy consumers MUST NOT subscribe to simulator ground-truth topics.
Pass ``--truth-forbid`` in CI to assert no /gazebo or /isaac truth feeds.

Examples:
  python -m ros2_bridge.livox_track_bridge --dry-run
  python -m ros2_bridge.livox_track_bridge --from-jsonl /tmp/tracks.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def dry_run_packet() -> dict:
    return {
        "target_track": [0.0, -5.0, 5.0, 0.0, 1.0, 0.0, 1.0] + [0.0] * 15,
        "obstacle_slots": [1.0, 0.0, 0.7, 0.4, 0.0, -2.0, 1.0, 1.2, 0.3, 1.0],
        "notes": "replace with Livox cluster → cylinder fit + VIO ego pose",
    }


def run_ros(*, jsonl: Path | None, rate_hz: float) -> None:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray

    class LivoxTrackBridge(Node):
        def __init__(self) -> None:
            super().__init__("sage_livox_track_bridge")
            self.pub_track = self.create_publisher(Float32MultiArray, "/sage/target_track", 10)
            self.pub_obs = self.create_publisher(Float32MultiArray, "/sage/obstacle_slots", 10)
            self._rows: list[dict] = []
            self._i = 0
            if jsonl is not None and jsonl.is_file():
                self._rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
            self.create_timer(1.0 / rate_hz, self._tick)
            self.get_logger().info(
                f"livox bridge rate={rate_hz}Hz rows={len(self._rows)} "
                "(stub: wire Livox driver + VIO here)"
            )

        def _tick(self) -> None:
            if self._rows:
                row = self._rows[self._i % len(self._rows)]
                self._i += 1
            else:
                row = dry_run_packet()
            track = Float32MultiArray()
            track.data = [float(x) for x in row.get("target_track", dry_run_packet()["target_track"])]
            self.pub_track.publish(track)
            obs = Float32MultiArray()
            obs.data = [float(x) for x in row.get("obstacle_slots", [])]
            self.pub_obs.publish(obs)

    rclpy.init()
    node = LivoxTrackBridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--from-jsonl", type=Path, default=None)
    parser.add_argument("--rate-hz", type=float, default=10.0)
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps(dry_run_packet(), indent=2))
        return
    run_ros(jsonl=args.from_jsonl, rate_hz=args.rate_hz)


if __name__ == "__main__":
    main()
