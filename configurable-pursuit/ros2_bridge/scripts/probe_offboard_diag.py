#!/usr/bin/env python3
"""Sample /sage/offboard_diag (+ optional target) for ~N seconds; write /tmp CSV.

Run as the same user that started the Offboard node (kyy):

  source ~/.bashrc && source ~/sage-venv/bin/activate
  cd /srv/data/projects/kyy/xieton/repro/configurable-pursuit
  export PYTHONPATH="$PWD:${PYTHONPATH:-}"
  python ros2_bridge/scripts/probe_offboard_diag.py --seconds 10
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--out", type=Path, default=Path("/tmp/sage_offboard_probe.csv"))
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Float32MultiArray

    qos = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=20,
    )

    rows: list[list[float]] = []
    targets: list[list[float]] = []

    class Probe(Node):
        def __init__(self) -> None:
            super().__init__("sage_offboard_probe")
            self.create_subscription(Float32MultiArray, "/sage/offboard_diag", self._on_diag, qos)
            self.create_subscription(Float32MultiArray, "/sage/target_track", self._on_tgt, qos)

        def _on_diag(self, msg: Float32MultiArray) -> None:
            d = [float(x) for x in msg.data]
            rows.append([time.time(), *d])

        def _on_tgt(self, msg: Float32MultiArray) -> None:
            targets.append([time.time(), *[float(x) for x in msg.data[:7]]])

    rclpy.init()
    node = Probe()
    t0 = time.time()
    while time.time() - t0 < args.seconds:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    rclpy.shutdown()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "t",
                "phase",
                "height",
                "armed",
                "offboard",
                "intervention",
                "failsafe",
                "vx_enu",
                "vy_enu",
                "vz_enu",
            ]
        )
        for r in rows:
            # pad if short
            pad = r + [0.0] * 10
            w.writerow(pad[:10])

    summary = Path("/tmp/sage_offboard_probe_summary.txt")
    vx = [r[7] for r in rows if len(r) > 7]
    vy = [r[8] for r in rows if len(r) > 8]
    fs = [r[6] for r in rows if len(r) > 6]
    h = [r[2] for r in rows if len(r) > 2]
    flips = 0
    for a, b in zip(vx, vx[1:]):
        if a * b < 0 and abs(a) + abs(b) > 0.05:
            flips += 1

    lines = [
        f"samples={len(rows)} seconds={args.seconds}",
        f"height min/max={min(h) if h else 'n/a'} / {max(h) if h else 'n/a'}",
        f"vx_enu min/max={min(vx) if vx else 'n/a'} / {max(vx) if vx else 'n/a'}",
        f"vy_enu min/max={min(vy) if vy else 'n/a'} / {max(vy) if vy else 'n/a'}",
        f"failsafe_fraction={sum(1 for x in fs if x > 0.5) / len(fs) if fs else 'n/a'}",
        f"vx_sign_flips={flips}",
        f"target_samples={len(targets)} last={targets[-1][1:8] if targets else None}",
        f"csv={args.out}",
    ]
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
