"""Dry-run tests for the Offboard policy hold loop (no ROS required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ros2_bridge.frames import enu_velocity_to_ned, ned_velocity_to_enu
from ros2_bridge.policy_loop import dry_run_demo


class PolicyLoopTests(unittest.TestCase):
    def test_enu_ned_roundtrip(self):
        n = enu_velocity_to_ned(1.0, 2.0, 3.0)
        e = ned_velocity_to_enu(*n)
        self.assertAlmostEqual(e[0], 1.0)
        self.assertAlmostEqual(e[1], 2.0)
        self.assertAlmostEqual(e[2], 3.0)

    def test_decision_hold_every_ten_ticks(self):
        rows = dry_run_demo(steps=25)
        self.assertEqual(rows[0]["decision_index"], 1)
        # ticks 1..9 should keep same decision_index until next decision
        self.assertEqual(rows[9]["decision_index"], 1)
        self.assertEqual(rows[10]["decision_index"], 2)
        self.assertFalse(rows[0]["failsafe"])


if __name__ == "__main__":
    unittest.main()
