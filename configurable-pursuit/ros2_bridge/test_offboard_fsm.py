"""Unit tests for Offboard FSM + fake target (no ROS / PX4 required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ros2_bridge.fake_target_node import EgoENU, FakeSceneConfig, obstacle_slots_array, run_dry_run, target_track_array
from ros2_bridge.offboard_fsm import (
    FsmConfig,
    OffboardFSM,
    OffboardPhase,
    VehicleSnapshot,
    simulate_sitl_handshake,
)


class OffboardFsmTests(unittest.TestCase):
    def test_handshake_reaches_run_policy(self):
        rows = simulate_sitl_handshake(takeoff_height_m=2.0)
        self.assertEqual(rows[-1]["phase"], "RUN_POLICY")
        self.assertTrue(any(r["phase"] == "TAKEOFF" for r in rows))
        self.assertTrue(any(r["n_cmd"] > 0 for r in rows))

    def test_prestream_ticks(self):
        cfg = FsmConfig(rate_hz=50.0, prestream_seconds=1.0)
        fsm = OffboardFSM(cfg)
        fsm.request_start()
        for i in range(49):
            out = fsm.step(VehicleSnapshot(odom_ok=True, now_s=i / 50.0))
            self.assertEqual(fsm.phase, OffboardPhase.PRESTREAM)
        out = fsm.step(VehicleSnapshot(odom_ok=True, now_s=1.0))
        self.assertIn(fsm.phase, (OffboardPhase.PRESTREAM, OffboardPhase.REQUEST_OFFBOARD, OffboardPhase.WAIT_OFFBOARD))

    def test_abort_to_fault(self):
        fsm = OffboardFSM()
        fsm.request_start()
        fsm.request_abort("test")
        out = fsm.step(VehicleSnapshot(now_s=0.1))
        self.assertEqual(out.phase, OffboardPhase.FAULT)
        self.assertEqual(out.setpoint.vx, 0.0)

    def test_odom_required_before_arm(self):
        cfg = FsmConfig(prestream_seconds=0.02, rate_hz=50.0, require_odom_before_arm=True)
        fsm = OffboardFSM(cfg)
        fsm.request_start()
        # burn prestream
        for i in range(5):
            fsm.step(VehicleSnapshot(odom_ok=False, nav_state_offboard=True, now_s=i * 0.02))
        # force into REQUEST_ARM-like path
        fsm.phase = OffboardPhase.REQUEST_ARM
        out = fsm.step(VehicleSnapshot(odom_ok=False, nav_state_offboard=True, now_s=1.0))
        self.assertEqual(fsm.phase, OffboardPhase.FAULT)


class FakeTargetTests(unittest.TestCase):
    def test_hover_ahead_layout(self):
        cfg = FakeSceneConfig(mode="hover_ahead", ahead_m=5.0, height_m=2.0)
        data = target_track_array(cfg, EgoENU(yaw=0.0), 0.0)
        self.assertEqual(len(data), 22)
        self.assertAlmostEqual(data[0], 5.0)
        self.assertAlmostEqual(data[2], 2.0)
        self.assertEqual(data[6], 1.0)

    def test_obstacle_relative(self):
        cfg = FakeSceneConfig(obstacle_world_xyr=(2.0, 0.0, 0.5))
        slots = obstacle_slots_array(cfg, EgoENU(x=0.0, y=0.0))
        self.assertEqual(len(slots), 5)
        self.assertAlmostEqual(slots[0], -2.0)  # ego - center

    def test_dry_run_rows(self):
        rows = run_dry_run(FakeSceneConfig(), seconds=0.5, rate_hz=10.0)
        self.assertEqual(len(rows), 5)


if __name__ == "__main__":
    unittest.main()
