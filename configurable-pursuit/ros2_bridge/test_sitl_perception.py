"""Unit tests for per-ego obstacle slots + MID-360 SITL proxy."""

from __future__ import annotations

import unittest

from ros2_bridge.sitl_perception import SitlMid360Track, obstacle_slots_for_ego, pack_cylinder_world, unpack_cylinder_world


class SitlPerceptionTests(unittest.TestCase):
    def test_obstacle_slots_differ_by_ego(self) -> None:
        cylinders = [(0.0, 0.0, 0.5, 0.0), (5.0, 0.0, 0.5, 0.0), (-5.0, 0.0, 0.5, 0.0)]
        near_origin = obstacle_slots_for_ego((0.1, 0.0, 5.0), cylinders, max_slots=1)
        near_east = obstacle_slots_for_ego((4.9, 0.0, 5.0), cylinders, max_slots=1)
        self.assertEqual(len(near_origin), 1)
        self.assertEqual(len(near_east), 1)
        # Different nearest centers → different relative vectors.
        self.assertNotAlmostEqual(
            float(near_origin[0].relative_xy[0]),
            float(near_east[0].relative_xy[0]),
            places=2,
        )

    def test_cylinder_world_roundtrip(self) -> None:
        cyl = [(1.0, 2.0, 0.3, 0.0), (-1.0, 4.0, 0.4, 1.0)]
        self.assertEqual(unpack_cylinder_world(pack_cylinder_world(cyl)), cyl)

    def test_mid360_track_needs_visibility(self) -> None:
        track = SitlMid360Track(rng_seed=0)
        # Target behind max range → stay invalid.
        out, slots = track.update(
            0.1,
            origin=(0.0, 0.0, 5.0),
            yaw=0.0,
            target_truth=(0.0, 40.0, 5.0),
            cylinders=[(2.0, 2.0, 0.4, 0.0)],
        )
        self.assertFalse(bool(out.valid.item()))
        self.assertGreaterEqual(len(slots), 0)
        # Close target in FOV → eventually detect (open with high probability over scans).
        track2 = SitlMid360Track(rng_seed=1)
        detected = False
        for _ in range(30):
            out, _slots = track2.update(
                0.1,
                origin=(0.0, 0.0, 5.0),
                yaw=0.0,
                target_truth=(3.0, 0.0, 5.0),
                cylinders=[],
            )
            if bool(out.valid.item()):
                detected = True
                break
        self.assertTrue(detected)


if __name__ == "__main__":
    unittest.main()
