import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from parallel.env.perception_protocol import (
    OBS_DIM,
    ObstacleSlot,
    TargetTrack,
    build_single_agent_obs_from_ego,
    observation_layout,
)
from parallel.env.safety_config import load_safety_params
from parallel.env.safety_types import STATUS_FEASIBLE, SafetyResult
from parallel.env.velocity_shield import (
    apply_shield_command,
    geometry_from_tracks,
    shield_velocity_from_geometry,
)


class SafetyContractTests(unittest.TestCase):
    def test_safety_result_reports_intervention_and_finite_diagnostics(self):
        nominal = torch.tensor([[1.0, 0.0, 0.0]])
        executed = torch.tensor([[0.5, 0.0, 0.0]])
        result = SafetyResult(
            nominal=nominal,
            executed=executed,
            status=torch.tensor([STATUS_FEASIBLE], dtype=torch.int64),
            min_static_clearance=torch.tensor([0.2]),
            min_dynamic_clearance=torch.tensor([0.3]),
            unresolved=torch.tensor([False]),
        )
        self.assertEqual(result.intervention_norm.shape, (1,))
        self.assertTrue(math.isclose(float(result.intervention_norm[0]), 0.5))
        self.assertTrue(bool(torch.isfinite(result.intervention_norm).all()))
        self.assertEqual(result.is_feasible.tolist(), [True])

    def test_unresolved_result_is_not_reported_feasible(self):
        value = torch.zeros(1, 3)
        result = SafetyResult(
            nominal=value,
            executed=value,
            status=torch.tensor([3], dtype=torch.int64),
            min_static_clearance=torch.tensor([-0.1]),
            min_dynamic_clearance=torch.tensor([0.2]),
            unresolved=torch.tensor([True]),
        )
        self.assertEqual(result.is_feasible.tolist(), [False])

    def test_safety_json_protocol_320_decisions(self):
        params = load_safety_params()
        self.assertEqual(params.max_decision_steps, 320)
        self.assertEqual(params.max_episode_steps, 3200)
        self.assertAlmostEqual(params.decision_dt, 0.2)
        self.assertAlmostEqual(params.brake_accel, 2.5)

    def test_shield_reduces_inward_speed_near_cylinder(self):
        params = load_safety_params()
        # Ego at origin flying +x into a cylinder centered at (1.0, 0) with r=0.5 → gap≈0.2
        points = torch.tensor([[[0.0, 0.0, 5.0]]])
        velocity = torch.tensor([[[1.48, 0.0, 0.0]]])
        geom = geometry_from_tracks(
            cylinder_xy=torch.tensor([[[1.0, 0.0]]]),
            cylinder_radius=torch.tensor([[0.5]]),
            cylinder_valid=torch.tensor([[True]]),
            params=params,
        )
        # Expand to [N,P,K]
        executed = shield_velocity_from_geometry(
            velocity, points, geom, peers=False, params=params,
        )
        self.assertEqual(tuple(executed.shape), (1, 1, 3))
        self.assertLess(float(executed[0, 0, 0]), float(velocity[0, 0, 0]))
        speed = torch.linalg.vector_norm(executed[..., :2], dim=-1)
        self.assertLessEqual(float(speed.max()), params.pursuer_horizontal + 1e-5)

    def test_apply_shield_keeps_yaw_and_clips(self):
        params = load_safety_params()
        cmd = torch.tensor([[[2.0, 0.0, 0.0, 0.5]]])
        points = torch.zeros(1, 1, 3)
        points[..., 2] = 5.0
        geom = geometry_from_tracks(
            cylinder_xy=torch.zeros(1, 0, 2),
            cylinder_radius=torch.zeros(1, 0),
            params=params,
        )
        result = apply_shield_command(cmd, points, geom, peers=False, params=params)
        self.assertAlmostEqual(float(result.executed[0, 0, 3]), 0.5)
        horiz = torch.linalg.vector_norm(result.executed[0, 0, :2])
        self.assertLessEqual(float(horiz), params.pursuer_horizontal + 1e-5)

    def test_single_agent_obs_dim_and_invalid_peers(self):
        layout = observation_layout()
        self.assertEqual(layout["obs_dim"], OBS_DIM)
        self.assertEqual(layout["max_decision_steps"], 320)
        ego = torch.tensor([0.0, 0.0, 5.0])
        track = TargetTrack(
            position_xyz=torch.tensor([2.0, 0.0, 5.0]),
            velocity_xyz=torch.zeros(3),
            valid=torch.tensor(True),
            forecast_15=torch.zeros(15),
        )
        slots = [
            ObstacleSlot(
                relative_xy=torch.tensor([1.0, 0.0]),
                gap_m=0.4,
                radius_m=0.5,
                dynamic=0.0,
                valid=True,
            )
        ]
        obs = build_single_agent_obs_from_ego(
            ego_xyz=ego,
            velocity_xyz=torch.tensor([0.5, 0.0, 0.0]),
            yaw_rad=torch.tensor(0.0),
            alive=torch.tensor(1.0),
            world_track=track,
            obstacle_slots=slots,
            role_index=0,
        )
        self.assertEqual(tuple(obs.shape), (1, OBS_DIM))
        # peer block lives after self+target = 10+22 = 32; two peers * 7 = 14 zeros
        peer = obs[0, 32:46]
        self.assertTrue(bool((peer == 0).all()))

    def test_peer_slots_pack_nearest_alive(self):
        from parallel.env.perception_protocol import PeerSlot, pack_peer_slots

        peers = [
            PeerSlot(
                relative_xyz=torch.tensor([10.0, 0.0, 0.0]),
                velocity_xyz=torch.tensor([0.5, 0.0, 0.0]),
                alive=True,
            ),
            PeerSlot(
                relative_xyz=torch.tensor([2.0, 0.0, 0.0]),
                velocity_xyz=torch.tensor([0.0, 0.3, 0.0]),
                alive=True,
            ),
        ]
        block = pack_peer_slots(peers, batch=1, device=torch.device("cpu"), dtype=torch.float32)
        self.assertEqual(tuple(block.shape), (1, 14))
        # nearest peer (2 m east) first; POS_SCALE x=20 → 2/20=0.1
        self.assertTrue(math.isclose(float(block[0, 0]), 0.1, rel_tol=1e-5))
        self.assertTrue(math.isclose(float(block[0, 6]), 1.0))


if __name__ == "__main__":
    unittest.main()
