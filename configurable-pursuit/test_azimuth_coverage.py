"""论文 ICCA 2026 式 (26)(27) 的方位覆盖奖励，以及 1.0 m 非接触达标。"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from parallel.env.radar5_contract import (
    CAPTURE_BONUS,
    CAPTURE_RADIUS,
    COLLISION_PENALTY,
    DISTANCE_COEF,
    DISTANCE_SCALE,
    FORMATION_COEF,
    GAMMA,
    TEAM_WEIGHT,
    TIME_PENALTY,
    decision_reward,
    dual_capture,
    formation_reward,
    max_azimuth_gap,
    pursuer_azimuth,
    pursuer_distance,
    range_capture,
    team_potential,
)


def _state_from_xy(evader, pursuers, z: float = 5.0) -> torch.Tensor:
    points = [evader, *pursuers]
    xyz = [[float(x), float(y), z] for x, y in points]
    return torch.tensor(xyz, dtype=torch.float32).unsqueeze(0)


def _naive_max_gap(angles: list[float]) -> float:
    if not angles:
        return 2.0 * math.pi
    ordered = sorted(angles)
    gaps = [ordered[i + 1] - ordered[i] for i in range(len(ordered) - 1)]
    wrap = 2.0 * math.pi - (ordered[-1] - ordered[0])
    return max(gaps + [wrap])


class AzimuthCoverageTests(unittest.TestCase):
    def test_even_triangle_matches_paper_formula(self):
        radius = 5.0
        pursuers = [
            (radius, 0.0),
            (radius * math.cos(2.0 * math.pi / 3.0), radius * math.sin(2.0 * math.pi / 3.0)),
            (radius * math.cos(4.0 * math.pi / 3.0), radius * math.sin(4.0 * math.pi / 3.0)),
        ]
        state = _state_from_xy((0.0, 0.0), pursuers)
        delta = float(max_azimuth_gap(state)[0])
        reward = float(formation_reward(state)[0])
        self.assertAlmostEqual(delta, 2.0 * math.pi / 3.0, places=5)
        self.assertAlmostEqual(reward, FORMATION_COEF * (1.0 - 1.0 / 3.0), places=5)

    def test_clustered_bearings_give_near_zero_reward(self):
        state = _state_from_xy((0.0, 0.0), [(4.0, 0.0), (4.1, 0.05), (3.9, -0.04)])
        delta = float(max_azimuth_gap(state)[0])
        reward = float(formation_reward(state)[0])
        self.assertGreater(delta, 2.0 * math.pi - 0.1)
        self.assertLess(reward, 0.01)

    def test_inactive_pursuer_excluded_from_gap(self):
        radius = 4.0
        state = _state_from_xy(
            (0.0, 0.0),
            [
                (radius, 0.0),
                (radius * math.cos(2.0 * math.pi / 3.0), radius * math.sin(2.0 * math.pi / 3.0)),
                (radius * math.cos(4.0 * math.pi / 3.0), radius * math.sin(4.0 * math.pi / 3.0)),
            ],
        )
        active = torch.tensor([[True, True, False]])
        delta = float(max_azimuth_gap(state, active)[0])
        reward = float(formation_reward(state, active)[0])
        self.assertAlmostEqual(delta, 4.0 * math.pi / 3.0, places=5)
        self.assertAlmostEqual(reward, FORMATION_COEF * (1.0 - 2.0 / 3.0), places=5)
        unmasked = float(max_azimuth_gap(state)[0])
        self.assertAlmostEqual(unmasked, 2.0 * math.pi / 3.0, places=5)

    def test_one_or_zero_alive_is_zero_reward(self):
        state = _state_from_xy((0.0, 0.0), [(2.0, 0.0), (0.0, 2.0), (-2.0, 0.0)])
        one = torch.tensor([[True, False, False]])
        none = torch.zeros(1, 3, dtype=torch.bool)
        self.assertAlmostEqual(float(max_azimuth_gap(state, one)[0]), 2.0 * math.pi, places=5)
        self.assertAlmostEqual(float(formation_reward(state, one)[0]), 0.0, places=5)
        self.assertAlmostEqual(float(max_azimuth_gap(state, none)[0]), 2.0 * math.pi, places=5)
        self.assertAlmostEqual(float(formation_reward(state, none)[0]), 0.0, places=5)

    def test_vectorized_gap_matches_sorted_naive(self):
        torch.manual_seed(0)
        batch = 32
        state = torch.zeros(batch, 4, 3)
        state[:, 1:, :2] = torch.randn(batch, 3, 2)
        active = torch.rand(batch, 3) > 0.2
        got = max_azimuth_gap(state, active)
        azimuth = pursuer_azimuth(state)
        for index in range(batch):
            angles = [
                float(azimuth[index, agent])
                for agent in range(3)
                if bool(active[index, agent])
            ]
            self.assertAlmostEqual(float(got[index]), _naive_max_gap(angles), places=5)

    def test_decision_reward_only_adds_formation_term(self):
        before = _state_from_xy((0.0, 0.0), [(6.0, 0.0), (-3.0, 5.2), (-3.0, -5.2)])
        after = _state_from_xy((0.1, 0.0), [(5.5, 0.2), (-2.8, 4.9), (-2.7, -5.0)])
        zeros = torch.zeros(1, dtype=torch.bool)
        old = team_potential(before)
        new = team_potential(after)
        expected = TEAM_WEIGHT * (GAMMA * new - old) - TIME_PENALTY
        expected = expected - DISTANCE_COEF * (pursuer_distance(before).mean(-1) / DISTANCE_SCALE)
        expected = expected + formation_reward(after)
        got = decision_reward(
            before,
            after,
            captured=zeros,
            truncated=zeros,
            terminated=zeros,
            collision=zeros,
        )
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))
        self.assertFalse(torch.allclose(got, expected - formation_reward(after), atol=1e-6))

    def test_original_bonus_and_penalty_weights_unchanged(self):
        state = _state_from_xy((0.0, 0.0), [(0.5, 0.0), (4.0, 0.0), (0.0, 4.0)])
        captured = torch.tensor([True])
        collision = torch.tensor([True])
        other = torch.zeros(1, dtype=torch.bool)
        reward = decision_reward(
            state,
            state,
            captured=captured,
            truncated=other,
            terminated=other,
            collision=collision,
        )
        old = team_potential(state)
        expected = TEAM_WEIGHT * (GAMMA * 0.0 - old) - TIME_PENALTY
        expected = expected - DISTANCE_COEF * (pursuer_distance(state).mean(-1) / DISTANCE_SCALE)
        expected = expected + CAPTURE_BONUS + formation_reward(state) - COLLISION_PENALTY
        self.assertTrue(torch.allclose(reward, expected, atol=1e-6))

    def test_range_capture_any_one_strictly_inside_without_contact(self):
        close = _state_from_xy((0.0, 0.0), [(0.99, 0.0), (4.0, 0.0), (0.0, 4.0)])
        on_radius = _state_from_xy((0.0, 0.0), [(1.0, 0.0), (4.0, 0.0), (0.0, 4.0)])
        far = _state_from_xy((0.0, 0.0), [(1.01, 0.0), (4.0, 0.0), (0.0, 4.0)])
        self.assertTrue(bool(range_capture(close)[0]))
        self.assertFalse(bool(range_capture(on_radius)[0]))
        self.assertFalse(bool(range_capture(far)[0]))
        self.assertFalse(bool(range_capture(close, contact=torch.tensor([True]))[0]))
        inactive = torch.tensor([[False, True, True]])
        self.assertFalse(bool(range_capture(close, active=inactive)[0]))
        self.assertGreaterEqual(float(pursuer_distance(close)[0, 0]), 0.0)
        self.assertLess(float(pursuer_distance(close)[0, 0]), CAPTURE_RADIUS)

    def test_dual_capture_contract_unchanged(self):
        one = _state_from_xy((0.0, 0.0), [(0.5, 0.0), (4.0, 0.0), (0.0, 4.0)])
        two = _state_from_xy((0.0, 0.0), [(0.5, 0.0), (0.8, 0.0), (0.0, 4.0)])
        self.assertFalse(bool(dual_capture(one)[0]))
        self.assertTrue(bool(dual_capture(two)[0]))
        self.assertTrue(bool(range_capture(one)[0]))


if __name__ == "__main__":
    unittest.main()
