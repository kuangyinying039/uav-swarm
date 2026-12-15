import sys
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from parallel.env.radar5_contract import (  # noqa: E402
    decision_reward,
    team_potential,
)


class PursuitRewardTests(unittest.TestCase):
    def _state(self, distance):
        state = torch.zeros(1, 4, 3)
        state[0, 0] = torch.tensor([0.0, 0.0, 5.0])
        state[0, 1] = torch.tensor([distance, 0.0, 5.0])
        state[0, 2] = torch.tensor([0.0, distance, 5.0])
        state[0, 3] = torch.tensor([-distance, 0.0, 5.0])
        return state

    def test_far_distance_keeps_approach_gradient(self):
        near = team_potential(self._state(4.0))
        far = team_potential(self._state(40.0))
        self.assertGreater(float(near), float(far))
        self.assertGreater(float(far), 0.0)

    def test_distance_progress_is_rewarded(self):
        before = self._state(12.0)
        after = self._state(10.0)
        kwargs = dict(
            captured=torch.zeros(1, dtype=torch.bool),
            truncated=torch.zeros(1, dtype=torch.bool),
            terminated=torch.zeros(1, dtype=torch.bool),
            collision=torch.zeros(1, dtype=torch.bool),
        )
        reward = decision_reward(before, after, **kwargs)
        self.assertGreater(float(reward), 0.0)


if __name__ == "__main__":
    unittest.main()
