import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from parallel.env.safety_types import STATUS_FEASIBLE, SafetyResult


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


if __name__ == "__main__":
    unittest.main()
