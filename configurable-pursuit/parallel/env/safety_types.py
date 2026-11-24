"""Shared return types for velocity safety filtering.

The result is deliberately independent of Isaac Sim so it can be used by
offline solver audits and by the parallel training/evaluation loops.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

STATUS_UNKNOWN = 0
STATUS_FEASIBLE = 1
STATUS_RECOVERY = 2
STATUS_UNRESOLVED = 3


@dataclass(frozen=True)
class SafetyResult:
    """Nominal and executed commands plus per-environment safety diagnostics."""

    nominal: torch.Tensor
    executed: torch.Tensor
    status: torch.Tensor
    min_static_clearance: torch.Tensor
    min_dynamic_clearance: torch.Tensor
    unresolved: torch.Tensor

    @property
    def intervention(self) -> torch.Tensor:
        return self.executed - self.nominal

    @property
    def intervention_norm(self) -> torch.Tensor:
        return torch.linalg.vector_norm(self.intervention, dim=-1)

    @property
    def is_feasible(self) -> torch.Tensor:
        """Whether the selected action is explicitly safe, not unresolved."""
        return (
            (self.status == STATUS_FEASIBLE)
            & (~self.unresolved)
            & torch.isfinite(self.intervention_norm)
        )
