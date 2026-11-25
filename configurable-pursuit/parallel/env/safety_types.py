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
    recovery: torch.Tensor | None = None

    @property
    def intervention(self) -> torch.Tensor:
        return self.executed - self.nominal

    @property
    def intervention_norm(self) -> torch.Tensor:
        return torch.linalg.vector_norm(self.intervention, dim=-1)

    @property
    def in_recovery(self) -> torch.Tensor:
        if self.recovery is None:
            return torch.zeros_like(self.unresolved)
        return self.recovery.bool()

    @property
    def is_feasible(self) -> torch.Tensor:
        """Whether the selected action is explicitly safe, not unresolved."""
        return (
            (self.status == STATUS_FEASIBLE)
            & (~self.unresolved)
            & (~self.in_recovery)
            & torch.isfinite(self.intervention_norm).all(dim=-1)
        )


def build_safety_result(
    nominal: torch.Tensor,
    executed: torch.Tensor,
    min_static_clearance: torch.Tensor,
    min_dynamic_clearance: torch.Tensor,
    recovery: torch.Tensor | None = None,
    force_unresolved: torch.Tensor | None = None,
    tolerance: float = 1.0e-3,
) -> SafetyResult:
    """Classify one filtered command. A negative clearance is unresolved, never feasible."""
    if recovery is None:
        recovery = torch.zeros_like(min_static_clearance, dtype=torch.bool)
    recovery = recovery.bool()
    finite_action = torch.isfinite(executed).flatten(1).all(dim=-1)
    unresolved = (
        (~finite_action)
        | (~torch.isfinite(min_static_clearance))
        | (~torch.isfinite(min_dynamic_clearance))
        | (min_static_clearance < -tolerance)
        | (min_dynamic_clearance < -tolerance)
    )
    if force_unresolved is not None:
        unresolved = unresolved | force_unresolved.bool()
    status = torch.full(unresolved.shape, STATUS_FEASIBLE, dtype=torch.long, device=executed.device)
    status = torch.where(recovery, torch.full_like(status, STATUS_RECOVERY), status)
    status = torch.where(unresolved, torch.full_like(status, STATUS_UNRESOLVED), status)
    return SafetyResult(
        nominal=nominal,
        executed=executed,
        status=status,
        min_static_clearance=min_static_clearance,
        min_dynamic_clearance=min_dynamic_clearance,
        unresolved=unresolved,
        recovery=recovery,
    )


class SafetyLog:
    """Rollout totals for the shared safety entry. Observations stay unchanged."""

    def __init__(self) -> None:
        self.steps = 0
        self.change_sum = 0.0
        self.static_min = float("inf")
        self.dynamic_min = float("inf")
        self.recovery = 0
        self.unresolved = 0

    def add(self, result: SafetyResult, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            mask = torch.ones(result.status.shape[0], dtype=torch.bool, device=result.status.device)
        mask = mask.bool()
        count = int(mask.sum())
        if count == 0:
            return
        change = result.intervention_norm
        while change.ndim > 1:
            change = change.mean(dim=-1)
        self.change_sum += float(change[mask].sum())
        self.static_min = min(self.static_min, float(result.min_static_clearance[mask].amin()))
        self.dynamic_min = min(self.dynamic_min, float(result.min_dynamic_clearance[mask].amin()))
        self.recovery += int(result.in_recovery[mask].sum())
        self.unresolved += int(result.unresolved[mask].sum())
        self.steps += count

    def row(self) -> dict[str, float | int | None]:
        static_min = None if self.static_min == float("inf") else self.static_min
        dynamic_min = None if self.dynamic_min == float("inf") else self.dynamic_min
        return {
            "safety_steps": self.steps,
            "mean_action_change_m_s": (self.change_sum / self.steps) if self.steps else 0.0,
            "min_static_clearance_m": static_min,
            "min_dynamic_clearance_m": dynamic_min,
            "recovery_steps": self.recovery,
            "unresolved_steps": self.unresolved,
        }
