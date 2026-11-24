# Safe MAPPO Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Unify the safety execution path and expose safety intervention signals so later MAPPO training can improve capture without sacrificing collision safety.

**Architecture:** One safety adapter owns action filtering and diagnostics. Existing geometry checks remain the source of hard constraints; training code consumes the adapter result instead of reimplementing safety decisions.

**Tech Stack:** Python, PyTorch, existing parallel environment, pytest/unittest-compatible tests.

**Spec:** `docs/superpowers/specs/2026-11-24-safe-mappo-design.md`

## Global Constraints

- Do not modify cooperative-search code.
- Do not change EPN or BC data formats in phase one.
- Preserve `solve_snapshot` known-feasible behavior.
- No long RL run before the 21-seed safety gate passes.

## Review Focus

- A feasible nominal action must not be changed by post-processing.
- An unresolved action must be explicitly marked and never reported as safe.
- Static and dynamic constraints must be checked on the same candidate.
- Training and evaluation must call the same safety adapter.
- Safety diagnostics must not leak future labels into policy observations.

### Task 1: Define the safety result contract

**Files:**
- Create: `configurable-pursuit/parallel/env/safety_types.py`
- Test: `configurable-pursuit/test_safety_contract.py`

- [ ] Write tests for immutable result fields, intervention norm, unresolved status, and finite diagnostics.
- [ ] Run the focused test and verify it fails because the contract is absent.
- [ ] Implement a typed/dataclass result contract with nominal action, executed action, diagnostics, and status fields.
- [ ] Run the focused test and verify it passes.

### Task 2: Add one adapter around the existing safety implementation

**Files:**
- Modify: `configurable-pursuit/parallel/examples/radar5_guidance.py`
- Modify: `configurable-pursuit/parallel/env/pursuer_safety.py`
- Test: `configurable-pursuit/test_safety_adapter.py`

- [ ] Add failing tests that call one adapter for pursuer commands and assert identical action/diagnostic semantics for feasible and unresolved cases.
- [ ] Implement the adapter without changing cooperative-search geometry.
- [ ] Keep `solve_snapshot` on its existing offline path and preserve feasible-input identity.
- [ ] Run focused tests and finite-value checks.

### Task 3: Route training and evaluation through the adapter

**Files:**
- Modify: `configurable-pursuit/parallel/training/mappo.py`
- Modify: `configurable-pursuit/parallel/training/matd3.py`
- Modify: `configurable-pursuit/parallel/examples/bc_orca.py`
- Modify: `configurable-pursuit/parallel/examples/bc_orca_inspect.py`

- [ ] Add a regression test that training and evaluation receive the same executed action for a fixed snapshot.
- [ ] Replace direct safety calls with the adapter and pass diagnostics to logging only.
- [ ] Keep policy observations unchanged in this phase.
- [ ] Run compile and focused regression checks.

### Task 4: Add intervention-aware critic features and reward terms

**Files:**
- Modify: `configurable-pursuit/parallel/training/mappo.py`
- Modify: `configurable-pursuit/parallel/env/radar5_contract.py`
- Test: `configurable-pursuit/test_safety_training_signals.py`

- [ ] Test that intervention magnitude, unresolved flag, minimum clearance, and pursuit progress are finite and aligned per environment.
- [ ] Add these fields to centralized critic inputs only; do not expose future labels to actors.
- [ ] Add bounded intervention and unresolved costs while preserving capture and collision priority.
- [ ] Run focused tests and verify reward terms do not alter terminal collision semantics.

### Task 5: Verify before training

- [ ] Run all safety contract tests.
- [ ] Run the existing 21-seed regression with the unified adapter.
- [ ] Block training if any static collision, unresolved loop, or feasible-input rewrite remains above the agreed gate.
- [ ] Only after the gate passes, prepare a short MAPPO run and compare against the frozen baseline.
