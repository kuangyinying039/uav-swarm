"""Resolve default MAPPO export paths relative to the git repo root.

Works on the Isaac training host and on a VM clone of uav-swarm without
hard-coding /srv/data/...
"""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """configurable-pursuit/ros2_bridge/paths.py → repo root (parent of configurable-pursuit)."""
    return Path(__file__).resolve().parents[2]


def default_checkpoint() -> Path:
    return repo_root() / "results" / "mappo-bc-rl" / "mappo_eval.pt"


def default_torchscript() -> Path:
    return repo_root() / "results" / "mappo-bc-rl" / "export" / "policy_mean_command.ts"


def resolve_policy_assets() -> tuple[Path | None, Path | None]:
    """Return (checkpoint, torchscript), preferring TorchScript when present."""
    ckpt = default_checkpoint()
    ts = default_torchscript()
    return (ckpt if ckpt.is_file() else None, ts if ts.is_file() else None)
