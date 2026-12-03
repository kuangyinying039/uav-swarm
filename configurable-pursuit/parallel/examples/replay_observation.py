"""Replay NPZ observations through PyTorch Actor, TorchScript export, and shield.

NPZ keys (batch T):
  obs: [T, 64]
  optional nominal: [T, 4]
  optional cylinder_xy: [T, K, 2]
  optional cylinder_radius: [T, K]
  optional cylinder_valid: [T, K]
  optional ego_xyz: [T, 3]

    python -m parallel.examples.replay_observation \\
        --checkpoint .../mappo_eval.pt \\
        --npz .../export/policy_mean_command.ts \\
        --npz .../dump.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from parallel.env.perception_protocol import OBS_DIM
from parallel.env.safety_config import load_safety_params
from parallel.env.velocity_shield import apply_shield_command, geometry_from_tracks
from parallel.tools.export_policy import PolicyMeanCommand, load_actor


def _as_tensor(array, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array), dtype=dtype)


def replay(
    checkpoint: Path,
    npz_path: Path,
    *,
    torchscript: Path | None = None,
    atol: float = 1e-4,
) -> dict:
    data = np.load(npz_path)
    if "obs" not in data:
        raise KeyError("NPZ must contain 'obs' [T,64]")
    obs = _as_tensor(data["obs"])
    if obs.ndim == 1:
        obs = obs.unsqueeze(0)
    if obs.shape[-1] != OBS_DIM:
        raise ValueError(f"obs last dim must be {OBS_DIM}, got {obs.shape}")
    device = torch.device("cpu")
    actor = load_actor(checkpoint, device)
    wrapper = PolicyMeanCommand(actor).eval()
    with torch.no_grad():
        pytorch_cmd = wrapper(obs)
    report = {
        "timesteps": int(obs.shape[0]),
        "pytorch_command_norm_mean": float(torch.linalg.vector_norm(pytorch_cmd, dim=-1).mean()),
    }
    if torchscript is not None and torchscript.is_file():
        scripted = torch.jit.load(str(torchscript), map_location="cpu")
        with torch.no_grad():
            ts_cmd = scripted(obs)
        err = torch.linalg.vector_norm(ts_cmd - pytorch_cmd, dim=-1)
        report["torchscript_max_l2"] = float(err.max())
        report["torchscript_ok"] = bool(float(err.max()) <= atol)
    params = load_safety_params()
    if "ego_xyz" in data and "cylinder_xy" in data:
        ego = _as_tensor(data["ego_xyz"]).reshape(-1, 3)
        cyl = _as_tensor(data["cylinder_xy"])
        rad = _as_tensor(data["cylinder_radius"])
        valid = _as_tensor(data["cylinder_valid"], dtype=torch.bool) if "cylinder_valid" in data else None
        executed_rows = []
        interventions = []
        for t in range(obs.shape[0]):
            points = ego[t : t + 1].unsqueeze(1)
            cmd = pytorch_cmd[t : t + 1].unsqueeze(1)
            geom = geometry_from_tracks(
                cylinder_xy=cyl[t : t + 1],
                cylinder_radius=rad[t : t + 1],
                cylinder_valid=None if valid is None else valid[t : t + 1],
                params=params,
            )
            result = apply_shield_command(cmd, points, geom, peers=False, params=params)
            executed_rows.append(result.executed[0, 0])
            interventions.append(float(result.intervention_norm[0, 0]))
        executed = torch.stack(executed_rows, dim=0)
        report["shield_intervention_rate"] = float(np.mean([v > 1e-3 for v in interventions]))
        report["shield_mean_intervention"] = float(np.mean(interventions))
        report["executed_shape"] = list(executed.shape)
    elif "nominal" in data:
        report["note"] = "nominal present but no cylinder tracks; skipped shield replay"
    report["safety_max_decision_steps"] = params.max_decision_steps
    return report


def write_synthetic_npz(path: Path, steps: int = 8) -> Path:
    """Tiny NPZ for smoke tests without Isaac."""
    path.parent.mkdir(parents=True, exist_ok=True)
    obs = np.zeros((steps, OBS_DIM), dtype=np.float32)
    # mark target valid bit in target node (index 10+21 = 31)
    obs[:, 31] = 1.0
    ego = np.zeros((steps, 3), dtype=np.float32)
    ego[:, 2] = 5.0
    cyl = np.zeros((steps, 1, 2), dtype=np.float32)
    cyl[:, 0, 0] = 1.2
    rad = np.full((steps, 1), 0.5, dtype=np.float32)
    valid = np.ones((steps, 1), dtype=bool)
    np.savez(path, obs=obs, ego_xyz=ego, cylinder_xy=cyl, cylinder_radius=rad, cylinder_valid=valid)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz", type=Path, default=None)
    parser.add_argument("--torchscript", type=Path, default=None)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--synthetic", type=Path, default=None, help="Write synthetic NPZ then replay it")
    args = parser.parse_args()
    npz = args.npz
    if args.synthetic is not None:
        npz = write_synthetic_npz(args.synthetic)
    if npz is None:
        raise SystemExit("provide --npz or --synthetic")
    report = replay(args.checkpoint, npz, torchscript=args.torchscript, atol=args.atol)
    print(json.dumps(report, indent=2))
    if report.get("torchscript_ok") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
