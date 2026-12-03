"""Export MAPPO Actor (+ HeteroEncoder) for onboard / offline replay.

    source ./activate.sh
    python -m parallel.tools.export_policy \\
        --checkpoint /srv/data/projects/kyy/xieton/repro/results/mappo-bc-rl/mappo_eval.pt \\
        --output /srv/data/projects/kyy/xieton/repro/results/mappo-bc-rl/export
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from parallel.env.perception_protocol import OBS_DIM, observation_layout
from parallel.env.radar5_contract import MAX_YAW_RATE, PURSUER_HORIZONTAL, PURSUER_VERTICAL
from parallel.env.safety_config import load_safety_params
from parallel.training.mappo import Actor, unit_to_command


class PolicyMeanCommand(nn.Module):
    """TorchScript-friendly wrapper: obs [B,64] -> command [B,4] (vx,vy,vz,yaw_rate)."""

    def __init__(self, actor: Actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _std = self.actor(obs)
        return unit_to_command(torch.tanh(mean))


def load_actor(checkpoint: Path, device: torch.device, obs_dim: int = OBS_DIM) -> Actor:
    blob = torch.load(checkpoint, map_location=device, weights_only=False)
    encoder = "hetero"
    if isinstance(blob, dict) and "encoder" in blob:
        encoder = str(blob["encoder"])
    actor = Actor(obs_dim, 4, encoder=encoder).to(device)
    state = blob["actor"] if isinstance(blob, dict) and "actor" in blob else blob
    actor.load_state_dict(state)
    actor.eval()
    return actor


def export(checkpoint: Path, output: Path, *, try_onnx: bool = True) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    actor = load_actor(checkpoint, device)
    wrapper = PolicyMeanCommand(actor)
    wrapper.eval()
    example = torch.zeros(1, OBS_DIM)
    with torch.no_grad():
        ref = wrapper(example).clone()
    scripted = torch.jit.trace(wrapper, example)
    ts_path = output / "policy_mean_command.ts"
    scripted.save(str(ts_path))
    with torch.no_grad():
        ts_out = scripted(example)
    meta = {
        "checkpoint": str(checkpoint),
        "obs_dim": OBS_DIM,
        "action": "vx_vy_vz_yaw_rate",
        "limits": {
            "horizontal_m_s": PURSUER_HORIZONTAL,
            "vertical_m_s": PURSUER_VERTICAL,
            "yaw_rate_rad_s": MAX_YAW_RATE,
        },
        "torchscript": str(ts_path),
        "observation_layout": observation_layout(),
        "safety": {
            "max_decision_steps": load_safety_params().max_decision_steps,
            "decision_dt": load_safety_params().decision_dt,
            "note": "Always run velocity_shield / apply_shield_command after this policy; never send raw output to motors.",
        },
        "trace_l2": float(torch.linalg.vector_norm(ts_out - ref)),
        "epn_in_checkpoint": bool(
            (torch.load(checkpoint, map_location="cpu", weights_only=False).get("epn") is not None)
            if checkpoint.is_file()
            else False
        ),
    }
    onnx_path = output / "policy_mean_command.onnx"
    if try_onnx:
        try:
            torch.onnx.export(
                wrapper,
                example,
                str(onnx_path),
                input_names=["obs"],
                output_names=["command"],
                dynamic_axes={"obs": {0: "batch"}, "command": {0: "batch"}},
                opset_version=17,
            )
            meta["onnx"] = str(onnx_path)
        except Exception as exc:  # noqa: BLE001 — export is best-effort
            meta["onnx_error"] = repr(exc)
    (output / "export_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    # Also dump raw actor state for Python reload without Isaac
    torch.save({"actor": actor.state_dict(), "encoder": actor.encoder_kind, "obs_dim": OBS_DIM}, output / "actor_cpu.pt")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-onnx", action="store_true")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"missing checkpoint: {args.checkpoint}")
    meta = export(args.checkpoint, args.output, try_onnx=not args.no_onnx)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
