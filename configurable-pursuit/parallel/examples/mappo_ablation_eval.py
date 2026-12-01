"""对 MAPPO 全模型与消融 checkpoint 做统一三难度终评（每档 200 局）。

也支持对同一权重开关安全层，用于安全层消融分析。

    source ./activate.sh
    python -u -m parallel.examples.mappo_ablation_eval \\
        --output /srv/data/projects/kyy/xieton/repro/results/mappo-ablation-eval-200
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import torch

from parallel.examples.final_all_algo_eval import _batched, _write_tables
from parallel.examples.radar5_baseline_eval import _build
from parallel.examples.radar5_guidance import apply_pursuer_safety, pursuer_clearances
from parallel.env.safety_types import build_safety_result
from parallel.training.aeg import LEVEL_SPEED
from parallel.training.epn import FUTURE_STEPS, BatchEPN, radar_track
from parallel.training.hetero import graph_observation
from parallel.training.mappo import Actor, pursuer_command

REPO = Path("/srv/data/projects/kyy/xieton/repro")
DEFAULT_VARIANTS = {
    "full": REPO / "results/mappo-bc-rl/mappo_eval.pt",
    "pure": REPO / "results/mappo-ablate-pure/mappo_eval.pt",
    "no_hetero": REPO / "results/mappo-ablate-no-hetero/mappo_eval.pt",
    "no_bc": REPO / "results/mappo-ablate-no-bc/mappo_eval.pt",
    "no_epn": REPO / "results/mappo-ablate-no-epn/mappo_eval.pt",
    "no_aeg": REPO / "results/mappo-ablate-no-aeg/mappo_eval.pt",
    "no_safety": REPO / "results/mappo-ablate-no-safety/mappo_eval.pt",
}


def _load(path: Path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    contract = blob.get("contract") or {}
    encoder = blob.get("encoder") or contract.get("encoder") or "hetero"
    use_epn = bool(contract.get("epn", True))
    actor = Actor(64, 4, encoder=encoder).to(device)
    actor.load_state_dict(blob["actor"])
    actor.eval()
    return actor, blob.get("epn"), encoder, use_epn, contract


def run_policy_opts(env, actor, epn_state, seeds, level, use_epn: bool, use_safety: bool) -> dict:
    """与 final_all_algo_eval.run_policy 相同口径，但可关 EPN / 安全层。"""
    device = env.device
    n_pursuers = env.state().shape[1] - 1
    forecaster = BatchEPN(env.n, n_pursuers, device)
    if use_epn and epn_state is not None:
        forecaster.net.load_state_dict(epn_state)
        forecaster.net.eval()

    def observe(state, progress):
        if use_epn:
            forecast = forecaster.observe(state, progress, *radar_track(env))
        else:
            forecast = torch.zeros(env.n, n_pursuers, FUTURE_STEPS * 3, device=device)
        return graph_observation(state, env, forecast)

    # monkey-patch filter into a local runner by adapting run_policy's safety path
    from parallel.env.radar5_contract import physics_substeps
    from parallel.examples.radar5_guidance import evader_command

    env.reset(seeds=seeds)
    horizontal, vertical = LEVEL_SPEED[level]
    env.evader_horizontal = torch.full((env.n,), horizontal, device=device)
    env.evader_vertical = torch.full((env.n,), vertical, device=device)
    forecaster.reset(torch.arange(env.n, device=device))

    outcome = torch.zeros(env.n, dtype=torch.long, device=device)
    end_step = torch.full((env.n,), -1, device=device)
    ever_obstacle = torch.zeros(env.n, dtype=torch.bool, device=device)
    ever_peer = torch.zeros(env.n, dtype=torch.bool, device=device)
    ever_boundary = torch.zeros(env.n, dtype=torch.bool, device=device)
    ever_physical = torch.zeros(env.n, dtype=torch.bool, device=device)
    dt = float(env.rules.settings["simulation"]["dt"])
    substeps = physics_substeps(dt)
    max_steps = int(env.rules.settings["task"]["max_episode_steps"])
    steps = 0
    while steps < max_steps and not bool((outcome != 0).all()):
        state = env.state()
        open_now = outcome == 0
        progress = 1.0 - env.rules.steps.float() / max_steps
        with torch.no_grad():
            mean, _std = actor(observe(state, progress))
            nominal = pursuer_command(mean)
            if use_safety:
                executed = apply_pursuer_safety(env, nominal).executed
            else:
                executed = nominal
                min_static, min_dynamic = pursuer_clearances(env, state[:, 1:, :3])
                apply_pursuer_safety.last_result = build_safety_result(
                    nominal, executed, min_static, min_dynamic,
                    torch.zeros(env.n, dtype=torch.bool, device=device),
                )
        command = torch.zeros(env.n, state.shape[1], 4, device=device, dtype=state.dtype)
        command[:, 0] = evader_command(env)
        command[:, 1:] = executed
        command[outcome != 0] = 0
        for _ in range(substeps):
            if steps >= max_steps:
                break
            _, _, terminated, truncated, info = env.step(command)
            steps += 1
            done = (terminated | truncated) & (outcome == 0)
            outcome = torch.where(done, info["outcome"], outcome)
            end_step = torch.where(done & (end_step < 0), end_step.new_tensor(steps), end_step)
            ever_obstacle = ever_obstacle | (open_now & info["pursuer_obstacle"])
            ever_peer = ever_peer | (open_now & info["pursuer_peer"])
            ever_boundary = ever_boundary | (open_now & info["boundary_collision"])
            ever_physical = ever_physical | (open_now & info["physical_failure"])
            if bool((outcome != 0).all()):
                break

    captured = outcome == 1
    safe = captured & ~ever_obstacle & ~ever_peer & ~ever_boundary & ~ever_physical
    capture_steps = torch.ceil(end_step[captured].float() / substeps)
    capture_times = end_step[captured].float() * dt
    episodes = env.n
    return {
        "episodes": episodes,
        "captures": int(captured.sum()),
        "goals": int((outcome == 6).sum()),
        "timeouts": int((outcome == 7).sum()),
        "out_of_bounds": int((outcome == 4).sum()),
        "static_collisions": int((outcome == 2).sum()),
        "dynamic_collisions": int((outcome == 3).sum()),
        "evader_collisions": int(((outcome == 2) | (outcome == 3)).sum()),
        "physical_failures": int((outcome == 5).sum()),
        "all_pursuers_crashed": int((outcome == 8).sum()),
        "capture_rate": float(captured.float().mean()),
        "mean_capture_steps": float(capture_steps.mean()) if int(captured.sum()) else None,
        "goal_rate": float((outcome == 6).float().mean()),
        "timeout_rate": float((outcome == 7).float().mean()),
        "mean_capture_seconds": float(capture_times.mean()) if int(captured.sum()) else None,
        "safety_completion_rate": float(safe.float().mean()),
        "safety_completions": int(safe.sum()),
        "pursuer_obstacle_collision_rate": float(ever_obstacle.float().mean()),
        "peer_collision_rate": float(ever_peer.float().mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--env-width", type=int, default=100)
    parser.add_argument("--seed", type=int, default=4_000_000)
    parser.add_argument("--levels", nargs="+", default=["medium", "hard", "severe"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--include-full-safety-off", action="store_true", default=True)
    args = parser.parse_args()
    if args.episodes % args.env_width != 0:
        parser.error("episodes must divide env-width")

    args.output.mkdir(parents=True, exist_ok=False)
    app, env = _build(
        args.env_width, args.seed, args.output / "_env", "mid360", "one_side",
    )
    seeds = list(range(args.seed, args.seed + args.episodes))
    device = env.device
    selected = args.variants or [name for name, path in DEFAULT_VARIANTS.items() if path.is_file()]
    try:
        report = {
            "episodes": args.episodes,
            "seed_start": args.seed,
            "env_width": args.env_width,
            "perception": "mid360",
            "formation": "one_side",
            "levels_m_s": {level: list(LEVEL_SPEED[level]) for level in args.levels},
            "variants": {},
            "levels": {level: {"methods": {}} for level in args.levels},
        }
        jobs = []
        missing = []
        for name in selected:
            path = DEFAULT_VARIANTS.get(name)
            if path is None or not path.is_file():
                missing.append(name)
                print(f"[ablate-eval] missing {name}: {path}", flush=True)
                continue
            actor, epn, encoder, use_epn, contract = _load(path, device)
            train_safety = bool(contract.get("safety", True))
            jobs.append((name, path, actor, epn, encoder, use_epn, train_safety))
            if name == "full" and args.include_full_safety_off:
                jobs.append((f"{name}_safety_off", path, actor, epn, encoder, use_epn, False))
        if missing and args.variants:
            raise FileNotFoundError(f"requested variants missing: {missing}")
        if not jobs:
            raise RuntimeError("no ablation checkpoints available to evaluate")

        for name, path, actor, epn, encoder, use_epn, use_safety in jobs:
            report["variants"][name] = {
                "checkpoint": str(path),
                "encoder": encoder,
                "epn": use_epn,
                "eval_safety": use_safety,
            }
            for level in args.levels:
                print(f"[ablate-eval] === {name} / {level} safety={int(use_safety)} ===", flush=True)

                def runner(chunk, lvl, actor=actor, epn=epn, use_epn=use_epn, use_safety=use_safety):
                    return run_policy_opts(env, actor, epn, chunk, lvl, use_epn, use_safety)

                summary = _batched(env, runner, seeds, level, args.env_width)
                report["levels"][level]["methods"][name] = summary
                (args.output / "summary.json").write_text(json.dumps(report, indent=2))
                _write_tables(report, args.output)
        print(f"[ablate-eval] wrote {args.output / 'summary.json'}", flush=True)
    except BaseException:
        (args.output / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        env.close()
        app.close()


if __name__ == "__main__":
    main()
