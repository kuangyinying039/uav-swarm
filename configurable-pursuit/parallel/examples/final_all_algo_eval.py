"""全算法终评：规则基线 + BC + MAPPO + MATD3，三档难度各 200 局。

同一批种子、同一场景（MID-360、one_side、安全层开启），记录捕获率、碰撞率、
平均捕获步数、超时、逃逸成功等。

    source ./activate.sh
    python -m parallel.examples.final_all_algo_eval \\
        --episodes 200 --output /srv/data/projects/kyy/xieton/repro/results/final-all-algo-200
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from pathlib import Path

import torch

from parallel.env.radar5_contract import physics_substeps
from parallel.examples.radar5_baseline_eval import _build, _obstacle_gap, _peer_gap, run_method
from parallel.examples.radar5_guidance import apply_pursuer_safety, evader_command
from parallel.training.aeg import LEVEL_SPEED
from parallel.training.epn import BatchEPN, radar_track
from parallel.training.hetero import graph_observation
from parallel.training.mappo import Actor as MappoActor
from parallel.training.mappo import pursuer_command
from parallel.training.matd3 import Actor as Matd3Actor
from parallel.training.matd3 import unit_to_command

REPO = Path("/srv/data/projects/kyy/xieton/repro")
DEFAULT_CHECKPOINTS = {
    "bc_orca": REPO / "results/bc-orca-300/bc_orca.pt",
    "mappo": REPO / "results/mappo-bc-rl/mappo_eval.pt",
    "matd3": REPO / "results/matd3-bc-rl/matd3_eval.pt",
    "bc_apf": REPO / "results/bc-apf-300/bc_apf.pt",
    "mappo_apf": REPO / "results/mappo-bc-apf/mappo_eval.pt",
    "matd3_apf": REPO / "results/matd3-bc-apf/matd3_eval.pt",
}
CLASSICAL = ("apf", "frpn", "orca", "cbf", "mpc")
# Default final table stays ORCA-teacher pipeline; APF-teacher variants are opt-in.
LEARNED = ("bc_orca", "mappo", "matd3")
LEARNED_APF = ("bc_apf", "mappo_apf", "matd3_apf")
ALL_LEARNED = (*LEARNED, *LEARNED_APF)
MATD3_METHODS = frozenset({"matd3", "matd3_apf"})
TABLE_FIELDS = (
    "level",
    "method",
    "episodes",
    "captures",
    "capture_rate",
    "goals",
    "goal_rate",
    "timeouts",
    "timeout_rate",
    "static_collisions",
    "dynamic_collisions",
    "evader_collisions",
    "collision_rate",
    "pursuer_obstacle_collision_rate",
    "peer_collision_rate",
    "mean_capture_steps",
    "mean_capture_seconds",
    "out_of_bounds",
    "physical_failures",
    "all_pursuers_crashed",
    "safety_completion_rate",
    "seconds",
)


def _empty_sums() -> dict:
    return {
        "episodes": 0,
        "captures": 0,
        "goals": 0,
        "timeouts": 0,
        "out_of_bounds": 0,
        "static_collisions": 0,
        "dynamic_collisions": 0,
        "evader_collisions": 0,
        "physical_failures": 0,
        "all_pursuers_crashed": 0,
        "safety_completions": 0,
        "capture_steps_sum": 0.0,
        "capture_seconds_sum": 0.0,
        "ever_obstacle": 0,
        "ever_peer": 0,
        "seconds": 0.0,
    }


def _accumulate(bucket: dict, summary: dict) -> None:
    bucket["episodes"] += int(summary["episodes"])
    if "evader_collisions" not in summary:
        summary = {
            **summary,
            "evader_collisions": int(summary.get("static_collisions", 0))
            + int(summary.get("dynamic_collisions", 0)),
        }
    for key in (
        "captures",
        "goals",
        "timeouts",
        "out_of_bounds",
        "static_collisions",
        "dynamic_collisions",
        "evader_collisions",
        "physical_failures",
        "all_pursuers_crashed",
        "safety_completions",
    ):
        bucket[key] += int(summary[key])
    captures = int(summary["captures"])
    if captures and summary.get("mean_capture_steps") is not None:
        bucket["capture_steps_sum"] += float(summary["mean_capture_steps"]) * captures
    if captures and summary.get("mean_capture_seconds") is not None:
        bucket["capture_seconds_sum"] += float(summary["mean_capture_seconds"]) * captures
    bucket["ever_obstacle"] += int(round(float(summary["pursuer_obstacle_collision_rate"]) * summary["episodes"]))
    bucket["ever_peer"] += int(round(float(summary["peer_collision_rate"]) * summary["episodes"]))
    bucket["seconds"] += float(summary.get("seconds") or 0.0)


def _finalize(bucket: dict) -> dict:
    total = max(int(bucket["episodes"]), 1)
    captures = int(bucket["captures"])
    evader_collisions = int(bucket["evader_collisions"])
    return {
        "episodes": int(bucket["episodes"]),
        "captures": captures,
        "capture_rate": captures / total,
        "goals": int(bucket["goals"]),
        "goal_rate": int(bucket["goals"]) / total,
        "timeouts": int(bucket["timeouts"]),
        "timeout_rate": int(bucket["timeouts"]) / total,
        "out_of_bounds": int(bucket["out_of_bounds"]),
        "static_collisions": int(bucket["static_collisions"]),
        "dynamic_collisions": int(bucket["dynamic_collisions"]),
        "evader_collisions": evader_collisions,
        "collision_rate": evader_collisions / total,
        "physical_failures": int(bucket["physical_failures"]),
        "all_pursuers_crashed": int(bucket["all_pursuers_crashed"]),
        "safety_completions": int(bucket["safety_completions"]),
        "safety_completion_rate": int(bucket["safety_completions"]) / total,
        "mean_capture_steps": None if captures == 0 else bucket["capture_steps_sum"] / captures,
        "mean_capture_seconds": None if captures == 0 else bucket["capture_seconds_sum"] / captures,
        "pursuer_obstacle_collision_rate": int(bucket["ever_obstacle"]) / total,
        "peer_collision_rate": int(bucket["ever_peer"]) / total,
        "seconds": float(bucket["seconds"]),
    }


def _load_policy(name: str, path: Path, device, obs_dim: int = 64):
    blob = torch.load(path, map_location=device, weights_only=False)
    if name in MATD3_METHODS:
        actor = Matd3Actor(obs_dim, 4).to(device)
        actor.load_state_dict(blob["actor"])
        kind = "matd3"
    else:
        actor = MappoActor(obs_dim, 4).to(device)
        actor.load_state_dict(blob["actor"])
        kind = "mappo"
    actor.eval()
    epn = blob.get("epn")
    return actor, epn, kind


def run_policy(env, actor, kind: str, epn_state, seeds: list[int], level: str) -> dict:
    """学习策略闭环，指标口径与 run_method 对齐。"""
    device = env.device
    n_pursuers = env.state().shape[1] - 1
    forecaster = BatchEPN(env.n, n_pursuers, device)
    if epn_state is not None:
        forecaster.net.load_state_dict(epn_state)
        forecaster.net.eval()

    def observe(state, progress):
        return graph_observation(state, env, forecaster.observe(state, progress, *radar_track(env)))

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
            if kind == "matd3":
                unit = actor(observe(state, progress))
                nominal = unit_to_command(unit)
            else:
                mean, _std = actor(observe(state, progress))
                nominal = pursuer_command(mean)
            executed = apply_pursuer_safety(env, nominal).executed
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
        if steps % (50 * substeps) < substeps:
            print(
                f"[final] {level} policy step={steps} "
                f"captured={int((outcome == 1).sum())} goal={int((outcome == 6).sum())} "
                f"open={int((outcome == 0).sum())}",
                flush=True,
            )

    captured = outcome == 1
    safe = captured & ~ever_obstacle & ~ever_peer & ~ever_boundary & ~ever_physical
    capture_times = end_step[captured].float() * dt
    capture_steps = torch.ceil(end_step[captured].float() / substeps)
    episodes = env.n
    summary = {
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
        "boundary_violation_rate": float(ever_boundary.float().mean()),
        "physical_failure_rate": float(ever_physical.float().mean()),
        # gap helpers kept for schema parity with classical runs
        "min_obstacle_clearance_m": float(_obstacle_gap(env, env.state()[:, 1:, :3], ~env.disabled[:, 1:]).amin(-1).mean()),
        "min_peer_clearance_m": float(_peer_gap(env.state()[:, 1:, :3], ~env.disabled[:, 1:]).amin(-1).mean()),
    }
    print(
        f"[final] {level} {kind} {json.dumps({k: summary[k] for k in ('episodes','captures','capture_rate','goals','timeouts','evader_collisions','dynamic_collisions','all_pursuers_crashed','mean_capture_steps')})}",
        flush=True,
    )
    return summary


def _batched(env, runner, seeds: list[int], level: str, width: int) -> dict:
    """环境并行宽度可能小于目标局数时分批累加。"""
    bucket = _empty_sums()
    for start in range(0, len(seeds), width):
        chunk = seeds[start : start + width]
        if len(chunk) != width:
            raise RuntimeError(f"episodes must be a multiple of env width ({width}), got chunk={len(chunk)}")
        started = time.time()
        summary = runner(chunk, level)
        summary["seconds"] = time.time() - started
        _accumulate(bucket, summary)
        print(
            f"[final] batch {start // width + 1}/{(len(seeds) + width - 1) // width} "
            f"level={level} capture_rate={summary['capture_rate']:.3f}",
            flush=True,
        )
    return _finalize(bucket)


def _write_tables(report: dict, output: Path) -> None:
    rows = []
    for level, block in report["levels"].items():
        for method, summary in block["methods"].items():
            row = {"level": level, "method": method}
            for field in TABLE_FIELDS:
                if field in ("level", "method"):
                    continue
                row[field] = summary.get(field)
            rows.append(row)
    csv_path = output / "table.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TABLE_FIELDS))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 全算法终评",
        "",
        f"- episodes/level/method: **{report['episodes']}**",
        f"- seed_start: `{report['seed_start']}`",
        f"- max_decision_steps: `{report.get('max_decision_steps', '—')}`",
        f"- max_episode_steps: `{report.get('max_episode_steps', '—')}`",
        f"- perception: `{report.get('perception', 'mid360')}`",
        f"- formation: `{report.get('formation', 'one_side')}`",
        "",
        "| level | method | capture_rate | evader_collisions | all_pursuers_crashed | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        steps = row["mean_capture_steps"]
        steps_s = "—" if steps is None else f"{steps:.1f}"
        lines.append(
            f"| {row['level']} | {row['method']} | {row['capture_rate']:.3f} | "
            f"{int(row['evader_collisions'])} | {int(row['all_pursuers_crashed'])} | "
            f"{steps_s} | {row['timeouts']} | {row['goals']} | "
            f"{row['pursuer_obstacle_collision_rate']:.3f} | {row['peer_collision_rate']:.3f} |"
        )
    (output / "table.md").write_text("\n".join(lines) + "\n")
    print(f"[final] wrote {csv_path} and table.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=4_000_000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", nargs="+", default=["medium", "hard", "severe"])
    parser.add_argument("--methods", nargs="+", default=[*CLASSICAL, *LEARNED])
    parser.add_argument("--env-width", type=int, default=100, help="并行环境数；局数必须整除该宽度")
    parser.add_argument(
        "--max-decision-steps",
        type=int,
        default=None,
        help="最大决策步数（0.2s/步）；换算为物理步 max_episode_steps=steps*substeps。默认沿用环境配置（通常 320）",
    )
    parser.add_argument("--perception", choices=("truth", "mid360"), default="mid360")
    parser.add_argument("--formation", choices=("stratified", "one_side"), default="one_side")
    parser.add_argument("--bc-checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["bc_orca"])
    parser.add_argument("--mappo-checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["mappo"])
    parser.add_argument("--matd3-checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["matd3"])
    parser.add_argument("--bc-apf-checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["bc_apf"])
    parser.add_argument("--mappo-apf-checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["mappo_apf"])
    parser.add_argument("--matd3-apf-checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["matd3_apf"])
    args = parser.parse_args()
    if args.episodes < 1 or args.episodes > 1024:
        parser.error("--episodes must be 1..1024")
    if args.episodes % args.env_width != 0:
        parser.error(f"--episodes ({args.episodes}) must be a multiple of --env-width ({args.env_width})")
    if args.max_decision_steps is not None and args.max_decision_steps < 1:
        parser.error("--max-decision-steps must be positive")
    checkpoints = {
        "bc_orca": args.bc_checkpoint,
        "mappo": args.mappo_checkpoint,
        "matd3": args.matd3_checkpoint,
        "bc_apf": args.bc_apf_checkpoint,
        "mappo_apf": args.mappo_apf_checkpoint,
        "matd3_apf": args.matd3_apf_checkpoint,
    }
    for name in args.methods:
        if name in ALL_LEARNED and not checkpoints[name].is_file():
            parser.error(f"missing checkpoint for {name}: {checkpoints[name]}")

    # free_3d 评测 dt=0.02s，决策周期 0.2s → 10 物理子步/决策
    max_episode_steps = None
    if args.max_decision_steps is not None:
        max_episode_steps = int(args.max_decision_steps) * physics_substeps(0.02)

    args.output.mkdir(parents=True, exist_ok=False)
    app, env = _build(
        args.env_width,
        args.seed,
        args.output / "_env",
        None if args.perception == "truth" else "mid360",
        None if args.formation == "stratified" else args.formation,
        max_episode_steps=max_episode_steps,
    )
    actual_max_steps = int(env.rules.settings["task"]["max_episode_steps"])
    actual_decision_steps = actual_max_steps // physics_substeps(float(env.rules.settings["simulation"]["dt"]))
    print(
        f"[final] max_episode_steps={actual_max_steps} "
        f"(~{actual_decision_steps} decision steps @ dt={env.rules.settings['simulation']['dt']})",
        flush=True,
    )
    seeds = list(range(args.seed, args.seed + args.episodes))
    device = env.device
    try:
        policies = {}
        for name in args.methods:
            if name in ALL_LEARNED:
                actor, epn, kind = _load_policy(name, checkpoints[name], device)
                policies[name] = (actor, epn, kind)
                print(f"[final] loaded {name} from {checkpoints[name]}", flush=True)

        report = {
            "episodes": args.episodes,
            "seed_start": args.seed,
            "env_width": args.env_width,
            "decision_dt": 0.2,
            "max_decision_steps": actual_decision_steps,
            "max_episode_steps": actual_max_steps,
            "capture_step": "one 0.2 s decision; mean_capture_steps counts decisions until capture",
            "flight_mode": "free_3d",
            "capture": "3D swept contact between the evader and any living pursuer",
            "goal": "evader inside the 3D goal ball and no failure (escape success)",
            "termination": "evader obstacle/boundary/physical failure, capture, all pursuers crashed, goal, or timeout; single pursuer crash only disables that craft",
            "evader_collisions": "episodes ending because the evader hit a static or dynamic obstacle",
            "collision_rate": "evader_collisions / episodes (evader terminal obstacle collisions only)",
            "pursuer_obstacle_collision_rate": "fraction of episodes in which any pursuer touched an obstacle while the episode was still open",
            "peer_collision_rate": "fraction of episodes in which two pursuers touched while open",
            "all_pursuers_crashed": "episodes ending because every pursuer was disabled",
            "evader": "goal_avoid at the three AEG levels",
            "levels_m_s": {level: list(LEVEL_SPEED[level]) for level in args.levels},
            "spawn": "handoff triangle on the goal side of the evader, 8-10 m, initially visible"
            if args.formation == "one_side"
            else "peg stratified",
            "perception": "mid360" if args.perception == "mid360" else "simulator truth",
            "formation": args.formation,
            "control": "learner/teacher intent then shared brake half-space shield",
            "checkpoints": {name: str(checkpoints[name]) for name in args.methods if name in ALL_LEARNED},
            "methods": list(args.methods),
            "levels": {},
        }

        for level in args.levels:
            report["levels"][level] = {
                "horizontal_m_s": LEVEL_SPEED[level][0],
                "vertical_m_s": LEVEL_SPEED[level][1],
                "methods": {},
            }
            for method in args.methods:
                print(f"[final] === {level} / {method} ===", flush=True)
                if method in CLASSICAL:

                    def runner(chunk, lvl, method=method):
                        return run_method(env, method, chunk, lvl)

                else:
                    actor, epn, kind = policies[method]

                    def runner(chunk, lvl, actor=actor, kind=kind, epn=epn):
                        return run_policy(env, actor, kind, epn, chunk, lvl)

                summary = _batched(env, runner, seeds, level, args.env_width)
                report["levels"][level]["methods"][method] = summary
                (args.output / "summary.json").write_text(json.dumps(report, indent=2))
                _write_tables(report, args.output)

        print(f"[final] wrote {args.output / 'summary.json'}", flush=True)
    except BaseException:
        (args.output / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        env.close()
        app.close()


if __name__ == "__main__":
    main()
