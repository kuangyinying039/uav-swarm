"""在个人 PEG 的三维场景里并行评测 APF、ORCA、CBF-QP 和滚动时域 MPC。

场景、速度和终局用 PEG 原来的规则：圆柱和运动障碍、分层出生、
任意一架追捕机与逃逸机几何接触即捕获。飞行不锁高度。

    source ./activate.sh
    python -m parallel.examples.radar5_baseline_eval --episodes 50 --output runtime/baseline-50-peg3d
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch

from parallel.env.radar5_contract import physics_substeps
from parallel.examples.radar5_guidance import PursuerGuidance, evader_command
from parallel.training.mappo import _radar5_settings


def _settings():
    return _radar5_settings()


def _build(
    episodes: int,
    seed: int,
    output: Path,
    perception: str | None,
    formation: str | None,
    max_episode_steps: int | None = None,
):
    from omegaconf import OmegaConf
    from omni_drones import init_simulation_app
    from parallel.env.config_loader import configure_isaac_app, load_visualization
    from parallel.env.dependencies import resolve_source, select_source
    from parallel.strategies.config import load_config

    output.mkdir(parents=True, exist_ok=False)
    source = resolve_source(None)
    select_source(source)
    settings = _settings()
    if max_episode_steps is not None:
        settings["task"]["max_episode_steps"] = int(max_episode_steps)
    visualization = load_visualization()
    visualization["enabled"] = False
    cfg = OmegaConf.load(source / "examples/demo.yaml")
    configure_isaac_app(cfg, settings["simulation"])
    torch.set_num_threads(4)
    cache = Path(__file__).resolve().parents[2] / "runtime/isaac-kit"
    cache.mkdir(parents=True, exist_ok=True)
    sys.argv.extend(["--portable-root", str(cache)])
    app = init_simulation_app(cfg)
    from parallel.env.od_env import ParallelEnv

    env = ParallelEnv(
        cfg,
        range(seed, seed + episodes),
        max_steps=max_episode_steps,
        visualize=False,
        environment_config=settings,
        pursuer_config=load_config()[0],
        visualization_config=visualization,
        perception=perception,
        formation=formation,
    )
    return app, env


def _obstacle_gap(env, points: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
    """存活追捕机到真实圆柱和运动圆盘表面的水平间隙。points [N,P,3]。"""
    gap = torch.full(points.shape[:2], float("inf"), device=points.device, dtype=points.dtype)
    static = env.rules.static
    if static.shape[1]:
        delta = points[:, :, None, :2] - static[:, None, :, :2]
        radial = torch.linalg.vector_norm(delta, dim=-1)
        gap = torch.minimum(gap, (radial - static[:, None, :, 2] - 0.3).amin(-1))
    disks = env.rules.bg
    if disks.shape[1]:
        delta = points[:, :, None, :2] - disks[:, None, :, :]
        radial = torch.linalg.vector_norm(delta, dim=-1)
        gap = torch.minimum(gap, (radial - env.rules.radii[:, None, : disks.shape[1]] - 0.3).amin(-1))
    return gap.masked_fill(~alive, float("inf"))


def _peer_gap(points: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
    """存活追捕机到最近队友机体表面的三维间隙。接触半径 0.6 m。"""
    delta = points[:, :, None, :] - points[:, None, :, :]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    both = alive[:, :, None] & alive[:, None, :]
    eye = torch.eye(points.shape[1], device=points.device, dtype=torch.bool)
    distance = distance.masked_fill(~both | eye, float("inf"))
    return distance.amin(-1) - 0.6


def run_method(env, method: str, seeds: list[int], level: str) -> dict:
    device = env.device
    guidance = PursuerGuidance(method, env.n, device)
    env.reset(seeds=seeds)
    from parallel.training.aeg import LEVEL_SPEED

    horizontal, vertical = LEVEL_SPEED[level]
    env.evader_horizontal = torch.full((env.n,), horizontal, device=device)
    env.evader_vertical = torch.full((env.n,), vertical, device=device)
    guidance.reset()
    from parallel.examples.radar5_guidance import aim_points

    outcome = torch.zeros(env.n, dtype=torch.long, device=device)
    end_step = torch.full((env.n,), -1, device=device)
    min_height = torch.full((env.n,), float("inf"), device=device)
    min_target = torch.full((env.n,), float("inf"), device=device)
    min_obstacle = torch.full((env.n,), float("inf"), device=device)
    min_peer = torch.full((env.n,), float("inf"), device=device)
    ever_obstacle = torch.zeros(env.n, dtype=torch.bool, device=device)
    ever_peer = torch.zeros(env.n, dtype=torch.bool, device=device)
    ever_boundary = torch.zeros(env.n, dtype=torch.bool, device=device)
    ever_physical = torch.zeros(env.n, dtype=torch.bool, device=device)
    violation_steps = torch.zeros(env.n, device=device)
    open_decisions = torch.zeros(env.n, device=device)
    track_error_sum = torch.zeros(env.n, device=device)
    track_error_count = torch.zeros(env.n, device=device)
    command_delta_sum = torch.zeros(env.n, device=device)
    command_delta_count = torch.zeros(env.n, device=device)
    command_count = torch.zeros(env.n, device=device)
    intervene_count = torch.zeros(env.n, device=device)
    last_velocity = torch.zeros(env.n, 3, 3, device=device)
    have_last = torch.zeros(env.n, dtype=torch.bool, device=device)
    inference_seconds = 0.0
    inference_calls = 0
    track_hits = 0
    track_slots = 0
    team_visible_steps = 0
    open_env_steps = 0
    uav_visible_sum = 0.0
    living_uav_steps = 0
    dt = float(env.rules.settings["simulation"]["dt"])
    substeps = physics_substeps(dt)
    max_steps = int(env.rules.settings["task"]["max_episode_steps"])
    steps = 0
    while steps < max_steps and not bool((outcome != 0).all()):
        state = env.state()
        open_now = outcome == 0
        alive = ~env.disabled[:, 1:]
        if bool(open_now.any()):
            points = state[:, 1:, :3]
            target_distance = torch.linalg.vector_norm(points - state[:, :1, :3], dim=-1)
            target_distance = target_distance.masked_fill(~alive, float("inf"))
            min_target = torch.where(open_now, torch.minimum(min_target, target_distance.amin(-1)), min_target)
            obstacle_gap = _obstacle_gap(env, points, alive)
            peer_gap = _peer_gap(points, alive)
            min_obstacle = torch.where(open_now, torch.minimum(min_obstacle, obstacle_gap.amin(-1)), min_obstacle)
            min_peer = torch.where(open_now, torch.minimum(min_peer, peer_gap.amin(-1)), min_peer)
            near = ((obstacle_gap < 0.25) | (peer_gap < 0.25)).any(-1) & open_now
            violation_steps = violation_steps + near.float()
            open_decisions = open_decisions + open_now.float()
            aim = aim_points(env)
            error = torch.linalg.vector_norm(points - aim, dim=-1).masked_fill(~alive, 0.0)
            track_error_sum = track_error_sum + torch.where(open_now, error.sum(-1), torch.zeros_like(track_error_sum))
            track_error_count = track_error_count + torch.where(open_now, alive.float().sum(-1), torch.zeros_like(track_error_count))
        started = time.perf_counter()
        preferred, executed = guidance.propose(env)
        inference_seconds += time.perf_counter() - started
        inference_calls += 1
        if bool(open_now.any()):
            changed = torch.linalg.vector_norm(executed[..., :3] - preferred[..., :3], dim=-1)
            living = alive & open_now[:, None]
            intervene_count = intervene_count + (living & (changed > 0.05)).float().sum(-1)
            command_count = command_count + living.float().sum(-1)
            delta = torch.linalg.vector_norm(executed[..., :3] - last_velocity, dim=-1)
            fresh = have_last[:, None] & living
            command_delta_sum = command_delta_sum + torch.where(fresh, delta, torch.zeros_like(delta)).sum(-1)
            command_delta_count = command_delta_count + fresh.float().sum(-1)
            last_velocity = torch.where(open_now[:, None, None], executed[..., :3], last_velocity)
            have_last = have_last | open_now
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
            min_height = torch.minimum(min_height, info["state"][..., 2].amin(-1))
            ever_obstacle = ever_obstacle | (open_now & info["pursuer_obstacle"])
            ever_peer = ever_peer | (open_now & info["pursuer_peer"])
            ever_boundary = ever_boundary | (open_now & info["boundary_collision"])
            ever_physical = ever_physical | (open_now & info["physical_failure"])
            if env.mid360 is not None:
                alive = ~env.disabled[:, 1:]
                open_env = outcome == 0
                seeing = env.mid360.visible & alive & open_env[:, None]
                living = alive & open_env[:, None]
                team_visible_steps += int(seeing.any(-1).sum())
                open_env_steps += int(open_env.sum())
                uav_visible_sum += float(seeing.sum())
                living_uav_steps += int(living.sum())
                track_hits += int(env.mid360.valid.sum())
                track_slots += int(env.mid360.valid.numel())
            if bool((outcome != 0).all()):
                break
        if steps % (50 * substeps) < substeps:
            print(
                f"[baseline] {level} {method} step={steps} "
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
        "team_visibility_ratio": None if open_env_steps == 0 else team_visible_steps / open_env_steps,
        "uav_visibility_ratio": None if living_uav_steps == 0 else uav_visible_sum / living_uav_steps,
        "goal_rate": float((outcome == 6).float().mean()),
        "timeout_rate": float((outcome == 7).float().mean()),
        "mean_capture_seconds": float(capture_times.mean()) if int(captured.sum()) else None,
        "mean_goal_seconds": float(end_step[outcome == 6].float().mean() * dt) if int((outcome == 6).sum()) else None,
        "mean_episode_seconds": float(end_step[outcome != 0].float().mean() * dt) if int((outcome != 0).sum()) else None,
        "min_height": float(min_height.min()),
        "track_valid_rate": None if track_slots == 0 else track_hits / track_slots,
        "safety_completion_rate": float(safe.float().mean()),
        "safety_completions": int(safe.sum()),
        "min_target_distance_m": float(min_target.mean()),
        "min_obstacle_clearance_m": float(min_obstacle.mean()),
        "min_peer_clearance_m": float(min_peer.mean()),
        "violation_time_ratio": float((violation_steps.sum() / open_decisions.sum().clamp_min(1.0)).item()),
        "pursuer_obstacle_collision_rate": float(ever_obstacle.float().mean()),
        "peer_collision_rate": float(ever_peer.float().mean()),
        "boundary_violation_rate": float(ever_boundary.float().mean()),
        "physical_failure_rate": float(ever_physical.float().mean()),
        "mean_completion_seconds": float(end_step[safe].float().mean() * dt) if int(safe.sum()) else None,
        "mean_tracking_error_m": float((track_error_sum.sum() / track_error_count.sum().clamp_min(1.0)).item()),
        "mean_command_delta_m_s": float((command_delta_sum.sum() / command_delta_count.sum().clamp_min(1.0)).item()),
        "shield_intervention_rate": float((intervene_count.sum() / command_count.sum().clamp_min(1.0)).item()),
        "inference_ms_per_call": None if inference_calls == 0 else 1000.0 * inference_seconds / inference_calls,
        "inference_ms_per_env": None if inference_calls == 0 else 1000.0 * inference_seconds / inference_calls / env.n,
    }
    print(f"[baseline] {level} {method} {json.dumps(summary)}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["apf", "frpn", "orca", "cbf", "mpc"])
    parser.add_argument("--levels", nargs="+", default=["medium", "hard", "severe"])
    parser.add_argument("--perception", choices=("truth", "mid360"), default="mid360")
    parser.add_argument("--formation", choices=("stratified", "one_side"), default="one_side")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 1024:
        parser.error("--episodes must be 1..1024")
    app, env = _build(
        args.episodes, args.seed, args.output,
        None if args.perception == "truth" else "mid360",
        None if args.formation == "stratified" else args.formation,
    )
    seeds = list(range(args.seed, args.seed + args.episodes))
    try:
        report = {
            "episodes": args.episodes,
            "seed_start": args.seed,
            "decision_dt": 0.2,
            "capture_step": "one 0.2 s decision; mean_capture_steps counts decisions until capture",
            "flight_mode": "free_3d",
            "capture": "3D swept contact between the evader and any living pursuer",
            "goal": "evader inside the 3D goal ball and no failure",
            "evader": "goal_avoid at the three reinforcement-learning AEG levels",
            "levels_m_s": {"medium": [1.46, 0.84], "hard": [1.52, 0.88], "severe": [1.72, 1.00]},
            "spawn": "handoff triangle on the goal side of the evader, 8-10 m, initially visible; cylinders replace the five buildings" if args.formation == "one_side" else "peg stratified",
            "visibility": "team_visibility_ratio is the fraction of steps in which at least one living pursuer has geometric line of sight; uav_visibility_ratio is the fraction of living pursuer-steps with line of sight. Cylinders occlude.",
            "teacher_metrics": {
                "safety_completion_rate": "capture without a pursuer obstacle hit, pursuer-pursuer contact, boundary hit, or physical failure. Capture contact itself is not a violation. This is the teacher-selection score; capture_rate is the old success definition.",
                "min_target_distance_m": "mean over episodes of the minimum 3D distance from a living pursuer to the evader",
                "violation_time_ratio": "fraction of open decisions in which a living pursuer is within 0.25 m of an obstacle surface or a teammate body",
                "pursuer_obstacle_collision_rate": "fraction of episodes in which a pursuer touches a cylinder or moving disk",
                "peer_collision_rate": "fraction of episodes in which two pursuers touch",
                "mean_completion_seconds": "mean duration of safety completions",
                "mean_tracking_error_m": "mean distance from living pursuers to their own aim point",
                "mean_command_delta_m_s": "mean change of executed velocity between decisions",
                "shield_intervention_rate": "fraction of living-pursuer decisions whose executed speed differs from the intent by more than 0.05 m/s",
                "inference_ms_per_call": "wall time of one guidance call covering all parallel episodes",
                "inference_ms_per_env": "that call time divided by the episode count",
            },
            "perception": "per-pursuer MID-360 track with smoothed velocity, coast limit and teammate track sharing; no track searches the goal; cylinders occlude" if args.perception == "mid360" else "simulator truth",
            "bounds_half_extent_m": [10.5, 13.0],
            "obstacles": "16 static cylinders and 3 dynamic obstacles. A crashed aircraft is disabled. One pursuer crashing does not end the episode.",
            "guidance": "APF, FRPN, ORCA, CBF-QP and receding-horizon MPC each propose a velocity. The issued command of every method then passes the same brake half-space shield. Obstacle geometry and the target point both come from each pursuer's MID-360 track. Unseen cylinders are ignored. Tracked cylinders use a 0.55 m assumed radius.",
            "aircraft_collision": "3D body contact disables both aircraft; evader-pursuer contact is capture",
            "termination": "capture, evader goal, timeout, evader crash, or every pursuer crashed. One pursuer crashing only disables that pursuer.",
            "levels": {},
        }
        for level in args.levels:
            report["levels"][level] = {"horizontal_m_s": report["levels_m_s"][level][0], "vertical_m_s": report["levels_m_s"][level][1], "methods": {}}
            for method in args.methods:
                started = time.time()
                summary = run_method(env, method, seeds, level)
                summary["seconds"] = time.time() - started
                report["levels"][level]["methods"][method] = summary
        (args.output / "summary.json").write_text(json.dumps(report, indent=2))
        print(f"[baseline] wrote {args.output / 'summary.json'}", flush=True)
    except BaseException:
        (args.output / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        env.close()
        app.close()


if __name__ == "__main__":
    main()
