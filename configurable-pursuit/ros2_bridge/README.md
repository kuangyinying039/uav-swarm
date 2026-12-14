# ROS2 + PX4 Offboard bridge (single-UAV)

Mirrors the simulation decision hold: **50 Hz** timer, policy + shield every **10 ticks (0.2 s)**, hold `executed` between decisions.

This package is intentionally light and does **not** import Isaac Sim. Core logic can dry-run without `rclpy`.

## Modules

| File | Role |
| --- | --- |
| `offboard_fsm.py` | PRESTREAM → OFFBOARD → ARM → TAKEOFF → RUN_POLICY / HOLD / LAND |
| `policy_loop.py` | 0.2 s decision hold + velocity shield |
| `policy_offboard_node.py` | ROS2 node wiring FSM + policy |
| `fake_target_node.py` | Fake `/sage/target_track` (+ optional obstacles) |
| `scene_publisher_node.py` | Layout-driven target + cylinder obstacles + peer slots |
| `multi_policy_offboard_node.py` | 3× pursuer Offboard under `/px4_N/...` namespaces |
| `evader_odom_bridge.py` | Real `px4_0` x500 → `/sage/target_track` |
| `scripts/run_multi_sitl_all.sh` | One-shot 4-UAV + sage_cylinders + optional QGC |
| `gazebo/sage_cylinders.sdf` | Gazebo world: 16 static + 3 dynamic cylinders |
| `gazebo/sage_cylinders.json` | Fixed layout / spawns / shield cylinders |
| `scripts/run_isaac_full_policy.sh` | Isaac 3v1+obstacles MAPPO smoke |
| `scripts/launch_gz_sage_world.sh` | Start `sage_cylinders` world |
| `scripts/launch_px4_multi_sitl.sh` | Multi-vehicle PX4 SITL notes/skeleton |
| `frames.py` | ENU ↔ NED |
| `scripts/sitl_preflight_check.sh` | Workstation preflight |

## Quick commands

```bash
cd configurable-pursuit
export PYTHONPATH=$PWD:$PYTHONPATH
./ros2_bridge/scripts/sitl_preflight_check.sh

python -m ros2_bridge.policy_offboard_node --dry-run-fsm
python -m ros2_bridge.fake_target_node --dry-run

# With ROS 2 + PX4 SITL (see docs/SITL_CHECKLIST.md):
python -m ros2_bridge.fake_target_node --mode hover_ahead --ahead-m 5 --height-m 2
python -m ros2_bridge.policy_offboard_node --auto-start --no-policy   # first
python -m ros2_bridge.policy_offboard_node --auto-start --torchscript /path/policy_mean_command.ts
```

Docs: [`docs/SITL_CHECKLIST.md`](../../docs/SITL_CHECKLIST.md), [`docs/SIM2REAL_SINGLE_UAV.md`](../../docs/SIM2REAL_SINGLE_UAV.md).
