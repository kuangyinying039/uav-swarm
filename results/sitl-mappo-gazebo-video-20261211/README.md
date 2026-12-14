# MAPPO 多机 SITL 录像（2026-12-11）

## 栈
- PX4 SITL ×4（px4_1/2/3 追捕 + px4_0 逃逸）
- Gazebo `sage_cylinders`（16 静态 + 3 动态柱）
- QGroundControl v4.4.4（UDP 14550）
- MAPPO：`results/mappo-bc-rl/export/policy_mean_command.ts`

## 主视频
- `gazebo_mappo_side_top_full.mp4`：侧上方视角（东南高位），约 60 s
- 终局：`EPISODE END reason=captured outcome=1 capture_id=2`

## 备选
- `gazebo_mappo_full_episode.mp4`：含 GUI 侧栏整窗；该局为 `all_pursuers_crashed`

## 日志
- `offboard.log` / `evader_offboard.log` / `launch.log`
