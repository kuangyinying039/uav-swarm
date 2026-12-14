# 多机 SITL 可视化：圆柱世界 + 逃逸机 + 地面站

## 你要的三件事

| 需求 | 做法 |
| --- | --- |
| 逃逸机也是无人机 | 第 4 架 `px4_0` 为真 `x500`；`evader_odom_bridge` 把它的里程计发成 `/sage/target_track` |
| 看见障碍 | 使用 `sage_cylinders` 世界（16 静柱 + 3 动柱）；一键脚本会安装到 `~/.simulation-gazebo/worlds/` |
| 更好看轨迹 / 切视野 | 开 **QGroundControl** 看地图与航迹；Gazebo 用鼠标改视角 |

## 一键（含圆柱世界 + 四机 + 可选地面站）

```bash
# 先停旧的
bash /srv/data/projects/kyy/xieton/repro/configurable-pursuit/ros2_bridge/scripts/run_multi_sitl_all.sh --stop

# 启动（含策略）
bash /srv/data/projects/kyy/xieton/repro/configurable-pursuit/ros2_bridge/scripts/run_multi_sitl_all.sh --with-qgc
```

首次加 `--with-qgc` 会下载 `~/QGroundControl.AppImage`（需联网）。

## Gazebo 里怎么看

1. 确认 Entity 树里有静态/动态圆柱模型和多架 `x500_*`。没有圆柱 → 世界仍是 `default`，看 `~/sage-runs/multi-sitl/px4_1.log`。
2. **滚轮**缩放，**中键**平移，**右键**旋转。
3. 点选某架飞机，属性面板可跟视角。
4. 世界默认相机大致从南侧俯看场地（`sage_cylinders.sdf` 里 `gui/camera`）。

## QGroundControl（地面站）

- 作用：多机列表、飞控状态、**轨迹/航迹**比空白 Gazebo 好用得多。
- 连接：SITL 默认往 **UDP 14550** 发 MAVLink；QGC 一般自动连上。
- 多机：左侧 Vehicle 切换 `px4` 各实例（系统 ID 2/3/4/1 对应 `-i 1/2/3/0`）。
- 若没飞机：Application Settings → Comm Links → 添加 UDP 14550。

仅开地面站、仿真已在跑时：

```bash
chmod +x ~/QGroundControl.AppImage
~/QGroundControl.AppImage
```
