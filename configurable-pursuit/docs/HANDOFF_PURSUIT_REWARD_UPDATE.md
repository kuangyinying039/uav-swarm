# 追逃奖励改进交接

## 当前提交内容

本次更新修改了追捕侧共享势函数和决策奖励。

- 接近势由指数衰减改为反比例衰减，远距离仍有梯度。
- 绝对距离惩罚改为相邻决策之间的距离进展奖励。
- 统一 MAPPO 文档中的捕获定义。当前实现要求两架存活追捕机同时进入捕获半径。
- 增加奖励函数回归测试和算法审计说明。

## 文件入口

- `parallel/env/radar5_contract.py`
- `parallel/training/mappo.py`
- `test_pursuit_reward.py`
- `docs/PURSUIT_ALGORITHM_AUDIT.md`

## 接收后的验证步骤

在带 PyTorch、Isaac Sim 或 Gazebo 依赖的环境中运行：

```powershell
python -m unittest test_pursuit_reward.py test_training_contracts.py
python -m py_compile parallel/env/radar5_contract.py parallel/training/mappo.py
```

然后使用同一批种子进行三组消融：原始奖励、只替换接近势、同时替换接近势和距离进展项。每组记录捕获率、平均捕获步数、超时率、碰撞率、最小机间距和最小障碍间隙。

## 注意事项

本次参数 `APPROACH_SCALE=8.0` 和 `DISTANCE_PROGRESS_WEIGHT=0.5` 是按当前奖励尺度给出的初始值，尚未经过完整仿真对照。若捕获率提升但碰撞率上升，优先降低距离进展权重或提高安全屏蔽器的作用范围。若远距离追捕仍缺少方向性，再检查观测中的速度和目标相对位置是否被策略实际使用。
