# 全算法终评

- episodes/level/method: **200**
- seed_start: `4000000`
- max_decision_steps: `320`
- max_episode_steps: `3200`
- perception: `mid360`
- formation: `one_side`

| level | method | capture_rate | evader_collisions | all_pursuers_crashed | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | mappo | 0.710 | 1 | 0 | 65.0 | 26 | 31 | 0.140 | 0.015 |
| hard | mappo | 0.675 | 4 | 1 | 59.8 | 24 | 36 | 0.165 | 0.000 |
| severe | mappo | 0.690 | 4 | 0 | 69.2 | 35 | 19 | 0.170 | 0.000 |
