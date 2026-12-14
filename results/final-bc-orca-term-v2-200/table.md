# 全算法终评

- episodes/level/method: **200**
- seed_start: `4000000`
- max_decision_steps: `320`
- max_episode_steps: `3200`
- perception: `mid360`
- formation: `one_side`

| level | method | capture_rate | evader_collisions | all_pursuers_crashed | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | bc_orca | 0.670 | 2 | 0 | 61.5 | 34 | 30 | 0.175 | 0.000 |
| hard | bc_orca | 0.660 | 5 | 0 | 71.1 | 34 | 27 | 0.145 | 0.010 |
| severe | bc_orca | 0.475 | 3 | 0 | 70.5 | 12 | 85 | 0.170 | 0.000 |
