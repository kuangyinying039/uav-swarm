# 全算法终评

- episodes/level/method: **200**
- seed_start: `4000000`
- max_decision_steps: `320`
- max_episode_steps: `3200`
- perception: `mid360`
- formation: `one_side`

| level | method | capture_rate | evader_collisions | all_pursuers_crashed | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | mappo | 0.780 | 1 | 0 | 56.4 | 16 | 25 | 0.120 | 0.000 |
| hard | mappo | 0.755 | 4 | 0 | 58.4 | 13 | 32 | 0.115 | 0.000 |
| severe | mappo | 0.750 | 2 | 0 | 63.3 | 29 | 18 | 0.190 | 0.000 |
