# 全算法终评

- episodes/level/method: **200**
- seed_start: `4000000`
- max_decision_steps: `320`
- max_episode_steps: `3200`
- perception: `mid360`
- formation: `one_side`

| level | method | capture_rate | evader_collisions | all_pursuers_crashed | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | mappo | 0.750 | 3 | 0 | 58.0 | 10 | 36 | 0.105 | 0.000 |
| hard | mappo | 0.790 | 5 | 0 | 58.6 | 25 | 9 | 0.120 | 0.005 |
| severe | mappo | 0.620 | 3 | 0 | 57.7 | 32 | 40 | 0.190 | 0.000 |
