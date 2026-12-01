# 全算法终评

- episodes/level/method: **200**
- seed_start: `4000000`
- perception: `mid360`
- formation: `one_side`

| level | method | capture_rate | evader_collisions | all_pursuers_crashed | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | mappo | 0.780 | 1 | 1 | 54.6 | 32 | 9 | 0.125 | 0.000 |
| medium | matd3 | 0.660 | 3 | 1 | 65.8 | 45 | 19 | 0.160 | 0.000 |
| hard | mappo | 0.765 | 4 | 0 | 64.6 | 34 | 9 | 0.145 | 0.000 |
| hard | matd3 | 0.680 | 5 | 0 | 61.3 | 29 | 28 | 0.165 | 0.000 |
| severe | mappo | 0.790 | 2 | 0 | 64.2 | 28 | 10 | 0.165 | 0.010 |
| severe | matd3 | 0.565 | 2 | 1 | 61.1 | 36 | 46 | 0.195 | 0.000 |
