# 全算法终评

- episodes/level/method: **200**
- seed_start: `4000000`
- max_decision_steps: `—`
- max_episode_steps: `—`
- perception: `mid360`
- formation: `one_side`

| level | method | capture_rate | evader_collisions | all_pursuers_crashed | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | full | 0.755 | 3 | 0 | 60.5 | 20 | 25 | 0.115 | 0.000 |
| medium | full_safety_off | 0.760 | 2 | 44 | 41.5 | 1 | 0 | 0.700 | 0.210 |
| medium | pure | 0.345 | 4 | 0 | 23.2 | 14 | 113 | 0.125 | 0.000 |
| medium | no_hetero | 0.480 | 4 | 0 | 80.3 | 43 | 57 | 0.245 | 0.005 |
| medium | no_bc | 0.395 | 3 | 0 | 23.2 | 34 | 84 | 0.130 | 0.000 |
| medium | no_epn | 0.730 | 2 | 0 | 53.1 | 41 | 10 | 0.145 | 0.000 |
| medium | no_aeg | 0.770 | 3 | 0 | 71.3 | 32 | 11 | 0.120 | 0.000 |
| medium | no_safety | 0.740 | 2 | 38 | 35.5 | 5 | 7 | 0.630 | 0.090 |
| hard | full | 0.725 | 3 | 1 | 59.9 | 36 | 14 | 0.210 | 0.005 |
| hard | full_safety_off | 0.670 | 2 | 59 | 45.8 | 0 | 4 | 0.700 | 0.230 |
| hard | pure | 0.400 | 2 | 0 | 24.7 | 27 | 90 | 0.135 | 0.000 |
| hard | no_hetero | 0.485 | 2 | 0 | 74.3 | 42 | 59 | 0.215 | 0.000 |
| hard | no_bc | 0.385 | 1 | 0 | 21.5 | 1 | 120 | 0.105 | 0.000 |
| hard | no_epn | 0.760 | 4 | 0 | 55.4 | 32 | 12 | 0.105 | 0.000 |
| hard | no_aeg | 0.715 | 4 | 0 | 59.0 | 20 | 33 | 0.170 | 0.000 |
| hard | no_safety | 0.745 | 2 | 37 | 35.3 | 2 | 9 | 0.645 | 0.055 |
| severe | full | 0.820 | 4 | 1 | 71.9 | 18 | 9 | 0.145 | 0.000 |
| severe | full_safety_off | 0.740 | 1 | 44 | 42.3 | 2 | 2 | 0.675 | 0.215 |
| severe | pure | 0.385 | 3 | 0 | 27.8 | 46 | 74 | 0.125 | 0.000 |
| severe | no_hetero | 0.490 | 2 | 0 | 70.1 | 46 | 53 | 0.190 | 0.000 |
| severe | no_bc | 0.370 | 3 | 0 | 21.1 | 28 | 95 | 0.110 | 0.000 |
| severe | no_epn | 0.730 | 1 | 0 | 61.8 | 45 | 6 | 0.140 | 0.005 |
| severe | no_aeg | 0.730 | 2 | 1 | 71.4 | 33 | 16 | 0.190 | 0.000 |
| severe | no_safety | 0.755 | 2 | 35 | 42.6 | 3 | 7 | 0.620 | 0.100 |
