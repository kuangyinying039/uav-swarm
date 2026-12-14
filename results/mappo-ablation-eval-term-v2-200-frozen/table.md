# MAPPO 消融终评（新终局口径）

- episodes/level/method: **200**
- seed_start: `4000000`
- perception: `mid360`
- formation: `one_side`

| level | method | capture_rate | evader_collisions | all_pursuers_crashed | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | full | 0.795 | 2 | 0 | 58.8 | 21 | 18 | 0.100 | 0.005 |
| medium | full_safety_off | 0.730 | 2 | 47 | 39.8 | 0 | 3 | 0.690 | 0.175 |
| medium | pure | 0.385 | 2 | 0 | 25.6 | 51 | 70 | 0.150 | 0.000 |
| medium | no_hetero | 0.545 | 3 | 0 | 83.6 | 55 | 32 | 0.185 | 0.000 |
| medium | no_bc | 0.360 | 3 | 0 | 22.1 | 16 | 109 | 0.090 | 0.000 |
| medium | no_epn | 0.685 | 2 | 0 | 66.1 | 42 | 18 | 0.200 | 0.000 |
| medium | no_aeg | 0.795 | 3 | 0 | 59.5 | 25 | 13 | 0.110 | 0.000 |
| medium | no_safety | 0.750 | 2 | 34 | 37.6 | 4 | 8 | 0.640 | 0.075 |
| hard | full | 0.710 | 3 | 0 | 66.4 | 35 | 19 | 0.150 | 0.000 |
| hard | full_safety_off | 0.710 | 3 | 53 | 44.6 | 0 | 2 | 0.710 | 0.220 |
| hard | pure | 0.390 | 1 | 0 | 25.6 | 22 | 99 | 0.140 | 0.000 |
| hard | no_hetero | 0.545 | 3 | 0 | 73.9 | 56 | 32 | 0.135 | 0.000 |
| hard | no_bc | 0.420 | 1 | 0 | 22.5 | 0 | 115 | 0.095 | 0.000 |
| hard | no_epn | 0.785 | 2 | 0 | 49.1 | 29 | 10 | 0.095 | 0.000 |
| hard | no_aeg | 0.780 | 6 | 0 | 64.1 | 23 | 15 | 0.125 | 0.005 |
| hard | no_safety | 0.755 | 2 | 35 | 36.2 | 5 | 5 | 0.620 | 0.075 |
| severe | full | 0.665 | 2 | 0 | 56.1 | 20 | 44 | 0.130 | 0.000 |
| severe | full_safety_off | 0.750 | 2 | 47 | 52.8 | 0 | 0 | 0.680 | 0.210 |
| severe | pure | 0.385 | 4 | 0 | 26.9 | 48 | 70 | 0.130 | 0.000 |
| severe | no_hetero | 0.460 | 2 | 0 | 72.6 | 82 | 21 | 0.165 | 0.000 |
| severe | no_bc | 0.400 | 1 | 0 | 21.9 | 55 | 64 | 0.155 | 0.000 |
| severe | no_epn | 0.685 | 3 | 0 | 53.6 | 37 | 21 | 0.185 | 0.000 |
| severe | no_aeg | 0.705 | 4 | 0 | 60.2 | 41 | 12 | 0.115 | 0.000 |
| severe | no_safety | 0.715 | 3 | 40 | 34.1 | 8 | 6 | 0.660 | 0.090 |
