# 全算法终评

- episodes/level/method: **200**
- seed_start: `4000000`
- perception: `mid360`
- formation: `one_side`

| level | method | capture_rate | collision_rate | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | full | 0.780 | 0.135 | 60.0 | 11 | 5 | 0.130 | 0.000 |
| medium | full_safety_off | 0.280 | 0.675 | 29.9 | 3 | 6 | 0.680 | 0.145 |
| medium | pure | 0.315 | 0.110 | 25.1 | 23 | 92 | 0.105 | 0.000 |
| medium | no_hetero | 0.525 | 0.225 | 74.8 | 32 | 18 | 0.215 | 0.000 |
| hard | full | 0.680 | 0.180 | 60.7 | 19 | 8 | 0.160 | 0.000 |
| hard | full_safety_off | 0.255 | 0.710 | 29.3 | 3 | 3 | 0.710 | 0.165 |
| hard | pure | 0.400 | 0.155 | 26.4 | 41 | 48 | 0.145 | 0.000 |
| severe | full | 0.665 | 0.130 | 64.7 | 30 | 11 | 0.120 | 0.000 |
| severe | full_safety_off | 0.320 | 0.660 | 37.2 | 1 | 3 | 0.665 | 0.150 |
| severe | pure | 0.330 | 0.185 | 23.6 | 40 | 57 | 0.175 | 0.000 |
