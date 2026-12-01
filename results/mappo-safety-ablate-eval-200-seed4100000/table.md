# 全算法终评

- episodes/level/method: **200**
- seed_start: `4100000`
- perception: `mid360`
- formation: `one_side`

| level | method | capture_rate | collision_rate | mean_capture_steps | timeouts | goals | obstacle_coll_rate | peer_coll_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | full | 0.630 | 0.225 | 70.0 | 21 | 8 | 0.210 | 0.005 |
| medium | full_safety_off | 0.255 | 0.730 | 33.7 | 0 | 3 | 0.725 | 0.095 |
| hard | full | 0.685 | 0.205 | 71.0 | 18 | 2 | 0.195 | 0.000 |
| hard | full_safety_off | 0.210 | 0.750 | 36.9 | 3 | 5 | 0.745 | 0.150 |
| severe | full | 0.555 | 0.260 | 73.3 | 28 | 5 | 0.235 | 0.000 |
| severe | full_safety_off | 0.200 | 0.755 | 37.1 | 0 | 8 | 0.745 | 0.145 |
