# MAPPO multi-seed compare (term-v2, 200×3, seed_start=4000000)

| label | medium | hard | severe | avg | goal_avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| seed41-baseline(final-rl-term-v2) | 0.780 | 0.765 | 0.790 | 0.778 | 0.047 |
| seed42 | 0.750 | 0.790 | 0.620 | 0.720 | 0.142 |
| seed43 | 0.780 | 0.755 | 0.750 | 0.762 | 0.125 |
| seed44 | 0.710 | 0.675 | 0.690 | 0.692 | 0.143 |
| paper-pre-rebuild(ref-only) | 0.795 | 0.830 | 0.805 | 0.810 | — |

Best trainable row: **seed41-baseline(final-rl-term-v2)** avg=0.778
Checkpoint: `/srv/data/projects/kyy/xieton/repro/results/mappo-bc-rl/mappo_eval.pt`
