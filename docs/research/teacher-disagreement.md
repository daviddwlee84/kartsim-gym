# Where do the two source teachers disagree?

[Demonstrations](teacher-gaps.md) · [Student fit](gap-fit.md) · [Imitation and KL](../learn/imitation.md)

Eight 141 and Sixteen 151 chose different complete commands on **89.24%**
of the same 30,332 observations. They disagreed about steering on 33.46%
and drift on only 0.36%. A five-head mismatch is not a steering error, and a
button press need not affect the car.

## Paired observations

Use exactly the five Eight 141 trajectories and one Sixteen 151 trajectory
used by the [extended students](gap-student.md), not the full multi-teacher
bank. These are training sources. Check the archived weights, training records,
track hashes, simulator pin `6c631c8`, demonstrations and commands. Recompute
every recorded donor logit exactly, then give both actors each same pre-action
state using their own frozen normalization. Neither policy drives a new race.
No sampling, tuning or evaluation-road labels enter this diagnostic.

Every table entry after the number of decisions is a percentage of decisions
with a different greedy choice. Joint counts a decision once if **any** head
differs. Head counts overlap. A decision-weighted rate pools counts; an equal-road
rate averages the individual road rates without weighting longer trajectories more.

| Donor and road | Decisions | Joint | Steer | Accel | Drift | Booster | Exceed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eight `village_R01` | 4,306 | 88.39 | 33.63 | 17.12 | 0.07 | 46.05 | 60.80 |
| Eight `forest_R02` | 5,890 | 89.86 | 34.47 | 21.12 | 0.07 | 51.82 | 58.73 |
| Eight `village_R04` | 4,977 | 87.12 | 31.77 | 22.60 | 0.08 | 41.47 | 55.76 |
| Eight `desert_R02` | 5,326 | 91.48 | 35.24 | 30.92 | 0.41 | 47.07 | 58.51 |
| Eight `forest_R05` | 5,994 | 88.54 | 33.50 | 21.84 | 0.27 | 45.15 | 54.29 |
| Sixteen `village_R03` | 3,839 | 89.95 | 31.41 | 18.62 | 1.59 | 46.13 | 59.76 |
| Eight, pooled | 26,493 | 89.13 | 33.76 | 22.88 | 0.18 | 46.47 | 57.46 |
| Eight, equal roads | 26,493 | 89.08 | 33.72 | 22.72 | 0.18 | 46.31 | 57.62 |
| Both, pooled | 30,332 | 89.24 | 33.46 | 22.34 | 0.36 | 46.43 | 57.75 |
| Both, equal roads | 30,332 | 89.22 | 33.34 | 22.04 | 0.41 | 46.28 | 57.97 |

Sixteen has only one donor road, so its pooled and equal-road rates coincide.
Donor and road are confounded. The new road's joint rate lies within the range
on the original five. This comparison does not show that the teachers issued
contradictory training labels for identical inputs: only one teacher supplied
each label. Nor does it identify the better action or show why the students
failed. To measure consequences, change one head while keeping live feedback.

## Reproduce offline

Use the original R14 and R15 actor and scoring archives, the prepared fold
workspace, and the frozen R25 and R26 demonstration banks. Run with one CPU
thread, no new simulation or training. The local pass used 1.41 CPU seconds
against a 30-second limit. Summary SHA256:
`ac574847f5475bbd88a6f245cf5620cbc5ed0e3a74ee1cfdc493b10fa2246a93`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_teacher_disagreement.py
just teacher-disagreement --out runs/teacher-disagreement-local
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
