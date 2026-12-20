# Can the Sixteen teachers demonstrate more roads?

[Imitation](../learn/imitation.md) · [Sixth source](teacher-gaps.md) · [Development split](width-transfer.md)

## Why these eight roads?

The six-road student already inherits the 16-road training history of one
of its teachers. Eight of those roads were not in its demonstration bank.
Adding examples from them does not require opening a new evaluation road.
It does change what the student can practise directly.

## Admission rule

Freeze the three original R15 Sixteen actors (seeds 151, 152 and 153) and
all eight additional roads before driving. Check the complete 16-road set
and file hashes against the R29 exclusion list and verify that the ten
development directions are disjoint by ID and hash. These checks do not
certify geometry independence or a researcher-blind split.

Drive once per actor and road from the official start with greedy actions,
stock kart 0, JS `6c631c8`, reset 999. Read rescue counters for every run.
Replay every finish on stock JS. Only a zero-rescue finish with matching
commands, final progress, outcome and time can supply a demonstration.
Check that every pre-action state and its teacher logits reproduce the
recorded greedy choice. Keep failed or assisted runs in the denominator.

Choose the **lowest eligible seed** per road, never the fastest finish.
Require at least two distinct new sources before training. A successful
teacher does not count as a successful student.

## Results: four additional sources

All 12 finishes in 24 starts replayed on stock JS. Eleven were rescue-free.
Ten runs ended in `noProgress` and two in `stuck`. There were seven rescue
events: two in the assisted Beach finish and five in the three Mine failures.
The four selected trajectories supply 19,871 pre-action examples, not
19,871 independent trials.

| Training direction | Sixteen 151 | Sixteen 152 | Sixteen 153 | Selected seed | Examples |
|---|---:|---:|---:|---:|---:|
| `beach_R01` | 188.560 s, assisted | 161.456 s | 179.440 s | 152 | 5,046 |
| `castle_R01` | noProgress | noProgress | noProgress | — | 0 |
| `factory_R01` | noProgress | stuck | noProgress | — | 0 |
| `gold_R01` | 153.248 s | 162.000 s | 160.064 s | 151 | 4,789 |
| `jurassic_R01` | noProgress | stuck | noProgress | — | 0 |
| `mechanic_R01` | 174.400 s | 170.128 s | 175.536 s | 151 | 5,450 |
| `mine_R01` | noProgress | noProgress | noProgress | — | 0 |
| `moonhill_R01` | 146.752 s | 141.104 s | 139.280 s | 151 | 4,586 |

The gate for [the ten-road student comparison](expanded-student.md) passed.
On Mechanic and Moonhill the rule
kept a slower teacher even though faster verified alternatives existed.
The resulting bank favours roads already solved by these teachers; it does
not represent all eight additions. The run used 79.65 CPU seconds including
children. Local summary SHA256:
`23af5cf64536761a3f880f3ef3d33f772bda6a70f17e90d43b77c7159dfaba16`.

## Reproduce offline

Requires the private R15 training and score archives, R29 registration,
prepared source workspace and the same simulator pin. One Torch thread,
one JS worker at a time, 240 CPU seconds including children. Use a fresh
directory. No weights or raw demonstrations are included here.

```bash
just expanded-teachers --out runs/expanded-teachers-local
just test tests/test_expanded_teachers.py tests/test_verified_teachers.py
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
