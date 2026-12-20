# Does closer steering imitation mean more finishes?

[Paired students](source-distill.md) · [Demonstration bank](verified-teachers.md) · [Imitation and KL](../learn/imitation.md)

**The agreement ranking reverses when the reference changes.** Single-teacher
students disagreed less on Eight 141's states. Multi-teacher students disagreed
less on the full bank, yet completed fewer demonstrated roads without a rescue.
Neither agreement score establishes how well a student drives on its own.

## Compare identical inputs

Use all six frozen R25 students, not newly selected checkpoints. For each
teacher trajectory, present every pre-action state to both students in each
seed pair. Compare the greedy steering choice and the complete five-head
command against the recorded teacher. A joint mismatch counts once even if
multiple heads differ. The audit uses no simulator starts or optimization.

- **Common teacher:** Eight 141 drove all five demonstrated roads. Both recipes
  used its examples, but with different sampling frequencies.
- **All teachers:** include all 14 eligible trajectories from the same five
  roads. The single-teacher recipe never trained on the other teachers' states.
  These states are not equally novel to the two recipes.

Each student sees 26,493 common and 75,154 total states. The common states are
a subset, not an additional split. Pooling below weights every decision equally;
it counts the same states once per student seed. These are training-bank
measurements, not independent validation examples.

| Reference | Decisions per arm | Steering mismatches, single | Steering mismatches, multi | Joint mismatches, single | Joint mismatches, multi |
|---|---:|---:|---:|---:|---:|
| Eight 141 | 79,479 | 3,351 (4.22%) | 12,397 (15.60%) | 8,792 (11.06%) | 26,897 (33.84%) |
| Full bank | 225,462 | 47,674 (21.15%) | 31,830 (14.12%) | 115,784 (51.35%) | 69,951 (31.03%) |

## Compare with independent driving

The following counts use archived autonomous zero-rescue finishes on the five
demonstrated roads. The original [eight-source score](source-distill.md#results)
also includes the three roads without demonstrations. No student had a strict
finish on those three roads.

| Seed | Single /5 | Multi /5 | Common steering misses, single / multi | Full-bank steering misses, single / multi |
|---|---:|---:|---:|---:|
| 251 | 5 | 4 | 1,111 / 4,115 | 16,177 / 10,507 |
| 252 | 4 | 5 | 1,113 / 4,114 | 15,718 / 10,619 |
| 253 | 5 | 3 | 1,127 / 4,168 | 15,779 / 10,704 |

On `desert_R02`, Single 252 missed 256 of 5,326 common steering choices and
failed to finish strictly. Multi 252 missed 856 and finished strictly. The
opposite finish ordering occurred in the other two pairs. Replay-state
agreement does not measure the effect of acting on a new state distribution,
and this observation does not identify any one command as the cause.

## Reproduce offline

Use the exact `runs/source-distill-r25` and `runs/verified-teachers-r25`
archives. The tool verifies digests, teacher commands, student weights, counts
by road and teacher, and the archived source-score grid. Use a fresh output.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_source_agreement.py
just source-agreement --out runs/source-agreement-local
```

The original run used 1.66 CPU seconds. After adding per-road count checks,
the 2.66-second recount reproduced all 30 student–road records and every pair
summary. Runtime is not a reproducibility criterion.

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
