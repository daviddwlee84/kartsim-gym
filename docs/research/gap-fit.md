# Did the student learn anything from the extra trajectory?

[One more road](gap-student.md) · [Reference-dependent agreement](source-agreement.md) · [Imitation and KL](../learn/imitation.md)

**All three pairs improved on the training trajectory; none finished the road.**
The [driving test](gap-student.md#results) failed. This follow-up measures what
changed on fixed inputs. It does not replace the driving test.

## Same states, nine frozen actors

Use all 3,839 pre-action states from Sixteen 151's [verified `village_R03`
run](teacher-gaps.md). Recheck hashes, simulator pin, eligibility and greedy
teacher labels. Feed the same states to each R25 single-teacher parent and both
of its R26 continuations. Use their frozen normalization, no simulator starts,
no training and no checkpoint selection. The extended models trained on samples
from this trajectory; this is not a held-out test.

For each state compute KL(teacher || student) averaged over the five categorical
heads. A joint miss is one decision with at least one different greedy head.
The fit check requires lower mean KL **and** fewer joint misses than rehearsal
for each seed. A tie on either measure fails. The parent is a reference, not
the paired control. All counts below refer to the same 3,839 states per row.

| Parent seed | Actor | Mean KL | Joint misses | Steering misses |
|---|---|---:|---:|---:|
| 251 | Parent | 0.21067 | 3,406 | 1,185 |
| 251 | Rehearsal | 0.21456 | 3,406 | 1,182 |
| 251 | Extended | 0.07475 | 2,543 | 882 |
| 252 | Parent | 0.21394 | 3,440 | 1,198 |
| 252 | Rehearsal | 0.21676 | 3,442 | 1,206 |
| 252 | Extended | 0.07599 | 2,559 | 870 |
| 253 | Parent | 0.20984 | 3,421 | 1,189 |
| 253 | Rehearsal | 0.21241 | 3,410 | 1,186 |
| 253 | Extended | 0.07294 | 2,532 | 844 |

Averaged over the three seeds, KL fell from 0.21458 to 0.07456. Joint misses
fell from 10,258 to 7,634 out of 11,517 comparisons per arm. These are repeated
measurements of **one** trajectory. Even after continuation, about two thirds
of complete commands differed. All nine models first disagreed with the donor
at decision zero. That does not establish that the first command caused the
failure. Nor can this audit distinguish insufficient optimization, model
capacity, conflicting demonstrations or drift on student-generated states.

## Reproduce offline

The private inputs are `runs/gap-student-r26`, `runs/teacher-gaps-r26` and
`runs/source-distill-r25`. The local audit used one Torch thread and 0.85 CPU
seconds. Reference summary SHA256:
`c011c4b59e73a193ec3aed699c2f52c73e89f7c8576dfb267a5aeaa30ef3464d`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_gap_fit.py
just gap-fit --out runs/gap-fit-local
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
