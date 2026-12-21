# Who adds more coverage as the third teacher?

[Evaluation](../learn/evaluation.md) · [Nine-driver coverage](coverage-complement.md) · [Student census](student-development-coverage.md)

**On the 39 development directions outside the original panels, a third PPO
added 2.22 directions on average; a Student added 1.33.** This measures the
opportunity to obtain at least one rescue-free demonstration per direction.
It does not measure how well a new model could learn from those demonstrations.

## Compare equal numbers of teachers

[R69](coverage-complement.md) compared the union of six PPO drivers with
three Students. R80 asks a different question with the same 531 endpoints.
Verify every result against the R68 Student census and the R15 PPO records
with the R20 rescue recount, pinned to JS `6c631c8`. No new training, driving,
road selection or sealed evaluation. Keep the original 20 development
directions separate from the other 39, whose family totals were already known.

Start with one Eight and one Sixteen (seeds 151–153 in each family). For
each of the nine pairs, count directions where neither finished without a
rescue. On these gaps, count the strict finishes of each candidate separately:
three Students (281–283) or the other four PPO drivers. Average within each
candidate pool, then give every starting pair equal weight. The same trio can
occur from multiple starting pairs; these are not independent replications.

Require the Student addition to average at least one more direction than PPO,
beat PPO on at least six of nine pairs, and keep a positive mean difference
after dropping each fold in turn. Only the 39-direction comparison decides.

## Results

| Partition | Mean covered by two | Student gain | PPO gain | Student minus PPO | Pairs favoring Student |
|---|---:|---:|---:|---:|---:|
| Remaining 39 | 18.00 | 1.33 | 2.22 | −0.89 | 1/9 |
| Original 20 | 9.22 | 0.93 | 1.06 | −0.13 | 2/9 |

The only positive pair on the 39 was Eight 153 with Sixteen 153. Together
they covered 20. The Students added 2, 1 and 1 directions; the other PPO
drivers added 3, 0, 1 and 1. The difference in means was just 1/12 of a
direction. Selecting each pool's best candidate would answer a different question.

| Omitted fold | Directions left | Student minus PPO |
|---|---:|---:|
| 1 | 31 | −0.31 |
| 2 | 31 | −0.89 |
| 3 | 31 | −0.78 |
| 4 | 30 | −0.78 |
| 5 | 33 | −0.80 |

**Decision:** do not prioritize cross-family distillation solely to increase
coverage with these checkpoints. The nine-driver pool still lacks a strict
finish on 23 directions. Finding demonstrations on those roads would change
what the pool can teach. Equal teacher counts do not equalize training budgets,
and a union of successful roads is not a single driver.

## Reproduce offline

Use the verified R69 archive and its private inputs. The recount used 1.15 CPU
seconds (30 s limit). Summary SHA256:
`b70774c52976bb8fdb8db4392eba5685e06423b07e73b74de35c6c1012901e57`.

```bash
just third-teacher-value --out runs/third-teacher-value-local
just test tests/test_third_teacher_value.py tests/test_coverage_complement.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
