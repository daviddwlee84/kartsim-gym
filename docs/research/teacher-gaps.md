# Can other teachers fill the missing source roads?

[Original demonstration bank](verified-teachers.md) · [Source-scale experiment](source-scale.md) · [Student results](source-distill.md)

**One of the three gaps yielded a new demonstration.** Sixteen 151 finished
`village_R03` in 122.832 s (3,839 decisions) without an automatic rescue.
The other two roads had no finishes, even allowing rescues. This extends the
bank from five to six source directions, not the coverage of a single driver.

## Fixed grid

Use every road without a demonstration in the frozen R25 bank and every final
R15 Eight and Sixteen actor, training seeds 151–153. These six independent
scratch runs each used 5,242,880 learner decisions. All three roads were
training sources for every actor. Verify the original registrations, exports,
road hashes and simulator pin before driving. Freeze all 18 combinations,
with no replacement or checkpoint selection. No evaluation or reserve road
is driven for labels. A downstream student inherits the teacher lineage;
Sixteen trained on eight additional roads.

Use greedy official starts, JS `6c631c8`, reset seed 999 and practice kart 0.
Count actual automatic section rescues on every run. Replay finishes on stock
JS, requiring the same commands, time, progress and outcome. Keep aligned
pre-action states and logits only for zero-rescue finishes, and check every
label against its action tape.

| Source | Finished | noProgress | stuck | fell | Rescue events |
|---|---:|---:|---:|---:|---:|
| `village_R03` | 1 | 5 | 0 | 0 | 0 |
| `desert_R01` | 0 | 0 | 0 | 6 | 18 |
| `forest_R04` | 0 | 1 | 1 | 4 | 12 |

All ten `fell` runs recorded three rescues each. This does not identify a
physical fall location. The remaining failures recorded none. A successful
teacher trajectory does not prove that a student can reproduce it.

## Reproduce offline

Use the prepared fold workspace, original R15 training and score archives,
and the digest-locked R25 bank. Keep all bundles, arrays and tapes private.
One worker used 43.94 CPU seconds for 48,173 decisions plus verification
(180 s allowance). The reference summary SHA256 is
`2f956f372422ce7dba5c9d26dc52126cb4e77afbcff9a93f5dc7d6286d452af6`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_teacher_gaps.py tests/test_verified_teachers.py
just teacher-gaps --out runs/teacher-gaps-local
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
