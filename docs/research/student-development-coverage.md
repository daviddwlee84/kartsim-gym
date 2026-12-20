# How far do the frozen students get across all 59 development directions?

[Evaluation](../learn/evaluation.md) · [Two-panel audit](panel-shift.md) · [Student training](source-width.md) · [Development folds](fold-drive.md)

The same three students finished without rescue in 17/30 starts on the first
ten directions but only 6/30 on the second ten. Instead of choosing another
small panel, R68 scores every direction in the existing development set.

## One record per driver and direction

Keep the original R28 width-256 checkpoints (seeds 281, 282 and 283), their
normalization and greedy policy. Use JS `6c631c8`, official starts, stock kart
0 and reset 999. No retraining, teacher assistance, command holds, input
masking or selection by outcome. The gate requires every student to finish
every direction without an automatic rescue.

- Reuse 30 unmodified Live controls from [R64](transfer-wall-response.md) and
  30 from [R66](wall-response-replication.md). Verify the model and road
  hashes, action tapes, rescue counters and R67 endpoints. Do not count
  intervention branches or repeat a control as a new start.
- Freeze the remaining 39 directions before driving. Run each student on
  each direction once and replay every new tape on stock JS, including
  failures. Reject missing or duplicate driver–direction pairs.
- The resulting 177 starts cover **59 previously inspected development
  directions**, not 177 independent layouts. The 16 training road IDs and
  their track bytes are excluded. The sealed reserve is not used. These
  checks do not certify the absence of shared road segments.

## How to read the scores

A standard finish may include automatic rescues. A strict finish may not.
Count rescue events separately, including those in failed runs. The raw
rate gives every direction one vote. For the proxy-weighted rate, average
successes within each of the 51 revised proxy groups, then average those
group means equally. The weakest fold is the minimum of the five within-fold
proxy means, not the lowest rate among individual directions. These are fixed
evaluation groups, not five rounds of model fitting. The catalog code is a
stratification label, not an independently verified difficulty scale.

## Results: 66 strict finishes in 177 starts

**None of the three students finished every direction.** All three finished
16 directions without rescue. Two students did so on another eight and only
one did so on two. On the remaining **33 of 59 directions**, none recorded a
strict finish. The union of 26 directions is not the coverage of one driver.

| Seed | Standard /59 | Strict /59 | Rescue events | Standard proxy mean | Strict proxy mean | Weakest strict fold |
|---|---:|---:|---:|---:|---:|---|
| 281 | 23 | 22 | 42 | 39.22% | 37.25% | 5: 22.22% |
| 282 | 26 | 21 | 34 | 46.41% | 36.60% | 4: 26.67% |
| 283 | 25 | 23 | 36 | 43.14% | 39.22% | 5: 33.33% |

Seed 282 had the most standard finishes but the fewest strict finishes.
Across seeds there were 74 finishes (eight assisted), 66 `noProgress`,
24 `fell` and 13 `stuck` outcomes. The 112 rescue events include events on
runs that never finished.

| Catalog code | Directions | Starts | Standard finishes | Strict finishes |
|---|---:|---:|---:|---:|
| 2 | 12 | 36 | 19 | 19 |
| 3 | 27 | 81 | 37 | 34 |
| 4 | 16 | 48 | 16 | 13 |
| 5 | 3 | 9 | 2 | 0 |
| 6 | 1 | 3 | 0 | 0 |

Codes 5 and 6 cover only four directions. No strict finish was observed on
them; repeated seeds do not enlarge the number of layouts. The first two
panels contributed 17/30 and 6/30 strict finishes. The other 39 directions
contributed 43/117, bringing the full raw strict rate to 37.29%.

All 117 new runs matched stock JS replay over 380,441 decisions. The full
record, including the 60 verified controls, spans 585,133 decisions. The new
work used 458.96 CPU seconds including children (336.59 s elapsed). Local
summary SHA256:
`2050066e97cb2f35235c665ce789bebdd81f4375e23d00bc4726cfd7b8c724e4`.

## Reproduce offline

Requires the private development workspaces, R28 checkpoints and verified
R64, R66 and R67 records. Use a fresh output directory, one Torch thread and
one JS worker at a time. The new work has a 720 CPU-second limit including
children. Prior studies' costs are not charged again.

```bash
just student-development-coverage --out runs/student-development-coverage-local
just test tests/test_student_development_coverage.py tests/test_panel_shift.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
