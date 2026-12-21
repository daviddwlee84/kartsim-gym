# Does backing up at first wall contact help?

[Recovery](../learn/recovery.md) · [Shared failures](shared-dnf-clusters.md) · [Student census](student-development-coverage.md)

**No race finished in either arm.** Back improved short-term progress in
8 of 44 comparable pairs but lost 21.02 m on average. This makes a useful
comparison dataset, not a reason to make reversing the default.

## Match the state before changing the command

Use all 18 R70 development directions on which none of nine drivers finished.
Reproduce all 54 R68 controls for the frozen R28 width-256 Student seeds
281–283, including commands, progress, outcome and rescue history. Run stock
JS `6c631c8`, practice kart 0, official starts and reset 999. No new training.

Live drives unchanged. Back acts on the first pre-action `wall_contact`
flag, sets only acceleration to Back for 16 decisions (512 ms), then returns
control. Verify identical prefixes through contact and compare each change
to the proposal on that same observation. All 54 starts triggered, changed
commands and resumed normal driving (837 direct edits). The finish test
requires a rescue-free conversion on two distinct directions.

For the local comparison, take Back minus Live route progress averaged over
offsets 81–96 after contact, ending 3.072 seconds after the cut. Require both
arms to complete the window without rescue from reset through that point.
Four pairs were too short and six had assistance. Neither missing outcome is
imputed as zero. These 44 pairs cover 17 directions, not 44 independent roads.

## Outcomes

| Arm | Starts | Finished | noProgress | Fell | Stuck | Rescue events |
|---|---:|---:|---:|---:|---:|---:|
| Live | 54 | 0 | 35 | 12 | 7 | 52 |
| Back | 54 | 0 | 31 | 16 | 7 | 56 |

| Seed | Comparable | Positive | Mean difference (m) | Median (m) |
|---|---:|---:|---:|---:|
| 281 | 14 | 5 | −14.23 | −3.20 |
| 282 | 16 | 1 | −27.17 | −23.93 |
| 283 | 14 | 2 | −20.77 | −18.87 |
| All | 44 | 8 | −21.02 | −18.37 |

As a descriptive check, four gains reached 5 m, while 29 losses reached
5 m. `forest_R03` gained 12.92 m and 18.42 m on seeds 281 and 283. Neither
finished. Paired outcomes answer what the tested pulse changed in this
simulator; they cannot establish whether a different maneuver would work.
Keep the pre-action features and both outcomes for testing selective use.

## Reproduce offline

Requires the private R68–R70 inputs and prepared development roads. All
108 races matched stock replay across 200,043 decisions. Cost: 305.43 CPU
seconds including children (540 s limit), 211.42 s elapsed. Summary SHA256:
`828e4f1358a7a4490b8872aa88fc1484a6dad0300faafa34d59f77ef0c426736`.

```bash
just wall-counterfactual --out runs/wall-counterfactual-local
just test tests/test_wall_counterfactual.py tests/test_transfer_wall_response.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
