# Does live control still help when the input hold doubles?

[Original experiment](transfer-feedback.md) · [Two replications](feedback-replication.md) · [Recovery](../learn/recovery.md)

## Frozen comparison

Use the same three width-256 actors (281, 282 and 283) and ten [development
directions](width-transfer.md) as R34–R35. These directions were outside the
recorded training proxies, not hidden from the researchers. No training,
checkpoint selection, new routes or reserved layouts enter this comparison.

Use JS `6c631c8`, stock kart 0, reset 999 and greedy decisions every 32 ms.
Repeat command 399 for decisions 400–415 instead of 400–407. At decision 416,
resume either live inference or the unmodified sequence at its original time
index. This is a 512 ms input hold, not a persistent delay queue. Verify the
same unmodified donor records and tape hashes across durations. Match applied
commands, observations, progress and rescue history through release between
branches. Independently replay every finish on stock JS.

## How to count a recovery

- Report all ten directions for each actor. Keep short and unchanged holds
  outside the effective denominator. Repeating the same ten roads across
  three actors does not give thirty independent road samples.
- A strict finish is a replayed finish with zero automatic rescues. Compare
  strict finishes by the original donor decision count, inclusive. A tape
  that ends without a terminal state is censored, not a frozen failure.
  A live-only win requires a strict live finish by the deadline and a
  non-censored frozen outcome without a strict finish. Count eventual live
  finishes separately.
- For the 512 ms test, require at least one live-only strict win and no
  frozen-only strict win **in every seed**. To compare durations, intersect
  the changed directions within each seed before counting gains and losses.
  A direction that becomes effective only after the longer hold is not a
  loss or gain in that matched comparison.

## Results

**Doubling the hold cut on-time strict finishes from 8 to 4 on the same 24
changed student–road pairs. Eventual strict finishes stayed at 12.** The
512 ms gate failed because seed 281 had no on-time live-only win. The other
two seeds passed. This is evidence of a timing cost under this particular
hold, not evidence that the controller always recovers given more time.

| Seed | Changed /10 at 512 ms | Short | No-op | On-time live / frozen | Frozen censored | Eventual live |
|---|---:|---:|---:|---:|---:|---:|
| 281 | 7 | 1 | 2 | 0 / 0 | 0 | 3 |
| 282 | 9 | 0 | 1 | 3 / 0 | 1 | 5 |
| 283 | 9 | 0 | 1 | 1 / 0 | 1 | 4 |
| Total | 25/30 | 1 | 4 | 4 / 0 | 2 | 12 |

`mine_R06` for seed 281 changed only with the longer hold. It did not finish
strictly and is excluded only from the matched-duration comparison below.
Both censored 512 ms tapes are unresolved, not terminal losses. None of the
four live-only wins relied on a censored tape.

| Seed | Changed at both durations | On-time live, 256 → 512 ms | Eventual live, 256 → 512 ms |
|---|---:|---:|---:|
| 281 | 6 | 2 → 0 | 2 → 3 |
| 282 | 9 | 3 → 3 | 5 → 5 |
| 283 | 9 | 3 → 1 | 5 → 4 |
| Total | 24 | 8 → 4 | 12 → 12 |

The four on-time losses were `beach_R03` and `park_R01` for 281 and
`beach_R03` and `desert_R04` for 283. All four finished strictly later. The
unchanged eventual total hides a gain on `china_R02_rvs` for 281 and a loss
on `mine_R02` for 283. There were no on-time frozen strict finishes at either
duration. Three frozen tapes were censored at 256 ms and two at 512 ms.

The new runs used 88 starts including controls, 237,615 decisions and 36
verified finishes with 176,080 replayed commands. CPU time was 432.24 seconds
including children. Reference summary SHA256:
`45bf5d5ac25880ebf6d76221c37ec47698e5ac4816e47e19d81a03dd95e374d5`.

## Reproduce offline

Requires the recorded R34 and R35 inputs (`runs/transfer-feedback-r34` and
`runs/feedback-replication-r35`), the R29 evaluation retry, original R28
actors and a prepared offline JS workspace. Run one worker at a time with one
Torch thread, under a combined 750 CPU-second budget including children.
Choose a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_feedback_duration.py tests/test_feedback_replication.py tests/test_transfer_feedback.py
just feedback-duration --out runs/feedback-duration-local
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
