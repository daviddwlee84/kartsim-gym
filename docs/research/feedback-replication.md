# Does the input-hold result repeat across students?

[First hold experiment](transfer-feedback.md) · [Frozen student panel](width-transfer.md) · [Recovery](../learn/recovery.md)

## Replication contract

Keep the [R34 pilot](transfer-feedback.md) separate. Its first registered
width-256 actor (281) is not another replication. Test both remaining frozen
[R28](source-width.md) actors, 282 and 283, without selection or training.
Use all ten R29 development directions, two per fold. These are outside the
recorded training proxies of both teachers but already known to researchers.
Repeating a direction across actors does not make it an independent road.
No reserved layouts enter this study.

Use stock practice kart 0, official JS starts, KartSim `6c631c8`, reset 999
and greedy control. Require each unmodified start to match the R29 archived
outcome, step count, time and rescue events, including full tape digests for
finishes. The two arms share the donor history through decision 399, then
repeat command 399 at decisions 400–407 (256 ms). At 408, either act from
the live observation or resume the donor commands at the original index.
Check applied commands, observations, progress and rescue history through
release. Replay all finishes on stock JS.

Count strict finishes (verified with zero rescues) by each donor's original
decision count. Report the full start count, short starts, unchanged holds,
changed holds and exhausted tapes. A frozen tape that ends before termination
is censored and cannot supply a live-only win. Eventual live finishes after
the deadline are separate. **Each** replication needs a live-only strict gain
and no frozen-only strict gain. This compares controllers after one disturbance;
it does not require retaining every originally successful drive. Report those
losses separately.

## Results

**Both replications passed the paired feedback gate.** For each seed, three
of nine changed holds led to a strict live finish by the original deadline
and none to a strict frozen finish. All six live-only wins were against a
terminal frozen failure, not an exhausted tape. The two replications used
the same ten directions, not twenty independent roads.

| Seed | Changed / starts | Short | Unchanged | Live strict by deadline | Frozen strict by deadline | Frozen censored | Live strict eventually |
|---|---:|---:|---:|---:|---:|---:|---:|
| 281 (R34 pilot) | 6/10 | 1 | 3 | 2/6 | 0/6 | 0 | 2/6 |
| 282 | 9/10 | 0 | 1 | 3/9 | 0/9 | 1 | 5/9 |
| 283 | 9/10 | 0 | 1 | 3/9 | 0/9 | 2 | 5/9 |

- **282:** Live beat the frozen commands on `beach_R03`, `wkc_R06` and
  `desert_R04`. `park_R01` finished late. `china_R02_rvs` lost its original
  strict finish. `moonhill_R04` went from an original `noProgress` at 1,387
  decisions to a strict live finish in 4,635 decisions, **not** a win by the
  common deadline. The `mine_R02` live finish needed two rescues. `forest_R03`
  was unchanged and `mine_R06` exhausted its frozen tape.
- **283:** Live beat the frozen commands on `beach_R03`, `park_R01` and
  `desert_R04`. `wkc_R06` and `mine_R02` finished late. `china_R02_rvs` was
  unchanged. Frozen tapes ended without a terminal on `mine_R06` and
  `forest_R03`.

Among changed holds, each replication retained 3/5 original strict finishes
by the deadline. The two additional eventual finishes per seed do not increase
that count. An input hold is not a collision or a continuously delayed control
queue. This evidence supports reacting to updated observations after this
specific disturbance, not universal recovery, learning during a race or
performance on a researcher-blind test.

The two new runs used 60 starts including controls, 159,492 decisions and
25 verified finishes with 121,692 replayed commands. Combined CPU time was
292.46 seconds including children. Reference summary SHA256:
`748418795161eb604fb188f097c7f0f2141201104b9fe5bcded3052c905aa0e5`.

## Reproduce offline

Requires the private `runs/transfer-feedback-r34` pilot, the complete R29
retry and the [original inputs](transfer-feedback.md#reproduce-offline).
Use one Torch thread and one JS worker at a time, with a combined CPU limit
of 540 seconds including children. Use a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_feedback_replication.py tests/test_transfer_feedback.py
just feedback-replication --out runs/feedback-replication-local
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
