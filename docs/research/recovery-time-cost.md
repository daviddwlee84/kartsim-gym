# How much time did the longer hold cost?

[Recovery](../learn/recovery.md) · [256 ms pilot](transfer-feedback.md) · [Replications](feedback-replication.md) · [512 ms comparison](feedback-duration.md)

**The median race took 0.432 s longer among the 11 pairs that finished strictly
at both durations.** Eight slowed down and three sped up. The mean difference
was +1.187 s, influenced by a +7.872 s change on `beach_R03` for seed 281.
All three faster races came from seed 282. These are differences in total race
time, not measurements of how long the driver took to regain control.

## Which races count?

R37 reuses the R28 width-256 drivers and the ten R29 development directions
from R34–R36. The original runs used JS `6c631c8`, stock kart 0, reset 999 and
32 ms decisions. They repeated command 399 for decisions 400–407 or 400–415,
then resumed live control or the donor's time-indexed tape. A strict finish
required a stock replay and zero automatic rescues. R37 checks the archived
records, not a new replay. No training, selection of a new checkpoint, change
of split or access to reserved roads was needed.

- **Coverage:** Of 30 seed–direction combinations, 24 changed at 256 ms and
  25 at 512 ms. One donor was too short at both durations; five and four
  holds respectively were no-ops. Only 281 on `mine_R06` changed exclusively
  at 512 ms. It did not finish strictly. Compare coverage on the 24 that
  changed at **both** durations.
- **Deadline:** A strict live finish is on time if its decision count is at
  most the unmodified donor's, even if the donor did not finish. On-time
  coverage fell from 8/24 to 4/24. All four losses were late finishes, with
  no new on-time gains. No frozen arm finished strictly on time. The original
  512 ms gate still fails for seed 281.
- **Time:** Eventual strict live coverage was 12/24 at each duration, but
  only 11 finished strictly twice. One gained a finish, one lost a finish and
  11 had neither. Use the recorded finish seconds (checked against 16 ms
  ticks), not decision counts, and subtract **512 ms race time minus 256 ms
  race time**. Never impute a time for a missing or assisted finish.

| Seed | Matched | On time 256 → 512 | Eventual 256 → 512 | Timed | Slower / faster | Mean Δ (s) | Median Δ (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 281 | 6 | 2 → 0 | 2 → 3 | 2 | 2 / 0 | +4.712 | +4.712 |
| 282 | 9 | 3 → 3 | 5 → 5 | 5 | 2 / 3 | −0.269 | −0.096 |
| 283 | 9 | 3 → 1 | 5 → 4 | 4 | 4 / 0 | +1.244 | +0.792 |
| Pooled | 24 | 8 → 4 | 12 → 12 | 11 | 8 / 3 | +1.187 | +0.432 |

## Road by road

Cells give Δ in seconds and the deadline result at 256 → 512 ms. **On** and
**late** are both strict finishes. **None** means neither was strict; a dash
means the pair was outside the changed intersection. Road means weight each
timed seed equally.

| Direction | 281 | 282 | 283 | Mean Δ (s) |
|---|---|---|---|---:|
| `beach_R03` | +7.872 on → late | −1.552 on → on | +2.976 on → late | +3.099 |
| `park_R01` | +1.552 on → late | +0.528 late → late | +1.152 on → on | +1.077 |
| `china_R13` | — | none | none | — |
| `wkc_R06` | — | −0.096 on → on | +0.416 late → late | +0.160 |
| `china_R02_rvs` | gained late | none | — | — |
| `desert_R04` | — | −0.448 on → on | +0.432 on → late | −0.008 |
| `mine_R02` | none | none | lost late | — |
| `mine_R06` | — | none | none | — |
| `moonhill_R04` | none | +0.224 late → late | none | +0.224 |
| `forest_R03` | none | — | none | — |

The new strict finish on `china_R02_rvs` came 161 decisions after the
original deadline. The lost `mine_R02` finish had been 349 decisions late.
Neither changed on-time coverage. On `desert_R04` seed 283 went from nine
decisions early to five late despite a nearly zero road mean across seeds.

**Frozen tape censoring:** `mine_R06` for 282 and `forest_R03` for 283 ran
out of commands without a terminal state at both durations. `mine_R06` for
283 did so only at 256 ms. These three versus two unresolved tapes are not
frozen losses. None supplied a live-only win.

**Decision:** Keep deadline coverage, eventual coverage and paired times
separate. Only five directions contribute times, with different numbers of
seeds. The pooled mean weights pairs, not roads. Conditioning on two strict
finishes removes both coverage changes and all double failures. The same
roads recur across seeds; these are not independent new roads or an estimate
of the time cost across all 24 interventions.

## Reproduce offline

Use the private `transfer-feedback-r34`, `feedback-replication-r35` and
`feedback-duration-r36` archives under `runs/`, including plans, summaries
and action tapes. The R36 summary SHA256 is
`45bf5d5ac25880ebf6d76221c37ec47698e5ac4816e47e19d81a03dd95e374d5`.
The audit checks the linked plans, both durations' scores, donor identity,
tape hashes, interventions and rescue counters, then recomputes the R36
intersection, directional contrasts and gate before timing. It does not load
weights or start a simulator. Use an existing temporary directory and a fresh
output directory.

```bash
export TMPDIR=$PWD/runs/r22-tmp UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_recovery_time_cost.py tests/test_feedback_duration.py::test_duration_comparison_uses_only_matched_effective_cases
just recovery-time-cost --out runs/recovery-time-cost-local
```

The recorded audit used 1.26 CPU seconds before summary serialization
(40 s cap), 3.30 s wall time including the launcher, zero simulator starts
and zero training updates. The output includes measured CPU time, so its
hash varies across runs. Recorded summary SHA256:
`1a221af2df136f34d1e9460de97db6bfc1366ddc0abc1ac4722a35d53fc363bd`.

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
