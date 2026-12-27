# Can training prevalence correct early wall warnings?

[Recovery](../learn/recovery.md) · [Original live warnings](live-wall-trigger.md) · [Student trajectories](student-state-labels.md)

R58 sampled equal numbers of positive and negative frames, but fewer than
2% of eligible training frames were positive. All 18 first alarms came too
early for the 16-decision horizon. We keep the three detectors frozen and
change only the rule that converts their scores into a warning.

## Adjust the odds before driving

For each held seed, reconstruct the ten original training histories. Exclude
that student and all `village_R03` trajectories. Recount positive and
negative frames using the original rule: the current frame must be clear and
the next 16 observations must exist in the same pre-rescue history. A positive
frame has a wall flag somewhere in that future window. Check counts and input
hashes against R58. No test result enters the correction.

For a raw score `s`, with `P` positive and `N` negative training frames,
use the following adjustment and keep the decision threshold at 0.5:

```text
adjusted = s × P / (s × P + (1 − s) × N)
```

This multiplies the balanced odds by `P / N`. It is equivalent to requiring
an original score of at least `N / (P + N)`. With one positive for every 49
negatives, that is 0.98. The formula assumes the score represents balanced
class odds and that only the class proportions change. Neither assumption is
guaranteed across roads or over the first approach in a race. This is a
prior adjustment, not proof of calibrated probabilities.

## Is a timely first crossing possible?

After scoring, reconstruct the original and adjusted alarms on each
unassisted history. Let `w` be the original first wall observation. A hit
requires the first crossing to occur at indices `w − 16` through `w − 1`.
Compare the maximum score in that window with the maximum at earlier
indices. A fixed threshold can work on this history only if the timely peak
is **strictly higher** than every earlier score. On a tie the earlier
crossing wins. If there are no earlier indices, a crossing in the available
window is possible.

This check uses future information for diagnosis only. It does not choose a
threshold. A different threshold could be needed on each history, so the
number of individually feasible histories is an upper bound, not an
achievable count for one shared threshold. A monotone odds correction
cannot reorder a history's peaks.

## Driving test

Run the R58 Student, Reactive and adjusted Predictive arms for the same
three seeds and six source roads. Use JS `6c631c8`, kart 0 and reset 999.
Predictive can trigger only once, before the first wall flag. Reactive
triggers on the first flag. Both interventions use the same road-specific
teacher for eight decisions (256 ms), then return control to the student.
Score alert timing against Student, never against the resulting assisted
trajectory. Require both controls and all original trigger times to match
R58 and every new run to replay on stock JS.

Require more timely alarms than R58 **and** its driving gate: at least two
changed, released, rescue-free target gains over both controls, with no lost
strict Student finishes on the other five roads. These are previously
inspected races, not blind tests or unaided student recovery.

## Results: four timely warnings, one additional finish

**The adjustment improved timing but did not pass the driving test.** On
`village_R03` all three warnings were timely, yet only seed 282 finished.
On the other roads the adjusted driver retained all 14 existing strict
finishes. It intervened much less often than the original detector.

| Predictive rule | Timely | Too early | Missed | Target strict /3 | Other strict /15 |
|---|---:|---:|---:|---:|---:|
| R58 balanced score | 0 | 18 | 0 | 1 | 12 |
| R59 adjusted odds | 4 | 1 | 13 | 1 | 14 |

Four of five emitted warnings were timely, but only **4 of 18** first wall
approaches were flagged on time. All 18 unassisted starts had a wall flag.
The lone early alarm, 21 decisions before contact on `forest_R05` (281),
changed no command. On `forest_R02` (281) the timely warning changed one
command and retained a strict finish. The remaining 13 non-target starts
never triggered, including the two `village_R04` finishes lost in R58.

### Target road

| Student seed | Equivalent raw cutoff (rounded) | Trigger | First flag | Lead | Commands changed /8 | Assisted outcome |
|---|---:|---:|---:|---:|---:|---|
| 281 | 0.980495 | 116 | 121 | 160 ms | 6 | `noProgress` |
| 282 | 0.981230 | 109 | 119 | 320 ms | 5 | 136.768 s, strict |
| 283 | 0.982106 | 112 | 121 | 288 ms | 8 | `noProgress` |

The first flag occurred at the same decision in each assisted run as in
its unmodified control. For 282 the student resumed at decision 117, two
decisions before the flag, then drove another 4,157 decisions. This was
the **same student and start** that finished with different timing in R57
and R58, not a second independent success. Both controls failed on all
three target starts. Across six roads, Student, Reactive and adjusted
Predictive finished strictly in 14, 13 and 15 of 18 starts respectively.

### Why not just search for a better threshold?

In **10 of 18** histories the highest score in the warning window was no
higher than an earlier peak. This accounts for the early alarm and nine of
the 13 misses. No fixed first-crossing threshold on these frozen scores
could have warned on time in those histories. The other four misses had a
higher timely peak, but it fell below the training-derived cutoff. The
individual feasibility bound is therefore 8/18, including all three target
starts. It says nothing about more expressive temporal detectors or whether
intervening on an accurately predicted contact improves the race.

All 36 control runs and all 18 R58 alarm times matched. Stock JS replay
verified all 54 runs (267,856 decisions; 45 finishes and nine `noProgress`).
The study used 195.52 CPU seconds including children, with no retraining.
Local summary SHA256:
`169b623f9b7ed9a9f3b731c28b31d98ecbe88b8c2ceba9b8a770180b8b70ae1d`.

## Which starts changed outcome?

**R59 kept two rescue-free Student finishes that R58 lost.** Pair the 18 starts
by seed and road, counting each once per comparison. Replays add no starts.
Student drove unassisted. Each first threshold crossing triggered a teacher
handoff, but the teacher could choose the same commands as Student on those
states. R58 triggered on all 18 starts and changed at
least one command on 14 (46 commands total). R59 triggered on five and
changed commands on four (20 total). The other 13 had no warning.

Each cell counts starts by **rescue-free finish** in the two arms.

| First arm | Second arm | Both | First only | Second only | Neither |
|---|---|---:|---:|---:|---:|
| Student | R58 | 12 | 2 | 1 | 3 |
| Student | R59 | 14 | 0 | 1 | 3 |
| R58 | R59 | 13 | 0 | 2 | 3 |

The two R59-only finishes against R58 were `village_R04` seeds 281 and
282. R59 stayed silent on both. Both versions gained the same single
`village_R03` finish over Student (282), short of the required two. All
three arms still recorded the first wall flag at decision 119 on that start.

**Warning timing is a separate outcome.** Apply the post hoc 16–32 window
inclusive to the same 18 unassisted first flags, assuming the reported
pre-rescue matches hold. R59 scores a hit on `forest_R05` (281) with a
lead of 21 despite changing no command. The three target leads (5, 10 and
9) are late. The published 1–16 result for `forest_R02` (281) leaves open
whether its lead was exactly 16, the only overlap.
All 13 silent starts count as misses. That gives 1–2 hits for R59 versus
[2–8 for R58](live-wall-trigger.md), a difference of **−7 to 0 hits**
(R59 minus R58). These paired results cannot establish why a driver
finished or predict performance on new starts.

## Reproduce offline

Requires the private R58 detector archive, its R55 and R57 inputs, original
checkpoints and the prepared JS workspace. One Torch thread, one JS worker
at a time, 360 CPU seconds including children. Use a fresh output directory.

```bash
just wall-prior-control --out runs/wall-prior-control-local
just test tests/test_wall_prior_control.py tests/test_live_wall_trigger.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
