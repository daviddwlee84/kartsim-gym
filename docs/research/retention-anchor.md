# Can a student learn one road without forgetting the others?

[Imitation and KL](../learn/imitation.md) · [R28 mixed students](source-width.md) · [Gradient projection](conflict-projection.md)

## What the anchor protects

[Gradient projection](conflict-projection.md) produced one new strict finish
on `village_R03`, but the same student lost `desert_R02`. Instead of changing
how the mixed student trains from scratch, R40 starts with the **unprojected
R28 checkpoints**, not the projected students. Can it adapt to the target while preserving its own
action distributions on the other five roads?

For each seed (281, 282, 283), clone the same verified R28 width-256 mixed
checkpoint twice. Keep its observation normalization and critic fixed. Give
each actor a fresh Adam optimizer, 256 updates at 0.0001 and the same draws
with replacement (Torch generator seed `40000 + seed`). Score only the final
weights. Each update contains 40 draws per road:

- **Adapt:** sum `KL(target teacher || student)` on the 40 target states
  and divide by **240**, not 40. The other 200 rows contribute no gradient.
- **Anchor:** keep that exact term and add the sum of `KL(frozen R28 parent ||
  student)` on the 200 auxiliary states, also divided by **240**. The parent
  never follows the updated student. Both terms average the five action heads.

That is 10,240 target draws and 51,200 auxiliary draws per student, not that
many distinct states. The target is the R26 `sixteen-151` demonstration
(3,839 states). The auxiliary states come from the R25 `eight-141` training
trajectories on `village_R01`, `forest_R02`, `village_R04`, `desert_R02`
and `forest_R05` (26,493 states). Their original teacher logits are **not**
the anchor. No evaluation states, handoffs or new roads enter training.

## What counts as retention?

Run all nine actors autonomously from the official start on the six training
roads, using greedy actions, JS `6c631c8`, kart 0 and reset seed 999. Check
the rescue counter and replay every finish on stock JS, matching actions,
time, progress and outcome. **Strict** means a finish with zero rescues.

For **each** seed, the anchored student must gain a strict target finish over
its parent and keep every strict road of **both** its parent and the adapt-only
student. A different win cannot offset a lost road. Matching adapt-only on
the target is sufficient if the parent failed there. Lower teacher KL alone
never passes the gate. Target KL is the mean over all 3,839 recorded teacher
states and five heads. Joint misses count each state once if any greedy head
differs from the teacher. Both describe training fit, not driving performance.

## Results: two target gains, one failed retention check

**The gate failed.** Seeds 281 and 283 gained strict target finishes and
retained every strict road of both baselines. Seed 282 did neither. The
columns below use **parent / adapt / anchor** order.

| Seed | Target KL | Joint misses / 3,839 | Other strict / 5 | Anchored target | Gate |
|---|---|---|---|---|---|
| 281 | 0.024059 / 0.006200 / 0.014843 | 1,537 / 916 / 1,300 | 4 / 5 / 5 | 118.256 s, strict | Pass |
| 282 | 0.024495 / 0.006290 / 0.014873 | 1,574 / 911 / 1,305 | 5 / 4 / 4 | `noProgress`, 942 decisions | Fail |
| 283 | 0.024509 / 0.006280 / 0.014933 | 1,569 / 878 / 1,284 | 5 / 5 / 5 | 128.912 s, strict | Pass |

Neither baseline finished the target (0/3 each). Adapt-only had the lowest
teacher KL and fewest joint misses in every seed, yet only the anchored
students finished the target (2/3). Better fit to the recorded trajectory
was not enough to predict what happened under closed-loop control.

**Why the road identities matter:** both seed 282 students went 4/5 strict
elsewhere. Adapt-only stopped on `desert_R02`; the anchor recovered that road
but needed one rescue to finish `forest_R05` in 194.192 s. Both the parent
and adapt-only finished `forest_R05` unaided. Seed 281 moved in the opposite
direction: both students finished that road unaided where the parent needed a
rescue. Aggregating over seeds hides both changes.

| Group | Finishes / 18 | Strict / 18 | Other strict / 15 | Strict target / 3 |
|---|---:|---:|---:|---:|
| R28 parent | 15 | 14 | 14 | 0 |
| Adapt only | 14 | 14 | 14 | 0 |
| Anchor | 17 | 16 | 14 | 2 |

All **18/18** parent controls matched R28, including all 15 original finish
tapes byte for byte. Across 54 starts there were 268,713 decisions and eight
`noProgress` outcomes. All **46/46** finishes replayed exactly on stock JS
(243,179 commands), including both rescued finishes.

**Decision:** keep the R28 reference. This one coefficient, three parents
and one deterministic reset per road do not establish reliable retention or
transfer. The anchor constrains predictions on teacher states, not every state
the student can visit. A separate replication would need to repeat the full
paired gate, not select the two successful seeds or relax it to equal counts.

## Reproduce offline

The local arm64 run used Python 3.13.2, Torch 2.15.0, one Torch thread and
one JS worker at a time. The study recorded **239.76 CPU seconds** including
children and 251.67 s wall time. The full command including startup took
240.43 CPU seconds and 260.78 s wall time, below the 450 CPU-second cap.

Use the hash-bound R25 and R26 demonstration archives, the R28 report and
`w256` checkpoints, and the prepared stock JS workspace with the six source
roads. The experiment reads only these road files, not the larger evaluation
panel. It freezes input, parent and draw digests before training, then freezes
all checkpoint digests before driving. Use a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export TMPDIR="$PWD/runs/r22-tmp"
just test tests/test_retention_anchor.py
just retention-anchor --out runs/retention-anchor-r40
just test tests/test_retention_anchor.py
```

The second test run also checks the local artifacts when present. A failed
process leaves its evidence in place and does not count as a negative result.
The following SHA256 values identify the local run, not a requirement that
another machine reproduce its timings:

- R28 report: `3736a4f0be619216d50385b9f42e92301db00aeede281858eef6bf3845bb135c`
- R40 plan: `a66a5b98837af582821bbb6c80c54fc7425f883ee5a527912ccf99b95c47b1eb`
- R40 exports: `2b2a5b3f0d99832404b39e37225ba30b94f1023b01706d768a1644a88a15ff7a`
- R40 summary: `464a98110a2b5faca7dfbda834bb4de811937d234973bda75d8090e54674c509`

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
