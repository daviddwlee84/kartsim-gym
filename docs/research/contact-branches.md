# Does live feedback help after a verified wall impact?

[Recovery](../learn/recovery.md) · [R17 transfer](recovery-transfer.md) · [R21 rescue audit](recovery-rescues.md)

## R22 protocol

Keep all 18 changing-delay donors from R17, including four `noProgress`
races. Reproduce each native trace with its frozen greedy eight-road scratch
actor (training seeds 141–143, no parent or new training), official eval
seed 20700 and instrumented JS at KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`.
Use the same exposed roads only: `village_R01` (practice, 1398, 83),
`wkc_R04` (1398), `china_R07` (practice), `village_R12` (83). No split
change. Preserve the proposal lag of 2, 5, 1 and 4 starting at zero-based
indices 0, 173, 593 and 1231 respectively, including holds and skips.

Predeclare two windows per donor: completed decisions 1–400 and 401 to
terminal. In each take the first decision with contact following a clear
one (reset counts as clear). Require `KartEnv.step().wall` on a physics
tick, sourced from `collisionMotionHit`, and agreement with the decision's
`wall_contact` bit. No speed threshold. Keep misses, short tapes, no-ops and
early terminals; never search for a replacement. Two sides per window give
72 slots and at most 162 starts. One local JS worker at a time, one Torch
thread, 240 CPU seconds total with shutdown and test reserve. Stop on a
mismatch or insufficient headroom.

Replay the donor through impact. On the next eight proposals overwrite only
steering with left or right in **both** arms. Resume either the greedy actor
on current observations or the original donor tape at the same index. No
queue flush, rematching or extra commands. Require matching histories
through impact with the donor and through release between arms: reset and
subsequent observations, proposed and applied commands, queue cursor and
pending FIFO, progress, terminal flags, contact and rescue ticks. Count
changed interventions and actual post-release applied differences separately.

For changed, released pairs compare rescue-free finishes **by the donor's
decision count** (even for failing donors), paired wins both ways, by donor
outcome and kart. Count actual `car.rescues` increments over the whole
observed race, including failures, before auto-reset. Follow live to terminal
and report eventual outcomes separately. Stop fixed at terminal or tape end;
exhaustion without a terminal is censored, never a DNF. Report all slot
statuses. This gate tests measurement and matching, not a minimum win rate.

## Results

**The matching gate passed. Live feedback finished rescue-free by the
common deadline in 10/31 pairs, fixed in 0/31.** Ten pairs were live-only,
none fixed-only, none both and 21 neither. Another 13 live finishes came
after the deadline. A failed donor's deadline is its failure step, not a
finish time. Both censored fixed tapes were paired with live DNFs; none
of the ten live-only wins depends on treating a cutoff as failure.

All 18 actor re-drives reproduced the R17 proposals, trace digest, snapshots
and outcome. Of 36 donor windows, 14 had no new contact. The other 22
provided 44 side slots; 13 overrides would not change a proposal and were
not driven. No short tapes or early terminals. All 31 remaining pairs
(six early, 25 late) matched through release and then differed in at least
one **applied** command within their overlap.

The first numeric column counts donors. The next three count side slots.
Both live finish columns count only rescue-free finishes; fixed had **zero**
finishes in every row. Kart 0 is practice. There was no failing 1398 donor.

| Donor outcome | Kart | Donors | No contact | No-op | Pairs | Live by deadline | Live eventual | Fixed DNF | Fixed censored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| finished | 0 | 5 | 8 | 3 | 9 | 3 | 9 | 9 | 0 |
| finished | 83 | 3 | 6 | 2 | 4 | 0 | 4 | 4 | 0 |
| finished | 1398 | 6 | 12 | 4 | 8 | 6 | 7 | 8 | 0 |
| noProgress | 0 | 1 | 2 | 0 | 2 | 1 | 2 | 2 | 0 |
| noProgress | 83 | 3 | 0 | 4 | 8 | 0 | 1 | 6 | 2 |
| Total | | 18 | 28 | 13 | 31 | 10 | 23 | 29 | 2 |

The tick observer found **zero rescue increments** in the 18 donors, 23
live finishes, eight live failures (seven `noProgress`, one `stuck`), 29
fixed failures (28 `noProgress`, one `stuck`) and two fixed prefixes. The
last two say nothing beyond tape end. An independent join of all 80 raw
records checked the car counters, wall ticks, cuts, shared histories and
outcomes against the saved rows. The run covered 235,127 decisions and
470,237 physics ticks. The runner measured 47.74 CPU seconds including
closed workers (47.35 s elapsed, 47.97 CPU seconds for the full command).

## Interpretation and next check

Live eventually finished 20/21 after successful donors but only 3/10 after
failed ones. On kart 83 all eight failing-donor pairs came from `village_R12`;
only one finished, and not by the deadline. Both fixed cutoffs were on that
road with seed 143. Conversely, one successful `village_R01` donor (seed
142, kart 1398) failed live after forcing left at decision 491. Inspect the
failed approaches on the exposed road before claiming broader recovery.

This measures response to **an additional steering disturbance after contact**,
not the causal effect of hitting a wall or the ability to avoid one. The
physics flag does not identify the surface or impact severity. The fixed
control is one time-indexed tape, not a competing feedback driver. Sides
and windows share trajectories, kart and road are confounded, and neither
these races nor R21's replays are fresh held-out trials. No positive counter
event occurred here; see [rescue-free finishes](rescue-free.md) for a positive
example. R22 does not retrospectively trace the 13 unmeasured R17 failures.

## Reproduce offline

Use the [R21 local inputs](recovery-rescues.md#reproduce-offline) and prepared
pinned workspace. The runner validates panel, actor, server, profile and
track hashes, builds only in a fresh private output directory, and freezes
the protocol, actor and donor identities and probe hash before driving.

```sh
UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 just contact-branches --out runs/contact-branches-repeat
UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 just test tests/test_contact_branches.py
```

The measured `runs/contact-branches/` holds `plan.json` (SHA-256 prefix
`c6d352d14896`), `summary.json` (`81044ae0be72`) and the private observer
workspace with `counts.jsonl`. No checkpoints, tapes or game data are bundled.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
