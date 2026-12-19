# Does a short handoff explain the vote's changed finishes?

[Seven-driver vote](road-vote.md) · [Opening sensitivity](exposure-drift.md) · [Research queue](research-queue.md)

**Only one of three roads changed finish status.** On Mine R04 the parent
lost its finish when the vote took over for eight decisions. No intervention
turned a failed control into a finish. The predeclared two-road gate failed.

## Matched test

Use only the three development layouts where the [original vote](road-vote.md)
and its parent had opposite finish outcomes. These cases were selected for
diagnosis, not to estimate generalization. Use the same seven frozen policies,
JS `6c631c8`, stock kart 0, deterministic official start and evaluation seed 999.
Verify the frozen model, track and reference hashes before driving.

On each recipient's own trajectory, compute the parent and the vote on the
**same observation** at every decision. At the third consecutive disagreement
on steering, switch to the other controller for eight decisions (256 ms),
starting at the confirming decision, not retroactively at the first one.
Switch all five heads together, then give control back to the original driver
on its new states. Do not search for another window. Require identical
pre-cut commands and an identical observation digest through the cut. Count
a change of finish status, not a change of failure label. A gate pass requires
at least two distinct roads; the two recipients do not count as two roads.

## Results

The cut is zero-based. Changed counts compare both proposals on each actual
intervention state. Times are seconds; N = `noProgress`, S = `stuck`, F = `fell`.

| Road | Recipient | Cut | Changed / 8 | Original | After handoff |
|---|---|---:|---:|---:|---:|
| `wkc_R02` | Parent | 12 | 5 | 144.608 | 136.560 |
| `wkc_R02` | Vote | 3 | 2 | S | S |
| `mine_R04` | Parent | 35 | 4 | 166.032 | F |
| `mine_R04` | Vote | 11 | 3 | F | F |
| `mine_R03` | Parent | 57 | 5 | S | N |
| `mine_R03` | Vote | 37 | 3 | 207.744 | 216.256 |

All six original outcomes, decision counts, terminal progress values and
finish times matched. Controls have archived action digests only for finishes.
All five finishes across the 12 starts replayed with identical actions and time.
There was no joint vote command absent from every individual ballot strictly
before the cut on any of the six control trajectories. This says nothing about
later synthetic combinations. The two recipients often trigger at different
times, so the valid comparison is within each row. The change in WKC time is
an assisted diagnostic, not an improved autonomous policy.

## Reproduce offline

Use the original private [first-visit inputs](first-visits.md#reproduce-offline)
and the verified `road-vote` archive. Supply trusted local checkpoint paths.
No training or reserved layouts. One JS worker at a time, one Torch thread,
54.23 CPU seconds including children in the measured run.

```bash
just vote-trace --init "$GENERALIST" --studies runs/start-61 runs/start-62 runs/start-63 --visits runs/first-visits-b --archive runs/road-vote --out runs/vote-trace
```
