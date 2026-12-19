# Does marking the right peer help the team?

[Team transfer](team-transfer.md) removed the focal driver's teammate flag.
That changed both identity and flag count. Here the driver sees **one true
or one wrong flag** whenever a swap is possible.

## Reproduce the comparison

Use the prepared offline JS workspace at KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`,
the [same local checkpoints](team-transfer.md#run-the-fixed-panel) and
`runs/team-transfer/summary.json`. Set `$EXPERT` to the compact expert
(SHA256 `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`).

```bash
export OMP_NUM_THREADS=1 UV_NO_SYNC=1 UV_OFFLINE=1
just test tests/test_partner_placebo.py tests/test_team_transfer.py
just partner-placebo --init "$EXPERT"
```

Read `runs/partner-placebo/summary.json`; use `--out runs/partner-placebo/repeat`
for a fresh run. The script checks pin, track, all checkpoint digests and the
complete panel, then reruns each normal race and requires exact equality with
its original row, including the old masking probe, before running its partner.

## What changes?

Cross final shared-gauge radio seeds 11, 21, 31 with rivals `single` and `eight`,
grids (0, 2) and (1, 3), and partners `shared` and `expert`. Run both arms
from deterministic reset 999 on the familiar `village_R01` only. No training,
checkpoint selection or reserved maps. One `TeamRaceEnv` worker keeps the
same roster, stock karts, shared gauge, collisions, slipstream and 300 s limit.

At each live focal decision, move the flag to the next valid nearest-first
peer, wrapping to the first. Change both copies in the focal driver's private
context, never the peer rows, masks, real route gap, boost channels, partner
inputs or simulator. Use no slot IDs or future information. With no teammate
or no alternative, leave the input alone and skip the probe. Other actors
keep their policies but may react to a changed trajectory.

`changes / exposures` counts eligible **normal** decisions where at least one
of five greedy focal commands changes on the same state and batch under the
wrong flag. The probe never drives the car. These counts replace the original
zero-flag diagnostic in the new rows.

## Measured result

All 24 controls matched. The 48 races used 152.83 CPU seconds (202.77 s
wall time including startup). Entries are **true / wrong** totals except
for the last column. Points are the focal team's rank points (10/8/6/4,
zero for a DNF). Contacts are grid-wide pair-contact ticks, not crashes.

| Partner | Pairs | Points | Contacts | Changed commands / eligible decisions |
|---|---:|---:|---:|---:|
| Shared adapter | 12 | 178 / 190 | 2,241 / 2,054 | 204 / 38,773 |
| Frozen expert | 12 | 178 / 184 | 1,841 / 1,918 | 192 / 38,718 |
| Pooled | 24 | 356 / 374 | 4,082 / 3,972 | 396 / 77,491 |

True labels scored higher in 4 pairs, tied in 12 and scored lower in 8.
True minus wrong points by seed (11, 21, 31) were 0, −6, −6 with the shared
partner and −6, 0, 0 with the expert. Excluding a pair if **any car in either
race** failed to finish retained all 24: still −18 points and +110 contact
ticks. The contact difference reversed by partner (+187 vs −77).

The actor responded to flag position on 0.51% of eligible decisions, with
no aggregate score benefit from correct labels. This is not evidence of
intentional cooperation or a generally better wrong-label policy. There are
only three training seeds. The true gap can reveal identity or contradict
the marker, and one cyclic shift favors a particular peer order. Test the
opposite rotation before generalizing beyond this permutation.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
