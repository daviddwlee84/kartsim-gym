# Does Set gain places without kart contact?

[Evaluation](../learn/evaluation.md) · [Grid transfer](set-grid-transfer.md) · [Opponent encoders](set-opponents.md)

**Only the five-kart grid favored Set on clean gains by starting slot.**
Across the three grid sizes Set recorded 13 clean gains and eight clean
losses versus 12 and five for Flat. These are sustained route-order changes,
not proof of intentional overtaking or defense.

## Recount the same races

R89 reuses all 32 verified [R79](set-grid-transfer.md) races (seed-41
four-seat adapters, live copies of the Home expert, `village_R01`, JS
`6c631c8`, reset 999, practice karts, collisions and slipstream on, catchup
off). Check each recording digest, clock, retirement flags, terminal scores
and hit counters. No new races, roads or training. The higher Set field
contact count was already known and precludes an overall pass; this is a
retrospective description of where the drivers gained or lost track position.

For each focal/rival pair, use cumulative route distance after each decision
while both are active. Establish an order only after a gap of at least 5 m
persists for 16 decisions (512 ms). Count only the first confirmed reversal,
including one with contact. Do not look for a cleaner later reversal. A gain
moves the focal driver from behind to ahead; a loss does the reverse.

A clean change requires zero new kart impacts and zero rescues for either
driver from the start of the last qualifying prior hold through confirmation
of the new order, inclusive. Impacts with a third driver disqualify the
change. This does not rule out wall contact, a rival slowing down, or
separate paths. The recordings do not identify intent or lateral clearance.

## First sustained changes

| Karts | Adapter | Rival pairs | No reversal | Gains (clean) | Losses (clean) | Field contact ticks |
|---|---|---:|---:|---:|---:|---:|
| 3 | Flat | 6 | 4 | 1 (1) | 1 (0) | 220 |
| 3 | Set | 6 | 4 | 1 (0) | 1 (1) | 276 |
| 5 | Flat | 20 | 5 | 9 (3) | 6 (2) | 1,116 |
| 5 | Set | 20 | 4 | 11 (6) | 5 (0) | 1,214 |
| 8 | Flat | 56 | 23 | 20 (8) | 13 (3) | 3,365 |
| 8 | Set | 56 | 23 | 18 (7) | 15 (7) | 4,053 |

Compare clean gain counts within each matched starting slot. Set had more /
fewer / equal gains in **0 / 1 / 2** slots at three karts, **3 / 1 / 1** at
five and **2 / 4 / 2** at eight. Require more improved than regressed slots,
no additional clean losses and no extra field contacts at every size. No size
passed all conditions. The 164 pair records share 32 races, not independent
traffic histories. To isolate a response to rivals, compare visible and
masked inputs from identical pre-maneuver states rather than crediting the
encoder for an entire changed trajectory.

## Reproduce offline

Requires the private R79 recordings. Cost: 2.28 CPU seconds (30 s limit).
Summary SHA256: `45fb95b92ccb7a326d56aaba52416259b969b90ba0946fa084d782a0842ba06c`.

```bash
just grid-position-change --out runs/grid-position-change-local
just test tests/test_grid_position_change.py tests/test_set_grid_transfer.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
