# Does the live ray rule preserve finishes on other roads?

[Recovery](../learn/recovery.md) · [Live ray trigger](live-approach.md) · [Two development panels](panel-shift.md)

The R76 trigger preserved one local clearance on Ice reverse. R77 asks a
different question: can the same intervention add rescue-free **full race**
finishes without losing the ones the original drivers already achieved?

## Freeze the rule and the roads

Use Eight seeds 151–153, including the driver that cleared the Ice bottleneck.
Keep the original [R29](width-transfer.md) and [R66](wall-response-replication.md)
panels, ten directions each. Neither includes `ice_I01_rvs`. All are previously
inspected development roads. There is no new training, threshold selection,
road-specific timing or sealed evaluation. Use official starts, stock kart 0,
reset 999 and JS `6c631c8`.

Compare two arms at every start:

- **Live** uses the frozen greedy driver with no intervention. Verify the R15
  terminal record, the action tape of each finish and the R20 strict endpoint.
- **Ray** uses the [unchanged R76 trigger](live-approach.md). Require two
  consecutive pre-action observations with forward speed at least 40 m/s,
  a positive center gap below 80 m and no greater than one second of forward
  travel, and zero center drop, airborne and wall-contact values. Override
  only acceleration with Back for 16 decisions (512 ms), once per race.
  All other heads remain live. Return full control to the same driver.

Reconstruct the first qualifying pair from the Live observations. Match the
complete prefix and pre-trigger rescue history. Count direct edits against
proposals on the same current states, not subsequent trajectory differences.
Verify each run, including failures, by stock replay.

## Retention rule

Keep all 60 paired starts. Report misses, no-ops and cases ending before the
driver resumes. A gain requires a changed action, at least one subsequent
live decision, and a Ray-only finish with zero automatic rescues. Any strict
Live finish not retained counts as a loss. For each seed require at least
one gain across the 20 directions, no loss and no increase in total rescue
events, including events in failed runs. All three seeds must pass. Show the
two panels separately; do not add the Ice clearance to either denominator.

## Results: one net gain hid three losses

**Do not enable the rule by default.** Ray gained four strict finishes and
lost three, moving the total from 21/60 to 22/60. All gains came on the
first panel. Eight 151 and 152 passed the registered test across both panels;
Eight 153 lost three strict finishes and used one more rescue. The all-seed
requirement failed.

| Eight seed | Strict Live → Ray | Standard Live → Ray | Rescue events Live → Ray | Gains / losses | Miss / no-op |
|---|---:|---:|---:|---:|---:|
| 151 | 7 → 8 | 7 → 9 | 10 → 6 | 1 / 0 | 3 / 0 |
| 152 | 8 → 10 | 8 → 10 | 20 → 13 | 2 / 0 | 1 / 2 |
| 153 | 6 → 4 | 8 → 5 | 13 → 14 | 1 / 3 | 2 / 2 |
| All | 21 → 22 | 23 → 24 | 43 → 33 | 4 / 3 | 6 / 4 |

Each seed has 20 paired starts. The trigger fired on 54 of 60 starts and
changed at least one command on 50. All triggered drivers resumed normal
control. The 569 direct acceleration edits compare commands on the same
current state, not all later differences between tapes.

| Panel | Strict Live → Ray | Both strict | Live only | Ray only | Neither strict | Rescue events Live → Ray |
|---|---:|---:|---:|---:|---:|---:|
| First (R29) | 13 → 15 | 11 | 2 | 4 | 13 | 21 → 15 |
| Second (R66) | 8 → 7 | 7 | 1 | 0 | 22 | 22 → 18 |

### Which starts changed strict status?

| Seed | Direction | Trigger decision | Live | Ray |
|---|---|---:|---|---|
| 151 | `wkc_R06` | 103 | `stuck` | 161.632 s |
| 152 | `mine_R02` | 195 | `noProgress` | 153.904 s |
| 152 | `moonhill_R04` | 638 | `noProgress` | 144.304 s |
| 153 | `desert_R04` | 466 | `noProgress` | 157.936 s |
| 153 | `beach_R03` | 377 | 124.832 s | `noProgress` |
| 153 | `china_R02_rvs` | 26 | 195.760 s | `noProgress` |
| 153 | `wkc_R09` | 1,567 | 136.048 s | `noProgress` |

Every finish in this table was rescue-free. On `china_R02_rvs` the pulse
started at just 18.648 m for seed 153. On `wkc_R09` it started at 2,517.887 m.
The losses therefore were not confined to the opening seconds.

### Why fewer rescues do not establish safer driving

In a post-run check, **all seven pairs with fewer Ray rescues ended in an
earlier Ray DNF**. Those pairs contributed 19 → 1 rescue events. Three
other pairs contributed 0 → 8 and the other 50 had equal counts (24 → 24).
Live ran for 200,072 decisions versus 176,731 for Ray. A shorter failed race
can have fewer opportunities for rescue. This check does not alter the gate.

All 60 Live starts matched their R15 controls and R20 strict endpoints.
All 120 races matched stock replay over 376,803 decisions. The study used
447.30 CPU seconds including children (323.67 s elapsed). Local summary
SHA256: `5393fe208314c088e3d51e5ef166a021da7806862f2745e9a55c37b5e6c81855`.

## How many pulse lengths would send different commands?

Consider lengths 0 (Live) through 16 for each start separately. Assume
identical initial states, clocks, trigger and random streams, deterministic
execution, the same frozen policy, no retriggering and no side effects from
queries or returning control.

Count the `k` direct edits on the 16-decision Ray run against its own
proposals. For lengths `s < l`, the first edit at a zero-based pulse offset
`d` with `s ≤ d < l` is their first different command. Until then they
share a state. If there is no such edit, they send identical commands
through termination: either both have returned to the same policy or the
race has already ended. Each edit separates lengths `d` and `d + 1`, giving
`k + 1` groups of identical command sequences. With both endpoints already
covered, `max(k − 1, 0)` groups still need one representative each.

Sum the groups within starts, keeping all 15 intermediate lengths per start
in the denominator for redundancy.

| Batch | Starts with edits | Edits | Groups | New representatives | Redundant lengths | Starts differing at 8 vs 16 |
|---|---:|---:|---:|---:|---:|---:|
| [R76 Ray](live-approach.md) | 9/9 | 140 | 149 | 131 | 4/135 | 9/9 |
| R77 Ray | 50/60 | 569 | 629 | 519 | 381/900 | 22–50 of 60 |

Every R76 Ray run had at least 14 edits, so each had an edit in the last
eight decisions. Eight 151 changed all 16 starting at command 174, so
lengths 8 and 16 first differ at **182**. In R77 at least `569 − 50 × 8 = 169`
edits fell in the second half. At most eight fit per start, requiring at
least 22 starts. The six missed triggers and four no-ops each give one group.

These counts describe potential reductions in duplicate runs. No shorter
pulses were tested here. The summaries lack the complete per-run inputs for
[pulse_lengths.py](https://github.com/daviddwlee84/kartsim-gym/blob/f7924efb27b9fce7ed8bd7f9512f9b0b5ec209b3/scripts/pulse_lengths.py):
the cut or verified miss, actual race command count and all absolute edit
indices. The counts cannot tell us what happens after divergence, how much
time a sweep would save, or whether a shorter pulse would improve driving.

## Reproduce offline

Use the private R76 retry archive, frozen R15 actors, verified score and
rescue records, and prepared JS workspace. Use a fresh directory, one Torch
thread and one JS worker at a time. Limit: 660 CPU seconds including children.

```bash
just ray-retention --out runs/ray-retention-local
just test tests/test_ray_retention.py tests/test_live_approach.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
