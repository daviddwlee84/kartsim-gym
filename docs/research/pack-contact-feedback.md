# Does feedback help after kart contact?

[Eight-driver grids](pack-mixed-grid.md) · [Feedback after wall contact](contact-branches.md) · [Recovery](../learn/recovery.md)

**The driver reacted, but rarely travelled farther.** In the 3.072 seconds
after first contact, the visible driver advanced farther than its fixed tape
in only two of eight grids. It registered 139 fewer impacts, 133 of that
difference from a single grid. This is a short test of response to traffic,
not a test of eventual race finishes.

## How to compare actions after an impact

Use all eight [R38 rotations](pack-mixed-grid.md) with the same eight
checkpoint hashes, JS `6c631c8`, `village_R01`, stock kart 0, reset 999,
slipstream on and catchup off. No new training or roads. The focal driver
is the seed-11 adapter on the frozen Home Expert.

1. Record 496 decisions with collisions off and peer information visible.
   Everyone drives from live observations in this recording.
2. Replay those exact commands with collisions on. Take the first completed
   decision with a **focal** kart impact within 400 decisions. Contact between
   other karts does not trigger the cut. It can still affect the world before
   the cut, so this is not an isolated impulse applied to one kart.
3. From the same history through the hit, run 96 further decisions. **Fixed**
   keeps the original commands. **Visible** reads the current state and peers.
   **Masked** reads the current state but hides peers. Keep the seven other
   command sequences identical. Their trajectories can still change.
4. Repeat all three branches with collisions off at the same decision index.
   Visible must reproduce Fixed there. Within each physics setting, require
   identical commands and packet history through the cut. Replay all tapes
   in a new environment and compare digests. Keep misses, short histories,
   retirements and rescues in the report. Require all eight complete grids.

For **live feedback**, subtract Fixed's route gain from Visible's with
collisions on. For **peer information**, compute Visible minus Masked with
collisions on, then subtract that same difference with collisions off.
This accounts for differences the mask already makes without impacts. Apply
the same subtraction to the focal impact counter, excluding the triggering
step. Each comparison needs more positive than negative route differences and
no increase in total focal impacts. Neither passed.

## Results

Every grid triggered, with no retirement or rescue. The cut is the number
of completed decisions. Distances are signed route gains in metres from
the cut, not speed or displacement in a straight line. Signs use unrounded
values. Hits are focal impact counts, not distinct crashes.

| Slot | Cut | Fixed m | Visible m | Masked m | Visible − Fixed m | Adjusted peer m | Hits Fixed / Visible / Masked |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 166.684 | 163.431 | 163.442 | −3.252 | −0.011 | 162 / 29 / 29 |
| 1 | 7 | 169.711 | 158.352 | 158.359 | −11.360 | −0.080 | 63 / 39 / 39 |
| 2 | 11 | 166.517 | 163.751 | 163.751 | −2.766 | +0.030 | 36 / 25 / 25 |
| 3 | 8 | 164.531 | 162.508 | 162.504 | −2.023 | +0.038 | 46 / 133 / 133 |
| 4 | 12 | 158.609 | 164.942 | 164.935 | +6.333 | +0.212 | 36 / 35 / 35 |
| 5 | 8 | 150.984 | 118.512 | 118.852 | −32.471 | −0.340 | 33 / 44 / 44 |
| 6 | 12 | 156.075 | 162.594 | 164.378 | +6.519 | −1.793 | 46 / 25 / 23 |
| 7 | 34 | 186.333 | 185.997 | 185.998 | −0.336 | −0.551 | 85 / 38 / 38 |

- **Live:** 2 gains, 6 losses, median −2.394 m. Visible changed 653 of
  768 commands versus Fixed. Impacts fell from 507 to 368, but slot 3 alone
  added 87. Omitting any one grid leaves a summed route difference from
  −45.875 to −6.884 m and an impact difference from −226 to −6.
- **Peers:** 3 gains, 5 losses, median −0.045 m. Visible had two more
  impacts than Masked, both in slot 6. Without collisions, Masked already
  changed 219 of 768 commands. In slot 2 the on-road gains were identical:
  the small positive contrast came from the collision-free comparison.

All first impacts occurred within 34 decisions of the start. These correlated
starts cannot establish general recovery after a mid-race collision. Fixed
traffic cannot demonstrate reciprocal passing or defence. Test contacts
later in the race separately rather than tuning this window after scoring.

## Reproduce offline

Requires the private R38 plan in `runs/pack-mixed-grid-r38-resumed`, its
original controllers and prepared Home workspace. Use a fresh directory.

```bash
just pack-contact-feedback --out runs/pack-contact-feedback-local
just test tests/test_pack_contact_feedback.py
```

The first attempt stopped before scoring because the checker compared flat
IDs with five-head commands. The retry encoded both sides and kept the plan
byte-identical. It used 36.07 CPU seconds including children (limit 180 s;
failed attempt excluded). The 8 donors, 8 searches and 48 branches replayed
12,394 shared decisions in total. A second run (44.12 CPU seconds) also
recomputed scores from replay and reproduced the plan, both tape archives
and all summary fields except cost. Local first successful summary SHA256:
`0e3b39caf6d6cf68cbcb71d03174bd26baf052abcbd2537e24bc4adfd307c500`.

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
