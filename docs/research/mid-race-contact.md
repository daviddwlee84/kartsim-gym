# Can we isolate a later kart impact?

[Opening contacts](pack-contact-feedback.md) · [Eight-driver lineup](pack-mixed-grid.md) · [Recovery](../learn/recovery.md)

## Why change the trigger?

Every first contact in the opening study happened within 1.088 s. Keep the
same eight grids, but search decisions **401–1,200** (completed decisions,
12.8–38.4 s after launch). Require a new focal impact after **32 consecutive
decisions with no focal impact**. Earlier impacts are allowed. Do not split
one continuing contact into multiple events or count a collision between
other karts as a trigger. This window is later than launch, not necessarily
the middle of a lap.

## Matched branches

Use the frozen R38 seed-11 adapter and seven opponents, stock kart 0 on
`village_R01`, JS `6c631c8`, seed 999, slipstream on and catchup off. Record
1,296 decisions with collisions off and peers visible. Replay those commands
with collisions on to find the first eligible event. **The commands before
the cut are open-loop** in this second world. A hit here is not necessarily
one an autonomous driver would have experienced.

At the same cut in each world, hold traffic commands fixed for another 96
decisions (3.072 s). The focal kart uses the tape, live Visible or live
Masked. Require matching prefix digests within each world. Replay the search,
donor and branches, recomputing the trigger and scores. Keep all eight grids
in the inventory, even without a usable trigger.

Compare Visible minus Fixed with collisions on. For the peer comparison,
subtract the collision-off Visible minus Masked difference from the same
contrast with collisions on. Require four or more complete grids with
changed commands in the corresponding collision-on comparison. Across
complete grids require more route gains than losses and no increase in
summed focal impacts. A branch with a rescue through the end of the window
or a retirement disqualifies the grid and prevents a pass. Never treat a
missing trigger as a tie or as proof of successful avoidance.

## Later in time, not far down the road

**Live control passed its short-window test; peer information did not.** Four
of eight starts triggered. Slots 0, 4, 5 and 6 reached decision 1,200 without
an eligible new impact. No search ended early. All four triggered grids had
changed commands in both comparisons, with no rescues or retirements through
the scored windows. Each hit happened near the same stretch of road, only
289–310 route metres from the start.

| Slot | Cut | Distance at hit (m) | Fixed gain (m) | Visible gain (m) | Masked gain (m) | Visible − Fixed (m) | Adjusted peer (m) | Impacts Fixed / Visible / Masked |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 404 | 289.33 | 3.10 | −0.40 | −2.10 | −3.50 | +1.71 | 23 / 7 / 7 |
| 2 | 495 | 292.61 | 1.46 | 16.66 | 14.15 | +15.20 | +2.58 | 63 / 1 / 1 |
| 3 | 536 | 289.06 | 6.83 | 54.13 | 54.61 | +47.30 | −0.49 | 87 / 4 / 3 |
| 7 | 990 | 309.61 | 6.73 | 70.72 | 70.74 | +63.99 | −0.36 | 40 / 3 / 3 |

Visible changed 366/384 commands relative to Fixed. It gained distance in
3/4 pairs and registered fewer impacts in all four (213 → 15). Yet slot 1
actually went backwards on balance. The fixed tape barely advanced in any
case. In the collision-free world it advanced 135–221 m over those same
windows. Earlier traffic had already displaced the karts from the states
that produced the tape. These gains are relative to continuing that tape,
not evidence of recovery to normal pace or eventual completion.

The adjusted peer comparison split 2–2 and Visible added one impact versus
Masked. A driver can benefit from seeing **its own changed state** without
showing any repeatable benefit from explicit opponent features. A stronger
test would use a live approach up to impact and cover other road sections.

The 8 searches, 8 donors and 24 branches reproduced 36,822 shared decisions.
The run used 102.71 CPU seconds including children. Local summary SHA256:
`399b3b769f45cbfd984e72b2aa6c748069e27d99c97406bd62989ce8702804e7`.

## Reproduce offline

The [opening study](pack-contact-feedback.md) lists the required private
inputs. One JS worker at a time, one Torch thread, 180 CPU seconds including
children. Use a fresh folder.

```bash
just pack-contact-feedback --mid-race --out runs/pack-contact-feedback-later
just test tests/test_pack_contact_feedback.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
