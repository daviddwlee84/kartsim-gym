# Did the ray rule reduce rescues on the same clock?

[Recovery](../learn/recovery.md) · [Ray retention](ray-retention.md) · [Live trigger](live-approach.md)

**No. Ray used four more rescues during the time both drivers were racing.**
The full races gave the opposite impression: 43 rescues for Live versus 33
for Ray. The difference comes from the time after one driver had already
finished or retired.

## Recount the same 60 pairs

Use the [R77](ray-retention.md) records for Eight seeds 151–153 on the two
fixed ten-direction development panels. Live is the original frozen driver;
Ray uses the same driver with a one-shot acceleration override. Both ran on
stock JS `6c631c8`, kart 0, official starts and reset 999. No new driving,
training, track selection or sealed evaluation enters this audit.

Verify all 120 command tapes, counter records and terminal lengths against
R77. For each pair take the smaller **actual physics tick count** as the
shared exposure. Count zero-based rescue events strictly below that number
as common and all later events as the unmatched tail. A final decision may
contain just one tick. For example, if one race lasts five ticks and the
other six, event 4 is common and event 5 is in the longer race's tail, even
though both races used three decisions.

Keep all 50 changed pairs, six missed triggers and four no-ops. Require
fewer common-clock Ray rescues for each seed and for each panel separately.
This test concerns event counts only. It does not change the R77 rule for
retaining strict finishes.

## Where the ten-event difference came from

| Exposure | Live ticks | Ray ticks | Live rescues | Ray rescues | Ray − Live |
|---|---:|---:|---:|---:|---:|
| Common | 334,860 | 334,860 | 20 | 24 | +4 |
| Unmatched tails | 65,271 | 18,587 | 23 | 9 | −14 |
| Full races | 400,131 | 353,447 | 43 | 33 | −10 |

The full difference is `+4 − 14 = −10`. On the common clock Ray had fewer
rescues in four pairs, more in seven and the same count in 49. The apparent
full-race advantage did not survive in either panel or any seed.

| Group | Pairs | Common ticks per arm | Common Live / Ray | Tail Live / Ray | Full Live / Ray |
|---|---:|---:|---:|---:|---:|
| Eight 151 | 20 | 107,438 | 3 / 3 | 7 / 3 | 10 / 6 |
| Eight 152 | 20 | 132,155 | 8 / 9 | 12 / 4 | 20 / 13 |
| Eight 153 | 20 | 95,267 | 9 / 12 | 4 / 2 | 13 / 14 |
| First panel | 30 | 176,937 | 9 / 10 | 12 / 5 | 21 / 15 |
| Second panel | 30 | 157,923 | 11 / 14 | 11 / 4 | 22 / 18 |

Seed and panel rows partition the same 60 pairs in two ways. Do not add
those partitions together. For example, on `mine_R06` with Eight 153, Ray
used three rescues versus zero for Live, all during shared exposure. With
Eight 151 on that road, all three Live rescues came **after** Ray stopped.

## How many of the 19 Live rescues had to fall in the tail?

**At least three, from counts alone.** In the [seven pairs](ray-retention.md#why-fewer-rescues-do-not-establish-safer-driving)
where Ray had fewer rescues overall, Live had 19 and Ray had one. Only four of the 60 pairs
had fewer Ray rescues on the common clock. In at least three of the seven,
Live therefore needed at least one tail rescue to end up with more overall.

These seven pairs share no starts with the four strict gains or three
strict losses. Live had at least one rescue in each, and Ray failed to
finish. Neither arm finished rescue-free.

Two stronger bounds depend on how each race ended. The report says
“earlier Ray DNF” but does not give the paired tick or decision counts.

**At least nine if Ray ran fewer ticks in each of the seven pairs.**
Ray then had no tail in those pairs. The three pairs with more full-race
Ray rescues contributed only eight Ray rescues in total. So at least one
of the nine Ray tail rescues came from a pair with equal full-race counts.
Only Ray had a tail in that pair, so Ray had fewer common rescues there.
This leaves at most three of the four common-clock reductions for the seven.
In the remaining pairs among the seven, common Live rescues sum to at most
one, since they cannot exceed Ray's count in each pair.

Live can continue past a decision with at most two rescues so far. The
simulator checks the three-rescue limit after the decision. If Ray stops
after one tick of a two-tick decision, Live can have one more rescue by
that cutoff: the counter accepts at most one per tick. Thus at most
`3 × 3 + 1 = 10` of the 19 are common, leaving at least `19 − 10 = 9`.

**At least twelve if Ray used fewer decisions in each of the seven pairs.**
Live must then survive the entire decision containing Ray's last tick.
The cap at the cutoff falls to two, leaving at least `19 − (3 × 2 + 1) = 12`
Live tail rescues.

These are lower bounds. The exact split and the tightness of the bounds
remain unknown.

## What the comparison does not settle

Matching time does not match route progress, position or hazard exposure.
The earlier stopping time can itself depend on the intervention. This is
an accounting check, not a causal estimate of crash risk. R77 still had
four strict gains and three losses. Neither that small net gain nor the
lower full-race rescue count justifies enabling the rule by default.

## Reproduce offline

Requires the verified R77 archive and its private inputs. The audit used
1.27 CPU seconds (30 s limit). Local summary SHA256:
`09b4fb7f01935dcaa794b28eb29fc588028fd2a0addbf484c5eefbced7de22fb`.

```bash
just ray-common-clock --out runs/ray-common-clock-local
just test tests/test_ray_common_clock.py tests/test_ray_retention.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
