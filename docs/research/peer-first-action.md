# Is the first different command enough after impact?

[Recovery](../learn/recovery.md) · [Driving both peer orders](peer-order-driving.md) · [Fixed-history queries](peer-order-window.md)

In R62, nearest-first and reversed peer inputs produced different commands
at 375 of 1,152 decisions. Once the first action changed, the kart also saw
different states. How much of the result can a single change reproduce?

## Three branches, one shared approach

Reuse the 12 matched `village_R01` impacts in two [traffic orders](impact-orders.md).
Keep the four misses in the inventory. Use the same seed-11 adapter, frozen
roster, stock kart 0, JS `6c631c8`, reset 999, collisions and slipstream on,
catchup off. No training or new layouts enter this comparison.

- **Nearest:** present opponents nearest-first for all 96 decisions after impact.
- **Sustained:** reverse peer rows and their presence masks at every decision.
- **Once:** ask both questions on the current observation until the greedy
  choices first differ. Execute the reversed choice then, and use nearest-first
  on live observations from the next decision onward. If the choices never
  differ, require the complete histories to match.

The Once driver does not read a recorded intervention time. Verify both R62
controls and check that Once matches Sustained through the changed command
and its resulting state. Replay every branch from reset. The other seven
karts keep their command streams, not necessarily their positions.

## What counts as reproduction?

For each alternative, subtract its 96-decision progress from Nearest progress.
Classify the difference as a Nearest gain above 0.1 m, a Nearest loss below
−0.1 m or a tie otherwise. Require Once and Sustained to give the same class
**and** the same focal impact tick count on every eligible start in each
order. Retain no-ops. A rescue, retirement or incomplete window blocks a pass.

Matching the class does not require matching the distance or the entire
trajectory. A mismatch means the first choice alone did not reproduce the
outcome under this rule. Neither result establishes a learned tactic or a
race win.

## Results: the first change did not explain every window

**Once matched Sustained on focal impact ticks in all 12 windows, but on
progress class in only 10.** Two of those agreements were no-ops: order 5
slots 0 and 4 never produced a different command. Among the ten windows
with an intervention, eight matched both criteria. Neither traffic order
passed the requirement for agreement on every matched start.

| Order | Matched starts | No-ops | Same progress class | Same focal ticks | Identical command tape and packet digest |
|---|---:|---:|---:|---:|---:|
| 3 | 7 | 0 | 6 | 7 | 3 |
| 5 | 5 | 2 | 4 | 5 | 2 |
| Both | 12 | 2 | 10 | 12 | 5 |

### The two exceptions

Differences below are **Nearest minus the alternative**. A negative number
means the alternative advanced farther. Offsets start at zero on the first
post-impact observation.

| Order / slot | First offset | Nearest − Sustained | Nearest − Once | Focal ticks: Nearest / Sustained / Once |
|---|---:|---:|---:|---:|
| 3 / 7 | 3 | −3.085 m | 0 m | 0 / 0 / 0 |
| 5 / 3 | 7 | +0.949 m | 0 m | 0 / 0 / 0 |

In both cases Once tied Nearest. Continued reversal produced an advantage
in one case and a disadvantage in the other. The first command alone did not
reproduce either effect. In contrast, at **order 3 slot 0** the single change
at offset 12 reproduced the reduction from six to five focal impact ticks.
Once advanced 1.628 m farther than Nearest, versus 1.981 m for Sustained.
That one tick was the entire focal impact difference in R62. It is not a
count of distinct crashes or evidence that reversal is safer in general.

### One intervention is not one tape difference

Once differed from Nearest on 202 of 1,152 decisions, compared with 375 for
Sustained. Only ten choices were directly overridden in Once. Subsequent
nearest-first choices could differ because the kart was in a new state.
Once and Sustained had exactly equal final progress in eight windows, but
identical command tapes and packet digests in only five, including both
no-ops. The 1,152 decisions come from 12 previously inspected histories.

All 24 R62 control branches matched. All 36 branch tapes replayed from reset
(41,220 shared-world decisions including prefixes). No branch was interrupted.
The same four slots lacked a qualifying impact: order 3 slot 1 and order 5
slots 2, 5 and 6. The run used 79.14 CPU seconds including children (81.98 s
elapsed). Local summary SHA256:
`c0d1592929363bc272d18ab5ab963573e22c08e2612a5eb30798bc7e5598d7c8`.

## Reproduce offline

Requires the prepared Home workspace, frozen roster and private archives
through R62. Use one Torch thread, one JS worker and a fresh output directory.
The budget is 240 CPU seconds including children.

```bash
just peer-first-action --out runs/peer-first-action-local
just test tests/test_peer_first_action.py tests/test_peer_order_driving.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
