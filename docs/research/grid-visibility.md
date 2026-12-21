# Does seeing rivals help the same Deep Sets driver gain places?

[Evaluation](../learn/evaluation.md) · [First sustained reversals](grid-position-change.md) · [Frozen adapters](set-grid-transfer.md)

**Only the five-kart grid showed more starting slots with clean gains than
with fewer gains.** In those races the visible driver gained six places by
the route-order measure versus one when masked, but logged 17 more focal
impact ticks. No grid size met all the competitive and contact requirements.

## Change the input, not the model

R89 compared two different adapters. R91 holds the seed-41 Deep Sets adapter
and its frozen Home expert parent fixed. Use all 16 R79 Set starts on
`village_R01`, with live copies of that expert in the other seats. Keep
JS `6c631c8`, practice karts, reset 999, collisions and slipstream on,
catchup off. No new training or unfamiliar opponents.

Reproduce every original visible command and recorded race. After 128
identical decisions (4.096 s), set only the focal driver's peer mask to
false in the alternative branch. This hides rival features **and the count**
from the adapter. The original ego features and policy remain active; the
rivals keep driving from their own current states. Replay all 16 masked
races. All pairs first diverged only in the focal input at decisions 129–165
(zero-based). Hiding all rivals in traffic is an artificial intervention.

Restart [R89's order test](grid-position-change.md) at the cut. While both
karts are active, require a 5 m lead held for 16 decisions on each side of
a reversal. Count only the first reversal per rival. A clean gain or loss
requires no kart impact or rescue for either driver through both holds and
the intervening frames. This measures a change in route order, not deliberate
overtaking, defense or proximity on the same path.

## Results after the cut

Every slash separates **Visible / Masked**. Contact counts are ticks, not
distinct crashes. Focal impacts can decrease while contact elsewhere rises.

| Karts | Clean gains | Clean losses | Focal impacts | Field contacts | Slots with more / fewer / equal gains under visibility |
|---|---:|---:|---:|---:|---:|
| 3 | 0 / 0 | 1 / 0 | 26 / 82 | 58 / 204 | 0 / 0 / 3 |
| 5 | 6 / 1 | 0 / 2 | 327 / 310 | 659 / 686 | 4 / 0 / 1 |
| 8 | 7 / 6 | 7 / 5 | 396 / 545 | 2,636 / 2,366 | 2 / 2 / 4 |
| Total | 13 / 7 | 8 / 7 | 749 / 937 | 3,353 / 3,256 | 6 / 2 / 8 |

Require more paired slots with higher clean gain counts than lower ones,
no additional clean losses, focal impacts or field contacts, and no lost
rescue-free seat finishes at **each** size. The three-kart case had no clean
gains. With five karts, slot 3 gained once under visibility versus zero when
masked but finished fifth rather than third. With eight karts and the focal
driver in slot 3, rival 1 required a rescue only in the visible race. Across
all seats 97/98 finished strictly with visibility versus 98/98 masked.

Keep visibility as a test condition, not an established tactical improvement.
The comparison cannot distinguish seeing rivals' positions from knowing how
many are present. A count-only control can isolate that distinction.

## Reproduce offline

Use the prepared R79 workspace, verified driver weights and private R79 and
R89 archives. The two arms cover 53,497 visible and 52,672 masked world
decisions. Cost: 169.96 CPU seconds including children (520 s limit), 181.70 s
elapsed. Summary SHA256:
`21f34bd5d95b5cf3fef952c16695c2b00c5d4b4ffe572a1f6a03a9cd34fc4a3d`.

```bash
just grid-visibility --out runs/grid-visibility-local
just test tests/test_grid_visibility.py tests/test_grid_position_change.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
