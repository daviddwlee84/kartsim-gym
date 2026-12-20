# Does peer order change driving after impact?

[Recovery](../learn/recovery.md) · [Fixed-history queries](peer-order-window.md) · [Visible controls](contact-peer-control.md)

Reversing peer rows changed 40 of 1,152 commands when we asked the adapter
what it would do on recorded states. In R62 the focal kart **executes** its
choices. After the first different command it may see a different state, so
later decisions need not match the earlier fixed-history queries.

## Two live branches from the same impact

Use the [R44 traffic orders](impact-orders.md) on `village_R01`, JS `6c631c8`,
kart 0, reset 999, collisions and slipstream on, catchup off. Keep the same
seed-11 adapter and frozen roster. There are eight slots per order. Retain
the four starts without a qualifying impact as misses, not ties.

For each matched impact, replay the original eight-kart commands through the
hit. Then let the focal adapter drive for 96 decisions (3.072 s) with either
nearest-first peer rows or those rows reversed together with their presence
masks. The other seven karts receive the same commands in both branches.
Their positions can still change through shared physics. The focal kart does
not see the stored future actions or the first divergence time.

Require the nearest-first run to reproduce R45 Visible. Check that the first
different action agrees with R61b on the still-identical history. Where the
queries never differed, require an identical full trajectory. Replay both
branches from reset and check commands and packet histories.

## Paired scoring

Subtract reversed progress from nearest-first progress over each window.
A difference greater than 0.1 m favors nearest-first; below −0.1 m favors
reversed. The inclusive band between them is a tie. Keep unchanged commands
in the denominator. For each order, nearest-first must have more wins than
losses, no more total focal impact ticks and no interruption from rescue,
retirement or a short window. Both orders must pass. Impact ticks are not
distinct collisions and do not assign responsibility.

This compares two input conventions for one frozen adapter. It does not
measure a race win, a learned defensive move or cooperative play. It also
does not test how seven opponents would adapt their own commands.

## Results: only one traffic order passed

**Nearest-first did not consistently improve post-impact driving.** In order
3 it won more comparisons than it lost, but accumulated one extra focal
impact tick. The two losses also outweighed the three gains in metres.
Order 5 passed on one gain and four ties, including two unchanged runs.

| Traffic order | Nearest-first wins / losses / ties | Focal ticks, nearest / reversed | Sum of progress differences | Changed decisions | Gate |
|---|---:|---:|---:|---:|---|
| 3 | 3 / 2 / 2 | 24 / 23 | −3.754 m | 278 / 672 | Fail |
| 5 | 1 / 0 / 4 | 1 / 1 | +0.907 m | 97 / 480 | Pass |

The median progress difference was zero in both orders. Across the 12 pairs,
nearest-first gained ground four times, lost ground twice and tied six times.
The four misses were order 3 slot 1 and order 5 slots 2, 5 and 6. No pair
was interrupted by a rescue, retirement or short window.

| Order | Slot | First different decision, offset from cut | Different commands /96 | Nearest minus reversed progress | Focal ticks, nearest / reversed |
|---:|---:|---:|---:|---:|---:|
| 3 | 0 | 12 | 79 | −1.981 m | 6 / 5 |
| 3 | 2 | 4 | 47 | +0.242 m | 0 / 0 |
| 3 | 3 | 11 | 12 | 0 m | 18 / 18 |
| 3 | 4 | 25 | 1 | 0 m | 0 / 0 |
| 3 | 5 | 65 | 11 | +0.126 m | 0 / 0 |
| 3 | 6 | 30 | 55 | +0.945 m | 0 / 0 |
| 3 | 7 | 3 | 73 | −3.085 m | 0 / 0 |
| 5 | 0 | — | 0 | 0 m | 0 / 0 |
| 5 | 1 | 77 | 2 | −0.042 m | 0 / 0 |
| 5 | 3 | 7 | 53 | +0.949 m | 0 / 0 |
| 5 | 4 | — | 0 | 0 m | 1 / 1 |
| 5 | 7 | 9 | 42 | 0 m | 0 / 0 |

### Why 375 changed decisions are not 375 independent effects

All ten first divergences matched R61b. The other two pairs reproduced the
same full trajectory. On the original recorded states R61b found 40 different
choices out of 1,152. When both drivers acted on their own resulting states,
375 of 1,152 commands differed. Later choices can reflect changed observations
as well as peer order. In order 5 slot 7, 42 commands differed but progress
was identical. More differences did not imply a better or worse race.

All 12 nearest-first controls matched R45 Visible. Both branches of every
pair replayed from reset, covering 27,480 shared-world decisions including
prefixes across the 24 branch tapes. The study used 52.08 CPU seconds
including children (53.23 s elapsed). Local summary SHA256:
`4bf4c6425fd7ce6ac2ff6c3eef41ccd1e542e9f6b9a29c9b866a74954adcebba`.

## Reproduce offline

Use the prepared Home workspace and the private R38, R44, R45, R60b and
R61b archives. Use a fresh directory, one JS worker and one Torch thread.
The budget is 240 CPU seconds including children.

```bash
just peer-order-driving --out runs/peer-order-driving-local
just test tests/test_peer_order_driving.py tests/test_peer_order_window.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
