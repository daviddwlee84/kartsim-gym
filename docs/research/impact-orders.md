# Does the response to contact depend on the starting order?

[Original live impact study](live-impact-entry.md) · [Mixed grid](pack-mixed-grid.md) · [Recovery](../learn/recovery.md)

The original study found only three eligible contacts. Test two new lineups
without changing the trigger or extending the outcome window. Take every
third or every fifth driver in the original eight-driver roster, wrapping
around. Rotate each order through all eight starting slots. These are 16
new shared races, not new training seeds or new roads.

## Repeated protocol

Use the original R38 checkpoint hashes, seed-11 Visible adapter, JS `6c631c8`,
`village_R01`, kart 0, seed 999, collisions and slipstream on, catchup off.
Record all eight drivers operating live. Replay the full races, check the
packets and freeze every event selection before running either comparison.

For each slot, use the first new focal impact after 400 decisions and 32
clear decisions. Keep missing or short windows. Compare immediate live
response with holding the last action for eight decisions then returning to
live control. Replay the same seven traffic commands. Check the prefix,
original actions, telemetry and delayed replay. Measure signed progress and
focal impacts over 96 decisions including the hold. Fewer impacts need not
mean fewer distinct collisions.

Apply the [R42 gate](live-impact-entry.md) **separately** to each order:
at least four changed pairs across two 500 m route bands, more progress
gains than losses, no increase in total impacts and no ineligible branches.
Do not pool the new grids to rescue a failed order. These comparisons test
the timing of feedback, not the effect of showing the adapter peer inputs.

## Results

**Neither order passed.** Both reached the coverage minimum, unlike the
original three cases. Immediate feedback improved progress more often in
order 3 but added four impacts. Order 5 had equal impacts and more distance
losses than gains. Each order had 63/64 full-race finishes and one timeout,
with no rescues. Full-race outcomes are distinct from the short branches.

| Order | Changed /8 | Misses (slots) | 500 m bands, from 0 | Farther / tie / shorter | Impacts live / held |
|---|---:|---|---|---:|---:|
| 3 | 7 | 1 | 1, 3, 4, 11 | 5 / 1 / 1 | 24 / 20 |
| 5 | 5 | 2, 5, 6 | 1, 3, 4, 9 | 2 / 0 / 3 | 1 / 1 |

No windows were short, ineligible or command no-ops. Immediate minus delayed
progress in metres by slot, with missed triggers omitted:

- Order 3 (0, 2, 3, 4, 5, 6, 7): +5.727, +0.100, 0, +1.712,
  +113.453, +1.976, −3.679. Median +1.712 m. Slot 5 alone accounts for
  most of the summed gain.
- Order 5 (0, 1, 3, 4, 7): −3.968, +3.166, −0.613, −0.098, +32.385.
  Median −0.098 m. A positive mean would obscure the majority of losses.

The initial job recorded and replayed all 16 races, then a shared helper
applied its older 180 s allowance during branching. Its total cost was not
recorded. The restart passed the study budget to that helper, verified the
original plan and cut hashes, checked all stored recordings, replayed every
race and scored the original cuts without selecting new events. The restart
used 90.15 CPU seconds including children. No combined cost is claimed.
Summary SHA256: `3b8fac59dbdd8d555615dc5f4f3e561ec76ae2861f6f5fc230506c686454f4c4`.

## Reproduce offline

Requires the same frozen R38 checkpoints, private plan and prepared Home
workspace as the original grid. Use one JS worker at a time and a new
output directory. CPU cap: 490 seconds including children.

```bash
just impact-orders --out runs/impact-orders-local
just test tests/test_impact_orders.py tests/test_live_impact_entry.py
```

For an interrupted run with **both complete orders** and a frozen `cuts.json`,
use its independently recorded SHA256 and a fresh output directory. The runner
requires the same plan and verifies every cut, score and recording before use.

```bash
just impact-orders --resume-from runs/impact-orders-local --cuts-sha256 "$CUTS_SHA256" --out runs/impact-orders-resumed
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
