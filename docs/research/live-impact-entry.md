# Does immediate feedback help after a hit in a live race?

[Later contact on taped approaches](mid-race-contact.md) · [Mixed grid](pack-mixed-grid.md) · [Recovery](../learn/recovery.md)

Only **three of eight** recorded races supplied an eligible contact. In those
three cases, repeating the last command for 256 ms changed the inputs but
barely changed route progress after 3.072 s. Immediate feedback did not pass
the test.

## What changed from the previous experiment?

The previous comparison replayed collision-free commands into a world with
collisions. This time the approach comes from the original eight R38 Visible
races with collisions and slipstream on. The seed-11 adapter was driving
from current observations, as were the seven other drivers. All races use
JS `6c631c8`, `village_R01`, kart 0, catchup off and reset 999.

Freeze the archive digest and all eight starts. Select the first new focal
impact after 400 completed decisions and 32 clear decisions. Record its
500 m route band **before** comparing continuations. Do not move on to a
later hit if the required eight-kart window is too short.

Replay the recorded prefix through impact. Check that the live adapter
reproduces the original commands and the recorded route, impact, contact and
rescue traces. In the delayed arm repeat the last applied command for eight
decisions, then let the same adapter drive. Match the seven other command
streams, not the resulting trajectories. Replay the delayed grid again.
Count changed inputs during the hold separately from subsequent differences.

Require four or more effective cases spanning at least two route bands,
more positive than negative distance changes, no extra aggregate impacts
and no ineligible branches. Compare immediate minus delayed over the full
96 decisions after the hit, including the hold.

## Three matched contacts

| Slot | Cut | Route m | Changed /8 | Immediate m | Delayed m | Impacts immediate / delayed |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 570 | 1,227.52 | 8 | 135.159 | 135.159 | 3 / 2 |
| 4 | 1,058 | 2,170.46 | 8 | 220.402 | 220.402 | 0 / 0 |
| 7 | 1,032 | 2,132.75 | 7 | 189.343 | 188.813 | 16 / 15 |

Slots 0, 1, 3, 5 and 6 did not trigger. No short windows, rescues or
retirements affected the three comparisons. Two route differences were
exact ties, not rounding artefacts. Slot 7 gained 0.531 m. Immediate control
registered 19 impacts versus 17. These counters are not distinct crashes.
The test does not identify effects on finish times or prove that collision
response is absent. The hold and the approach both differ from the previous
study; the two results are not a controlled comparison of approach types.

## Reproduce offline

Requires the original R38 resumed grid summary and recordings, prepared
Home workspace and frozen controllers. One JS worker, no training, 12.52
CPU seconds including children against a 260 s cap. Local summary SHA256:
`5df020b8c1a5fe897b03c432d049e190d80ed11de2b71279fb7219a1a4adbd40`.

```bash
just live-impact-entry --out runs/live-impact-entry-local
just test tests/test_live_impact_entry.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
