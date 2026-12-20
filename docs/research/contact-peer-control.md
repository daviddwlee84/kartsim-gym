# After contact, does seeing opponents help?

[Live impact orders](impact-orders.md) · [Mixed grid](pack-mixed-grid.md) · [Recovery](../learn/recovery.md)

**The commands changed in every eligible window. Route gains split four
better, four worse and four tied.** Focal impact counts were identical in
each pair. Only one of the two orders met the registered criterion.

## Change visibility, not response time

Use the frozen R44 starts, including four missed triggers. On the 12 matched
hits, replay all eight drivers through the original cut. Both branches now
act immediately. Keep the seed-11 adapter and its own observations intact.
Visible gets the live peer rows. Masked clears the focal mask starting at
the first decision **after** impact. Other drivers keep their recorded
commands, not necessarily their trajectories.

Use JS `6c631c8`, `village_R01`, kart 0, reset 999, collisions and slipstream
on, catchup off. No new training. Check the R44 plan, weights, order, cut and
command digests. Reproduce the original Visible branch with matching state
history and score. Replay every Masked branch again and check the packets.
The window covers the next 96 decisions (3.072 s), excluding the hit itself.

A passing order needs at least four changed pairs across two 500 m bands,
more positive than negative route differences, no increase in total focal
impacts and no rescue or retirement in the window. Require both orders.

## Results

Distance is signed route gain for Visible minus Masked. Command changes count
decisions differing between branches, not necessarily a direct reaction to a
peer on every step: after the first change the input histories can diverge.

| Order | Slot | Different commands /96 | Distance difference (m) | Focal impacts V / M |
|---:|---:|---:|---:|---:|
| 3 | 0 | 71 | −1.015 | 6 / 6 |
| 3 | 2 | 40 | +0.242 | 0 / 0 |
| 3 | 3 | 15 | 0 | 18 / 18 |
| 3 | 4 | 10 | −0.031 | 0 / 0 |
| 3 | 5 | 3 | 0 | 0 / 0 |
| 3 | 6 | 64 | +0.675 | 0 / 0 |
| 3 | 7 | 69 | −3.023 | 0 / 0 |
| 5 | 0 | 4 | 0 | 0 / 0 |
| 5 | 1 | 25 | −0.232 | 0 / 0 |
| 5 | 3 | 55 | +1.258 | 0 / 0 |
| 5 | 4 | 12 | +0.027 | 1 / 1 |
| 5 | 7 | 47 | 0 | 0 / 0 |

Order 3 had two gains, three losses and two ties. Order 5 had two gains,
one loss and two ties. Each covered four bands. Order 3 slot 1 and order 5
slots 2, 5 and 6 never triggered. No pair was dropped for an interruption,
retirement or rescue. In order 3 slot 5, the large immediate-versus-delayed
gain from R44 became an exact route tie when both drivers acted immediately.
That earlier comparison did not isolate the benefit of seeing opponents.

These are the same events as R44, not 12 additional independent impacts.
They do not measure long-term finishes, passing or reciprocal cooperation.

## Reproduce offline

Requires the R38 grid plan, the completed R44 resumed orders, the frozen
roster and the prepared Home workspace. One JS worker, 43.06 CPU seconds
including children against a 300 s cap. Local summary SHA256:
`9dd76fc07951e77d7c9ab483ebcf99ebf760f1aec87cd2fbcaeaa9d6839a74bd`.

```bash
just contact-peer-control --out runs/contact-peer-control-local
just test tests/test_contact_peer_control.py tests/test_impact_orders.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
