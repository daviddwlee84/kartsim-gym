# Measuring following, passing and lead retention

[Research log](../index.md) · [Frozen opponents](pack.md#train-against-frozen-opponents) · [Visibility and drafting](traffic-transfer.md)

Does the frozen driver use relative peer information to race better, beyond
knowing a rival is present? **Not consistently on this panel.** With truthful
input it spent more time following, but also much more time behind. It converted
2 of 26 passing opportunities versus 1 of 12, and retained roughly 60% of
threatened leads either way. Both truthful passes came in races it lost.

## Reproduce the comparison

Use a prepared pinned JS workspace, the local Torch environment and trusted
checkpoints. From the child checkout, supply these local inputs:

- `$EXPERT` (frozen parent, SHA256 prefix `222295679c57`);
- `runs/r4-train-visible/last.pt` (seed-21 four-seat adapter, `15e68bee0ec8`);
- `runs/r5-rivals/` containing `single-2.pt`, `eight-2.pt`, `single-3.pt`, `eight-3.pt` in that order;
- `runs/r5-traffic/summary.json` from the [visibility comparison](traffic-transfer.md), including its checkpoint hashes and per-race controls.

```bash
export OMP_NUM_THREADS=1 UV_NO_SYNC=1 UV_OFFLINE=1
just test tests/test_racecraft_probe.py tests/test_traffic_transfer.py
just racecraft-probe --init "$EXPERT"
```

The probe checks the pin and input digests, then reproduces **all 16 draft-on
rows** (fully masked and visible, four rivals, two slots), comparing every
recorded field before running eight presence-only races. All rows matched,
including the masked 8/8 wins and 471 contact ticks. The visible controls are
reused, not counted twice. `runs/racecraft-probe/summary.json` contains the
controls, both arms, window starts and outcomes, pooled counts and full input
hashes. Two runs produced identical files; this is a reproducibility check,
not more samples.

Each run uses one JS `PackEnv` on pin `6c631c8`, two stock karts, contact and
drafting on, catchup off, two laps of familiar `village_R01`. Official starts
are deterministic (`reset(seed=999)` does not randomize the grid). Swap seats
against the same greedy solo policy. The four historical continuations differ
from the seed-1 training rivals but share lineage. No training, new roads or
independent learner seeds are involved.

**Presence only** keeps the focal actor's live mask, own state and weights,
but zeros all eight relative features, including velocity and heading. The
rival, simulator and measurement code see no altered geometry. The fully
masked historical control also removes the presence bit and answers a
different question.

## Reading the counters

Sample before each action while both karts are active (32 ms per decision).
Use the common `route_m`, not displacement from each kart's own grid spot.
A moving sample requires both to advance at least 0.32 m since the previous
sample with no rescue increment. Neither the start nor a stalled kart counts.

- **Following:** The exposure is moving decisions 3–20 m behind on the route.
  Within that band, the rival must also be 3–20 m forward in the focal body
  frame, within 2 m laterally and vertically, with forward-axis dot product
  at least 0.9. Count every decision in uninterrupted runs of at least 16
  (512 ms). This measures position, not slipstream bursts or intent.
- **Opportunity:** Require 16 moving decisions with a 5–20 m route lead for
  the same kart, physical separation at most 22 m and a gap shrinking by at
  least 1 m from first to last. Score the next 96 decisions (3.072 s).
  Windows do not overlap within a role; a long battle can yield more than one.
  Exclude incomplete windows and those interrupted by a nonmoving sample.
- **Pass:** Starting behind, come within 2 m of level on the route and 8 m
  physically during the follow-up, then lead by at least 5 m for its last 16
  decisions. **Retention:** Starting ahead under the same closing threat,
  finish the window with that same sustained lead and never concede 5 m for
  16 consecutive decisions during follow-up. A sustained loss and retake
  is not retention. A clean window has no increase in pair contacts from
  the first setup sample through the final follow-up sample.
- **Failures:** Only wins with both finishers count. Keep all races for
  contact ticks and DNFs. For behavior, drop a rival/slot pair from both
  arms if either race has a nonfinisher. All 32 seat starts in the two
  comparison arms finished. Slowing or making a mistake without stalling
  can still hand a driver a pass; these criteria cannot identify blame.

## Reference counts

| Pooled measure | Truthful (`visible`) | Presence only (`presence`) |
|---|---:|---:|
| Following / jointly active decisions | 512 / 25,994 | 454 / 25,999 |
| Following / moving decisions 3–20 m behind | 512 / 5,138 (10.0%) | 454 / 3,334 (13.6%) |
| Bouts; total following time | 15; 16.384 s | 13; 14.528 s |
| Passes / scored challenges | 2 / 26 | 1 / 12 |
| Clean passes / clean challenges | 2 / 24 | 0 / 7 |
| Retentions / scored threats | 16 / 27 | 12 / 20 |
| Clean retentions / clean threats | 16 / 23 | 12 / 18 |
| Pair-contact ticks across eight races | 543 | 500 |
| Wins / draws / losses | 4 / 1 / 3 | 4 / 1 / 3 |

Excluded challenges (interrupted / short): 9 / 0 truthful, 10 / 1 presence
only. Excluded threats: 7 / 0 and 5 / 1, respectively. The two truthful
passes were against `single-2` and `single-3`, both from slot 0. The one
presence-only pass involved contact.

**What the comparison identifies:** changing the input changes entire race
trajectories, including when the rival closes, how much time is spent behind
and whether contact occurs. Even with matched starts, conditioning on those
later events does not compare the same situations. Windows are correlated,
zero features with a live mask may be unfamiliar, and a frozen checkpoint
cannot establish when or how a tactic was learned. The two clean passes are
worth checking, not proof of deliberate overtaking. Before claiming tactical
benefit, branch from identical pre-challenge states in both arms and replicate
clean conversion and retention advantages across independent training seeds.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
