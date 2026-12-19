# Does seeing a rival make drafting useful?

[Research log](../index.md) · [Shared PPO](pack.md#train-against-frozen-opponents) · [Team controls](team-transfer.md)

**More bursts, fewer wins.** When drafting was allowed, the unmasked driver
triggered 36 slipstream bursts rather than 20, but won only four of eight
races rather than eight. When drafting was disabled both policies won six.
All 64 seat starts finished. There is no evidence here of a reliable tactical
advantage from seeing a rival.

## Crossed design

Freeze the seed-21 visible adapter from the four-seat training experiment
(SHA256 `15e68bee0ec85b7bec9396e59fee37a6d57fcc2b7f089ab6368da548be58eb75`).
The two training rivals came from seed 1. Now use the single- and eight-track
final continuations from [seeds 2 and 3](round-two.md#paired-replications-on-the-same-four-development-layouts).
They share the same lineage and the familiar `village_R01` road. The opponents
are new to this adapter, **not independent road or learner replications**.

Keep contact on, catchup off, kart 0, two laps and pinned JS `6c631c8`.
Swap both grid positions and turn drafting off and on. For each cell compare
visible and masked peer rows, holding all weights fixed. Record every finish,
including rival DNFs separately, and all draws. Each row below is eight full
races. Sum contacts over both cars as pair-contact ticks; bursts and order
changes belong to the focal driver. A lead requires 5 m for 16 consecutive
decisions. A lost lead is not necessarily a failed defense.

| Draft | Peer input | Wins / draws / losses | Lead gains / losses | Bursts | Contact ticks |
|---|---|---|---|---:|---:|
| Off | Masked | 6 / 0 / 2 | 5 / 5 | 0 | 423 |
| Off | Visible | 6 / 0 / 2 | 5 / 4 | 0 | 363 |
| On | Masked | 8 / 0 / 0 | 9 / 6 | 20 | 471 |
| On | Visible | 4 / 1 / 3 | 11 / 12 | 36 | 543 |

With drafting on, the four masked wins that disappeared became three losses
and a tie. In the visible runs, zeroing the peer input on the identical states
changed 472 of 25,994 proposed actions. Sensitivity and passive speed boosts
are not proof of deliberate following, passing or blocking. Test a training
objective tied to clean, sustained passes before crediting racecraft.

```bash
just traffic-transfer --init "$EXPERT" --adapter "$ADAPTER" --rivals single-2.pt eight-2.pt single-3.pt eight-3.pt --out runs/traffic
```

Use trusted local PPO policies and a fresh directory. The runner rejects
matching file digests from the training roster; reserialisation can change a
file digest, so audit actual policy provenance too. `plan.json` is written
before stepping. The official action replay board has no role in this test.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
