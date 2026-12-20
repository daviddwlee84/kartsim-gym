# Can the unadapted driver continue the Expert's approach?

[Approach selection](pass-geometry.md) · [Peer visibility](peer-substitution.md) · [Training controls](pass-demonstrations.md)

**Eight 142 passed cleanly in 0/22 handoffs even without an adapter.** In 20
windows, its own progress fell below the required minimum for at least one
step. The Expert, continuing its own trajectory, converted 9/22. The difference
is not an estimate of how much peer perception helps.

## Same prefixes, different continuations

Use all 22 qualifying R22 histories on Village R01 against Single 141, the
training opponent. Keep JS `6c631c8`, seed 999, practice karts, collisions and
slipstream. Reproduce the original two-seat commands, packet digests, Expert
outcomes and matched yields. Replay from reset through the cut before handing
control to the frozen Eight 142 base. The rival continues live. No training,
new selection, or evaluation rivals. This is one base per prefix, not three
independent base runs for the three adapter seeds.

Apply the same 96-step rule. In order, classify a failed attempt as interrupted,
missing the close approach, missing the sustained lead, or disqualified by
contact. This order prevents double counting. Report contact ticks separately,
including on interrupted attempts.

| Slot | Windows | Expert clean | Eight clean | Interrupted | No close approach | No sustained lead | Eight contact ticks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12 | 5 | 0 | 10 | 1 | 1 | 2 |
| 1 | 10 | 4 | 0 | 10 | 0 | 0 | 2 |

On the nine Expert positives, Eight interrupted eight times and missed the
close approach once. A follow-up replay reproduced all 22 original results
and separated the motion flags by seat. All 20 interruptions involved only
the focal kart advancing less than 0.32 route metres in a step. Neither a
rival progress violation nor a rescue counter change was observed. This is a
route-progress threshold, not a diagnosis of a stall or its cause.

The base handoff already has a floor effect. The [visible and masked adapters](peer-substitution.md)
also failed to convert. Compare a driver generating its own approach against
an adapter on the same base before attributing these failures to peer inputs.

## Reproduce offline

Use the original private `runs/pass-geometry` archive and the digest-checked
[driver inputs](peer-substitution.md). Choose a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_handoff_control.py
just handoff-control --out runs/handoff-control-local
```

The original run used 14.55 CPU seconds and the per-seat replay 19.63, each
with one JS worker and a 100 CPU-second allowance. An intervening attempt ran
out of temporary disk space during setup and produced no observations. On a
constrained system point `TMPDIR` to a writable directory with free space.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
