# Does a smaller PPO update preserve coverage?

[Road diversity](road-diversity.md) · [Selection audit](selection-audit.md) · [Experiment queue](research-queue.md)

## Protocol

From the same compact eight-track parent (`36b5a5e11e98`), train three arms
per seed (91 and 92). Vary **one** factor relative to the control. Base
learning rate and entropy coefficient are 0.0001 and 0.01. Slow changes only
the base learning rate to 0.00003; Quiet changes only the entropy coefficient
to 0.002. Keep the race curriculum and its stage multipliers, reset schedule,
Adam, 16 training layouts, balanced worker counts, initial normalization,
transfer controls and disabled early KL stopping fixed. No tuning on the reserve.

Per arm: strict native, 16 workers × 4 slots, 150 warm-up decisions per slot,
128 steps × 64 rounds = 524,288 training decisions, 32,768 per training road.
Score `last.pt` only. Never mix the native trainer's home evaluations with
the local JS comparison. Two paired seeds are a screen, not confirmation.

Score every final policy and parent on the same local JS workspace: 5 old
and 11 later [development roads](first-visits.md) as the primary panel,
8 added training roads as a retention diagnostic, and the home finish as a
separate guardrail. All are exposed. Use the same stock kart 0, official
starts, deterministic feedback and seed 999. Report every parent finish
lost alongside new gains. To advance, improve primary coverage relative to
control on both seeds, lose no additional parent finishes and retain home.

## Reproduce

On pin `6c631c8`, use a prepared native workspace with the 21 R6 layouts,
the trusted compact parent and two fresh output directories. For scoring,
supply the [original first-visit workspace and reports](first-visits.md).

```bash
just road-updates --init "$GENERALIST" --seed 91 --out runs/update-91
just road-updates --init "$GENERALIST" --seed 92 --out runs/update-92
just score-updates --init "$GENERALIST" --studies runs/update-91 runs/update-92 --visits runs/first-visits-b --out runs/update-score
```

Two initial remote setups attempted to prepare all 32 tracks and stopped
before training at `china_R06` with `load-error:ENOENT`. This is an input
availability failure, not a DNF or evidence that the road cannot be driven.
The replacement protocol separates native training and JS evaluation on
the full panel, with matching track digests, rather than dropping that road.
