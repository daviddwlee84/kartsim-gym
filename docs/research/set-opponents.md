# Does peer ordering matter?

[Research log](../index.md) · [Shared PPO](pack.md) · [Grid sizes](grid-sweep.md)

**A learned set encoder removed the measured order sensitivity. It did not
win more races.** A flat network can give a different weight to the nearest
kart than to the second nearest. Their rows may swap abruptly as they pass.
The [Deep Sets](https://arxiv.org/abs/1703.06114) alternative applies one
learned function to each rival, sums the valid embeddings and supplies the
number of valid rivals separately. Seven missing rivals give a zero embedding
and count zero. The mask is applied after the biased transform too. This
changes model structure, not merely parameter order.

## Paired pilot

Both models keep the [same home expert](driving-panel.md#reproduce-the-state-panel)
frozen (compact SHA256 `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`).
The residual actor and critic start at zero output. Flat has 10,254 trainable
parameters; Set has 10,228, using a shared 8-to-54 tanh transform, a masked
sum and count, then a 64-wide tanh readout. Both see the same normalised
82 ego features and transformed peer measurements. Four seats share one
policy on `village_R01`, practice kart, pinned JS `6c631c8`, collisions and
slipstream on, catchup off, signed route progress reward. No finish bonus or
rank incentive. Seed 41, sampling stream 42, eight 128-step rollouts per arm,
four Adam epochs each (LR 0.0003). Each ran 1,024 world steps and contributed
4,096 active seat decisions, not 4,096 independent races. Training covers
only the opening 32.768 s. No validation or checkpoint selection.

## Same states, different orders

Check exact equality of encoded pre-action inputs across the entire first
rollout before comparing the frozen final models on those same 512 states.
Reverse just the three valid rows, then separately reverse all seven rows,
including padding. Move the corresponding mask bits with their rows.

| Adapter | Reverse | Maximum absolute logit change | Maximum absolute value change | Changes of greedy action |
|---|---|---:|---:|---:|
| Flat | Valid only | 0.003257 | 0.001171 | 0/512 |
| Flat | All | 0.024877 | 0.018184 | 6/512 |
| Set | Valid only | 0 | 0 | 0/512 |
| Set | All | 0 | 0 | 0/512 |

These are training-prefix diagnostics, not unseen traffic. Moving padding to
the front is an artificial stress test. Neural outputs may differ slightly
under floating-point rounding even with symmetric pooling.

## Frozen head-to-head evaluation

Swap slots against the unchanged expert (seed 999). All eight seat starts
finished. No observations are reordered during these races.

| Adapter | Starting slot | Driver (s) | Rival (s) | Pair-contact ticks | Result |
|---|---:|---:|---:|---:|---|
| Flat | 0 | 103.472 | 103.632 | 92 | Win |
| Flat | 1 | 103.392 | 103.456 | 36 | Win |
| Set | 0 | 103.152 | 103.744 | 133 | Win |
| Set | 1 | 103.776 | 103.664 | 73 | Loss |

Set had 206 contact ticks versus 128 for Flat. A single familiar rival, one
training seed and two deterministic grids cannot establish a ranking. A duel
has at most one valid peer and cannot by itself test swaps of multiple live
rivals. The changed interaction and parameterisation also affect the training
trajectories. No evidence here establishes deliberate defense or cooperation.

## Reproduce

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 just set-opponents --init "$EXPERT" --out runs/set-opponents/seed-41 --seed 41
just test tests/test_set_opponents.py
```

Use the compact trusted checkpoint and an already prepared home workspace.
Choose a new output path. `summary.json` records both adapter digests,
per-update training counts, order diagnostics and all duel results. The local
weights contain residual adapters only, not standalone solo policies.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
