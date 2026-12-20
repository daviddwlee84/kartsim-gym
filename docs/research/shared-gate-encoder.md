# Should the five route gates share an encoder?

[Imitation learning](../learn/imitation.md) · [Adjacent gate directions](gate-turns.md) · [Equal-size feature comparison](gate-appendix.md)

## What changes?

The simulator supplies 82 numbers. Five consecutive groups describe the
upcoming gates, each with three position components and two horizontal
normal components. After the usual per-column normalization, a small network
predicts a correction for each group and adds it back to that gate. The
remaining 57 features pass through unchanged. The original width-256 actor
still receives all 82 values in order and can combine information across gates.

- **Separate:** each gate uses its own four hidden units. No unit contributes
  to more than one gate.
- **Shared:** the same 20 hidden units process each of the five gates. There
  is no averaging across gates, recurrence or attention.

Each hidden unit has five input weights, one bias and five output weights.
There is no output bias. Both designs add `20 × (5 + 1 + 5) = 220` trainable
parameters. They do **not** match compute: the shared encoder evaluates 100
hidden activations per observation versus 20 for Separate. Its per-gate
width also differs. This compares two allocations of a parameter budget,
not the effect of weight sharing at equal per-gate width.

## Matched experiment

Use the six original teacher trajectories and R28 draws, seeds 281–283,
240 examples per update, 1,024 Adam updates at 0.0003. Start each pair
from identical tensors and zero the residual output weights. Require both
actors to reproduce the initial unmodified actor logits on every training
example. Train the actor and gate encoder together; keep normalization and
the critic fixed. The two checkpoint shapes match, so the loader verifies
which routing rule to use rather than inferring it from tensor sizes.

Freeze all six policies before greedy evaluation. For each policy, drive
six source roads and the ten R29 development directions on JS `6c631c8`,
stock kart 0, reset 999. Count rescues and replay every finish on stock JS.
A strict finish requires zero rescues. The 96 new starts are separate from
the 48 original control records. The development directions were not used
for training, but have been inspected. No reserved road is opened.

For every seed, Shared must gain more strict development finishes than it
loses against Separate, without losing a strict training-road finish. Also
compare each arm with the original 82-input student separately. Beating a
weaker control would not establish progress over the original model.

## Results: the original driver still led on development roads

**Only seed 283 passed against Separate. Neither encoder passed against the
original model in any seed.** Shared scored 13/30 strict development finishes,
compared with 14/30 for Separate and 17/30 for Original. Keep the original
82-input model as the reference.

| Panel | Driver | Finishes | Strict finishes | Rescue events |
|---|---|---:|---:|---:|
| Six training roads | Original | 15/18 | 14/18 | 2 |
| Six training roads | Separate | 15/18 | 15/18 | 0 |
| Six training roads | Shared | 15/18 | 15/18 | 0 |
| Ten development directions | Original | 18/30 | 17/30 | 13 |
| Ten development directions | Separate | 16/30 | 14/30 | 14 |
| Ten development directions | Shared | 14/30 | 13/30 | 20 |

Rescue events include multiple events in one race and events in failed runs.
The columns below give strict counts in **Original / Separate / Shared** order.
Gains and losses compare Shared with Separate only.

| Seed | Training /6 | Development /10 | Development gains | Development losses |
|---|---:|---:|---|---|
| 281 | 4 / 5 / 4 | 6 / 5 / 4 | `beach_R03` | `moonhill_R04`, `wkc_R06` |
| 282 | 5 / 5 / 6 | 5 / 5 / 4 | None | `china_R02_rvs` |
| 283 | 5 / 5 / 5 | 6 / 4 / 5 | `moonhill_R04`, `wkc_R06` | `china_R02_rvs` |

Seed 283 improved from four to five development finishes without losing a
training finish against Separate. Against Original, however, it gained only
`moonhill_R04` and lost `china_R02_rvs` and `mine_R02`. The apparent win
therefore depends on the reference. Seed 282 finished `village_R03` in
130.208 s without rescue and completed all six training roads strictly, yet
lost development coverage. Seed 281 lost `forest_R05` against Separate.

Across the five development folds, Separate → Shared strict counts were
5 → 6, 2 → 2, 6 → 4, 0 → 0 and 1 → 1 out of six starts each. The aggregate
result does not show a reliable transfer benefit from this parameter allocation.
It does not rule out other ways of modelling a sequence of gates.

Both actors had 90,601 parameters. All 60 finishes in the 96 new starts
matched stock JS replay (304,305 commands). The other starts ended in
`noProgress` (22), `fell` (10) or `stuck` (4). The study used 316.28 CPU
seconds including children. Local summary SHA256:
`c321e1beff8ca6b576cd8e3bc8857565d67757a4f2e37cfd81c79c94375854fa`.

## Reproduce offline

Requires the private R28/R29 archives, the verified teacher bank and the
prepared JS workspace. Use a fresh output directory, one Torch thread and
one JS worker at a time. CPU limit: 450 seconds including children.

```bash
just shared-gate-encoder --out runs/shared-gate-encoder-local
just test tests/test_shared_gate_encoder.py tests/test_gate_appendix.py
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
