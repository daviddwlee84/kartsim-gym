# Does a wider PPO driver finish more roads?

[Research log](../index.md) · [Supervised capacity probe](capacity.md) · [Coverage contract](coverage-registry.md)

The supervised study measured how well a network fit demonstration logits.
This study asks whether **additional PPO practice** at three widths changes
closed-loop driving. It is not a comparison of learning from scratch or a
claim of optimal hyperparameters.

## Paired design

Start with the same eight-track driver used for the [robustness study](robust-training.md).
Use both actor and critic at the indicated width, two tanh layers each. Keep
the parent block of each layer and both normalisers. Randomly initialise new
hidden units but initially set their connections into existing hidden units
and output heads to zero. This preserves the function in exact arithmetic;
roundoff and later training can still change a trajectory. Tests check logits,
values, gradient flow into added output weights and reloading by tensor shape.

| Arm | Hidden units per layer | Initial LR | Optimizer |
|---|---:|---:|---|
| Baseline | 256 | 0.0001 | Adam |
| Wide | 512 | 0.0001 | Adam |
| Widest | 1024 | 0.0001 | Adam |
| Low LR | 256 | 0.00003 | Adam |
| High LR | 256 | 0.0003 | Adam |
| Decoupled decay | 256 | 0.0001 | AdamW, decay 0.01 |

The last arm changes both the optimizer and regularisation relative to the
unregularised baseline. This is a one-factor screen around a baseline, **not**
a full factorial. Seed 41, same eight layouts, `race` stages and fresh optimizer.
8 workers × 8 slots × 128 decisions × 16 rounds = 131,072 training decisions
per arm. Each arm also receives 150 warm-up decisions per slot (9,600 extra
simulator decisions, not PPO training targets). Disable KL
early stopping so each round uses the same minibatch budget. Equal decisions
do not imply equal wall time, memory or FLOPs.

```bash
just ppo-scaling --init "$GENERALIST" --out runs/scaling-41 --seed 41 --rounds 16 --threads 2
```

Score the parent and each reloaded final checkpoint on official starts with
native physics: one deterministic attempt at home and one per previously
examined benchmark layout. Compare finish counts, common-finish times and
terminal progress **within each layout**. Do not select by the home best or
promote an arm to the sealed study from this pilot alone. Rescore promising
arms across training seeds and an independently reviewed family split.

## Seed 41 results

All six start and end digests matched the downloaded files. The 256-wide
parent was the compact historical generalist, SHA256
`36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`.
Colab CPU: 593.3 s including setup, evaluation and download. Parameters count
actor and critic together. Metres are terminal progress on `noProgress`;
all other entries are full finishes in seconds.

| Policy | Parameters | Home s | R01 reverse m | R12 m | China R07 | WKC R04 s |
|---|---:|---:|---:|---:|---:|---:|
| Parent | 177,678 | 109.536 | 332.153 | 227.076 | 138.928 s | 138.192 |
| Baseline | 177,678 | 113.472 | 335.329 | 228.727 | 142.384 s | 134.592 |
| Wide | 617,486 | 113.088 | 332.300 | 224.586 | 140.224 s | 142.560 |
| Widest | 2,283,534 | 119.648 | 335.972 | 227.014 | 138.112 s | 138.336 |
| Low LR | 177,678 | 112.608 | 336.430 | 227.620 | 140.496 s | 137.776 |
| High LR | 177,678 | 109.520 | 332.233 | 227.657 | 2,741.709 m | 137.488 |
| AdamW | 177,678 | 111.344 | 336.475 | 228.742 | 141.792 s | 134.960 |

No continuation exceeded the parent's 2/4 development finishes. Selecting the
fastest home arm would have lost China R07. A roughly 13-fold parameter
increase did not clear either early Village failure. Short continuation from
one parent is not a test of asymptotic capacity: wider nets may need more
training and different schedules. Next, vary road exposure before spending
more compute on width alone. Do not tune on the [reserved inventory](coverage-registry.md).

<!-- related-lessons:begin -->
## Related lessons

- [02 · PPO and GAE](../learn/ppo.md)
<!-- related-lessons:end -->
