# Does matching practice per road improve coverage?

[Research log](../index.md) · [Fixed-budget comparison](source-scale.md) · [Research queue](research-queue.md)

**Preregistered, not scored.** Should we spend twice the training budget on a
sixteen-road driver? In [R15](source-scale.md#fixed-budget-results), adding
roads at a fixed budget halved practice per road. This time, match the exposure
of the eight-road control and require a strict improvement in the weakest fold.

## One new driver per seed

Use KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4` and training seeds
**151, 152, 153**. Compare each new driver only with the two frozen R15 drivers
of the same seed. All start from scratch, without a parent checkpoint or
inherited normalization. Use the final actor, not the best Home snapshot.

| Driver | Roads | PPO updates | Training decisions | Decisions per road |
|---|---:|---:|---:|---:|
| Eight (R15) | 8 | 128 | 5,242,880 | 655,360 |
| Sixteen (R15) | 16 | 128 | 5,242,880 | 327,680 |
| Sixteen-long | 16 | 256 | 10,485,760 | 655,360 |

Use `BASE` followed by `ADDED` in the original order. Change only the round
count from the R15 Sixteen configuration: native PPO, `race` schedule, 256
hidden units, initial learning rate 0.0003, no KL early stop, delay or sticky
actions. Keep 16 workers × 10 environments × 256 decisions per update. Exclude
150 warm-up decisions per environment and timed evaluations. The new runs cost
31,457,280 training decisions in total, 5,242,880 extra per seed versus either
short run. This is not a continuation from round 128.

## Frozen scoring protocol

Reuse the exposed development panel: **59 directions grouped into 51 layout
proxies across five folds**. Verify the original screen, fold plan, JS server,
pin and road hashes. Exclude training roads by ID and hash. Do not open the
reserve, replace directions or tune on the scores. These directions were not
used for training, but their previous outcomes are known to the researchers.

Run the ordinary deterministic actor once per direction from the official
start with JS, practice kart and evaluation seed 999. No mirroring, sampling,
search or second attempts. Replay every finish and require identical actions,
time and outcome. Count a DNF as zero. Run Home separately with the same checks;
it is a training road and never enters a fold or the gate.

For each reference report finishes / 59, gained and lost directions, the change
in weakest-fold score, and code 5 and code 6 finishes / directions separately.
Average binary finishes within each proxy, then weight proxies equally within
each fold. Take each driver's minimum over its own five fold means. Use unrounded
scores; the weakest fold may differ between drivers.

## Decision before observing outcomes

Advance only if **every seed** meets all three conditions:

1. Sixteen-long finishes strictly more directions than Eight.
2. Its weakest-fold score is strictly higher than Eight's. A tie now fails.
3. It retains every deterministic code 5 or 6 finish from **either** same-seed
   reference, by direction. A different hard finish cannot offset a loss.
   Stochastic R15 draws do not count.

Sixteen is a secondary comparison except for hard-road retention. A pooled
improvement cannot rescue a failing seed. Withhold the decision for missing,
duplicate or invalid pairs, incomplete grids or verification failures. If the
gate fails, inspect losses before spending more. Even a pass would not isolate
a diversity effect: Eight uses two workers per road and fewer total updates;
Sixteen-long also stretches the training schedule. Three seeds on a reused
panel do not establish performance on unseen layouts.

## Reproduce one seed

Use a prepared training workspace, then transfer the complete seed folder to
the offline scoring host. Repeat for 152 and 153 with fresh output directories.

```bash
just exposure --seed 151 --out runs/exposure/seed-151
just exposure-score --study runs/exposure/seed-151 \
  --reference runs/r15-score/seed-151 \
  --baseline runs/fold-drive-a --screened runs/fold-screen-a \
  --out runs/exposure-score/seed-151
```

Keep inputs, direction IDs, rows and replay files private under `runs/`.
The scorer checks the published R15 aggregate digest at
`runs/r15-analysis/summary.json`, then verifies the matching summary, plan,
rows, recomputed metrics and finish traces. It checks the new training manifest,
source budgets and both checkpoint digests, loading only the flat `actor.pt`
with `weights_only=True`. It never deserializes `last.pt`. The output
`pair_pass` is for one seed only; apply `study_pass` in `scripts/exposure_score.py`
to the three verified summaries before reporting a decision.

## Verify all three pairs

Use the complete training export for each seed, the frozen R15 score root and
one new JS score folder per seed. The scorer checks all 177 new direction rows
against both sets of R15 controls, verifies successful replay digests and
keeps Home separate. In both score roots use `seed-151`, `seed-152` and
`seed-153` subdirectories. Do not mix model selection with the comparison.

```bash
just exposure-report --studies runs/exposure/seed-151 runs/exposure/seed-152 runs/exposure/seed-153 \
  --reference runs/r15-score --scores runs/exposure-score \
  --screened runs/fold-screen-a --baseline runs/fold-drive-a --out runs/exposure-report
```
