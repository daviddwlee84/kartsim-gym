# Does the driver need more weights or more updates?

[Research log](../index.md) · [Imitation learning](../learn/imitation.md) · [Distillation pilot](distillation.md)

**Both helped fit a frozen teacher.** A 128-wide student trained for 32 epochs
beat a 512-wide student trained for eight on validation KL (0.08155 vs 0.10765,
Adam at 0.001). Given 32 epochs, the wider student did better still (0.06869).
This is an offline diagnostic, not a PPO optimisation or racing result.

## What was held fixed?

- The [home expert](driving-panel.md#reproduce-the-state-panel) supplied logits on
  `village_R01`, simulator `6c631c8`. Use one current 82-value state, not a
  history. The student has two equal-width tanh hidden layers and 13 output
  logits. Counts exclude a critic; this is a fresh imitation model, not a
  resized pretrained checkpoint or the original four-frame ReLU student.
- Fit normalisation on the three training races (seeds 71–73, 9,749 rows),
  floor population standard deviations at 0.001, clamp to ±8, and apply the
  same transform to the validation race (74, 3,244 rows). No cross-race windows.
- Pair seeds 11 and 21 across all twelve recipes. The same seed gives the
  same initial weights *within a width* and the same independently shuffled
  training indices across widths. Keep the last short batch: 39 updates per
  epoch, batch size 256. Adam uses zero weight decay; AdamW uses decoupled
  weight decay 0.01. This compares two recipes, not the optimizer name alone.
- Measure mean KL(teacher || student) in nats, equally weighted over the five
  heads. Exact means all five greedy decisions match the teacher's greedy
  choices on that row, **not** that the recorded sampled controls were replayed.

## Paired means on fixed data

Each row averages two student seeds on the same examples. The last four
columns are epoch 32 (1,248 updates). Lower KL and higher exact are better.

| Width | Parameters | Recipe | LR | Validation KL at 8 | Train KL | Validation KL | Train exact | Validation exact |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | 28,813 | Adam | 0.0003 | 0.15223 | 0.09761 | 0.11274 | 34.91% | 30.50% |
| 128 | 28,813 | AdamW | 0.0003 | 0.15225 | 0.09776 | 0.11284 | 34.86% | 30.46% |
| 128 | 28,813 | Adam | 0.001 | 0.12558 | 0.05068 | 0.08155 | 49.97% | 38.81% |
| 128 | 28,813 | AdamW | 0.001 | 0.12567 | 0.05097 | 0.08155 | 49.92% | 38.81% |
| 256 | 90,381 | Adam | 0.0003 | 0.14345 | 0.07762 | 0.09805 | 41.35% | 34.94% |
| 256 | 90,381 | AdamW | 0.0003 | 0.14347 | 0.07778 | 0.09814 | 41.31% | 34.90% |
| 256 | 90,381 | Adam | 0.001 | 0.11686 | 0.03547 | 0.07401 | 57.11% | 41.54% |
| 256 | 90,381 | AdamW | 0.001 | 0.11696 | 0.03579 | 0.07401 | 56.90% | 41.66% |
| 512 | 311,821 | Adam | 0.0003 | 0.13369 | 0.05760 | 0.08410 | 48.71% | 38.15% |
| 512 | 311,821 | AdamW | 0.0003 | 0.13373 | 0.05777 | 0.08418 | 48.67% | 38.12% |
| 512 | 311,821 | Adam | 0.001 | 0.10765 | 0.02256 | 0.06869 | 65.22% | 44.79% |
| 512 | 311,821 | AdamW | 0.001 | 0.10775 | 0.02285 | 0.06867 | 65.01% | 44.76% |

At 0.001 with Adam, the widest student's largest residual KL was steering:

| Split | Steering | Acceleration | Drift | Booster | Exceed |
|---|---:|---:|---:|---:|---:|
| Train | 0.06190 | 0.00089 | 0.02140 | 0.01626 | 0.01237 |
| Validation | 0.18810 | 0.00666 | 0.06972 | 0.04690 | 0.03209 |

All 24 fits improved both train and validation KL from epoch 2 to 8 and
again from 8 to 32. At width 256, increasing Adam's rate saved 0.02404 in
validation KL at epoch 32, versus 0.00532 for doubling width at 0.001.
Adam vs AdamW differences were small compared with the two-seed variation
at width 512 (Adam: 0.06823 and 0.06916 at 0.001). No optimum was established.

The widening train–validation gap suggests a second limitation beyond fit:
with Adam at 0.001, width 512 gained about 15 percentage points of training
agreement over 128, but only six points on validation. This one validation
trajectory has correlated rows, and all recipes inspected it. Neither the
ability to fit familiar examples nor a low validation loss establishes
[closed-loop driving](round-two.md#matched-students), memory of earlier
observations or generalisation to new roads. PPO also changes the data it
visits, so its learning rate must be judged in a separate control experiment.

## Reproduce

```bash
OMP_NUM_THREADS=1 just capacity-probe --data "$DEMOS" --out runs/capacity
```

Use a fresh output path and the original local `aligned-teacher-v1` data.
The compact teacher SHA256 is `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`;
the `dataset.json` SHA256 is `b584a51b46c85cedc4608eeac03a8675337617410ecaf2f2af9411bbd81b68cf`.
A recollection need not reproduce the exact [teacher logits](round-two.md#seed-2-matched-observations).
`summary.json` records per-head KL and agreement, exact agreement, updates,
parameters and dataset digests. No weights or demonstrations are exported.
The local one-thread run took 33.6 s on Torch 2.15.0. Its epoch 2 and 8 metrics
exactly reproduced an earlier eight-epoch run; those are not extra seeds.
Equal updates do not imply equal compute cost across widths.

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
