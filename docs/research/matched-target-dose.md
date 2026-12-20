# Do the other five roads interfere with learning Village R03?

[Six-source baseline](source-width.md) · [High-exposure specialist](target-only-fit.md) · [Imitation and KL](../learn/imitation.md)

The [R29 specialist](target-only-fit.md) finished twice in three starts, but
saw six times as many target examples as the mixed student. This comparison
removes the other roads' gradients **without** increasing target exposure.

## Matched training

Start from scratch with the same width-256 state policy in each pair. Use the
[verified six trajectories](teacher-disagreement.md): 26,493 pre-action states
from Eight 141 on five roads and 3,839 from Sixteen 151 on `village_R03`.
All six are training sources, not unseen roads. Normalize both actors once on
the full 30,332 states and clone the seed-specific initialization before fitting.

- Use Torch seeds 281–283, Adam at 0.0003, 1,024 updates and a fixed draw
  matrix per seed. Reconstruct the R28 index digest, including the final 40
  target draws per update. Both arms get the **same 40,960 target draws**.
- Forward all 240 observations in each batch. The mixed loss averages
  KL(teacher || student) over five heads and 240 samples. The isolated loss
  uses the last 40 samples only, multiplied by 40/240. At a common set of
  logits, the target gradients are unchanged and the other gradients are zero.
  Subsequent weights and Adam moments can diverge.
- Refit the mixed control and require every tensor to equal the R28 archive.
  Use the verified R28 actor for evaluation. Check normalization and the
  untouched critic across each pair. Freeze all exports before driving.

## Driving gate

Use official JS starts, KartSim `6c631c8`, practice kart 0, reset 999 and greedy
feedback. Reproduce the original mixed scores and target fit. Check actual
rescue counts for all 36 races, and replay every finish on stock JS with
identical actions, time, progress and outcome. A strict finish requires zero
rescues and a verified finish. The isolated arm must gain a strict target
finish over its control in **each** seed. Report the other five roads separately;
the isolated arm never optimizes their labels. Reduced coverage there would
not be forgetting from a pretrained parent. Lower training KL alone does not
establish a driving gain.

## Results

**Removing the other five roads' gradients improved target imitation in all
three pairs, but only seed 283 gained a strict target finish.** The driving
gate failed. Keep the mixed reference for multi-road driving.

Arrows run from mixed to isolated. Joint misses count decisions with at least
one different greedy head on the same 3,839 target demonstration states.

| Seed | Target KL | Joint misses | Target outcome | Target rescues | Other five strict /5 |
|---|---:|---:|---|---:|---:|
| 281 | 0.024059 → 0.001037 | 1,537 → 329 | noProgress → noProgress | 0 → 1 | 4 → 0 |
| 282 | 0.024495 → 0.001042 | 1,574 → 342 | noProgress → noProgress | 1 → 0 | 5 → 0 |
| 283 | 0.024509 → 0.001061 | 1,569 → 336 | noProgress → 122.400 s | 0 → 0 | 5 → 1 |

The target result was 0/3 → 1/3 strict. On the other five roads, strict
coverage was 14/15 → 1/15. The isolated 283 student also finished `village_R01`
without a rescue. Across all six roads the standard counts were 15/18 → 2/18
and strict counts were 14/18 → 2/18. All 18 mixed controls matched R28.

The lowest isolated training KL belonged to seed 281, which did not finish.
The [high-exposure specialists](target-only-fit.md) finished 2/3, but they
used both more target draws and a different loss weight. That comparison
cannot isolate the effect of exposure alone. This test identifies a trade-off
under one optimizer and one set of demonstrations, not a universal conflict
between roads or evidence about unseen layouts.

The 36 starts used 127,063 decisions: 17 finishes, 17 `noProgress` and two
`stuck`. All 87,967 finishing commands replayed. The run used 189.90 CPU
seconds including children. Reference summary SHA256:
`1c5013b764221a063a68690bd2d215a5ce6a28b210b553590f9c7be91ac385ff`.

## Reproduce offline

Use the R28 `runs/source-width-r28` archive (summary SHA256
`3736a4f0be619216d50385b9f42e92301db00aeede281858eef6bf3845bb135c`),
its teacher archives and prepared JS workspace. One local worker, one Torch
thread, 330 CPU seconds including children. Use a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_matched_target_dose.py tests/test_target_only_fit.py tests/test_source_width.py
just matched-target-dose --out runs/matched-target-dose-local
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
