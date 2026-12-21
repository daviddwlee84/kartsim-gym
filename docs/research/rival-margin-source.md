# Which part of the driver sets the acceleration margin?

[Evaluation](../learn/evaluation.md) · [Rival score changes](rival-lift-logits.md) · [Set adapter](set-opponents.md)

**The frozen solo actor supplied more than half the acceleration gap at
184/184 pre-impact offsets, on both branches.** The solo and full models
both chose Forward throughout. The contribution ranged from 98.78% to
100.56% of the combined margin. Above 100% means the residual opposed part
of the original preference. These are logit differences, not probabilities.

## Compare the same two actions

Keep every [R96](rival-lift-logits.md) offset: 13 matched approaches on the
familiar `village_R01` road, R79 seed-41 Set adapter and Home expert parent,
JS `6c631c8`, practice karts, reset 999, collisions and slipstream on,
catchup off. Replay the normal and lift Visible branches and reproduce the
R96 scores, commands and pre-impact windows. No new training or opponents.

For each head, fix the winner and runner-up from the **full factual scores**
for that branch, breaking ties by action index. Let `g` subtract the runner-up
score from the winning score. The gap decomposes into:

- **Solo:** `g(base)` on the same ego state, without the adapter.
- **Presence:** `g(count-only) - g(base)` with measurements zeroed and the
  original mask. This includes the adapter's ego-dependent correction and
  bias, not just the causal effect of the number of opponents.
- **Measurements:** `g(full) - g(count-only)` from restoring all peer rows.

Rebuild both score vectors from the solo actor and the corresponding adapter
outputs. The three signed parts must sum to the full gap. Re-ranking each
component separately would destroy that identity. This is not the much
smaller R96 **change between two sets of measurements**.

## Results by head

Values are means in logit units, averaging both factual branches within
an offset first. **Majority** counts offsets where Solo exceeds half of a
positive full gap on both branches. **Different** counts offsets where the
solo choice differs from the full choice on either branch. Rows are rounded.

| Karts | Head | Solo | Presence | Measurements | Full gap | Majority | Different |
|---|---|---:|---:|---:|---:|---:|---:|
| 3 | Steering | 1.526346 | −0.086040 | −0.016023 | 1.424282 | 21/26 | 3 |
| 3 | Acceleration | 19.237588 | −0.048438 | −0.000659 | 19.188492 | 26/26 | 0 |
| 3 | Drift | 6.375692 | −0.074198 | −0.005928 | 6.295567 | 26/26 | 0 |
| 3 | Booster | 0.555418 | 0.009979 | 0.001650 | 0.567048 | 25/26 | 1 |
| 3 | Exceed | 0.599066 | 0.076922 | 0.010413 | 0.686401 | 20/26 | 4 |
| 5 | Steering | 1.523221 | −0.048636 | −0.010615 | 1.463970 | 52/56 | 0 |
| 5 | Acceleration | 18.575470 | 0.038891 | 0.011865 | 18.626226 | 56/56 | 0 |
| 5 | Drift | 3.140276 | −0.004990 | −0.000750 | 3.134536 | 56/56 | 0 |
| 5 | Booster | 1.314216 | 0.041308 | 0.011608 | 1.367133 | 53/56 | 2 |
| 5 | Exceed | 0.892718 | 0.069772 | 0.016204 | 0.978694 | 48/56 | 6 |
| 8 | Steering | 0.953741 | −0.072330 | −0.001368 | 0.880044 | 83/102 | 12 |
| 8 | Acceleration | 17.583229 | −0.001216 | 0.002762 | 17.584775 | 102/102 | 0 |
| 8 | Drift | 4.644908 | −0.027198 | 0.000426 | 4.618136 | 101/102 | 1 |
| 8 | Booster | 1.016564 | 0.021788 | 0.012265 | 1.050616 | 89/102 | 5 |
| 8 | Exceed | 0.769171 | 0.160631 | −0.002138 | 0.927664 | 76/102 | 14 |

All three sizes passed the registered 90% acceleration criterion. But the
adapter is not silent across the board: steering differed from the solo
actor on 15 offsets. This is a same-state comparison with the whole adapter
removed, not evidence that slowing the rival changed steering. Offsets are
correlated within starts. Test fixed residual scales first on the archived
states, tracking changes to other heads and comparing normal with lift.
Nothing here establishes that braking would be appropriate or safer.

## Reproduce offline

Requires R96 and its verified private inputs. All 26 full replays matched
86,939 world decisions. Cost: 83.45 CPU seconds including children (320 s
limit), 84.01 s elapsed. Summary SHA256:
`3a86117882dc87f8035293c2bca111c57149d3a3a372e7d2548b37256623a9a5`.

```bash
just rival-margin-source --out runs/rival-margin-source-local
just test tests/test_rival_margin_source.py tests/test_rival_lift_logits.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
