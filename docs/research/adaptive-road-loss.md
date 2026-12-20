# Should a student spend more gradient on harder roads?

[Imitation](../learn/imitation.md) · [Six-source baseline](source-width.md) · [Development panel](width-transfer.md)

A student can see the same number of examples from each road without giving
every road equal influence on an update. Here the number and order of
examples stay fixed. The treatment gives more weight to roads where the
student has recently differed more from its teacher. This is a training
rule, not a road selector at inference time.

## A paired test with a one-batch delay

Use the original R28 teacher bank: Eight 141 on five sources and Sixteen 151
on `village_R03`. Train two width-256 students from the same initialization
for each seed (281, 282, 283). Each uses R28 normalization and exactly the
same 40 draws per road per update, 240 examples × 1,024 updates = 245,760
draws per fit. Use Adam at 0.0003 on the actor only. Require the equal-weight
control to reproduce every archived R28 tensor before accepting its pair.

On each road, compute the mean `KL(teacher || student)` across its examples
and the five action heads. Start each road's exponential moving average
(EMA) at zero. At update `t`:

```text
weight[t] = softmax(EMA[t-1] / 1.0)  # across roads
loss[t]   = sum(weight[t] * road_KL[t])
EMA[t]    = 0.95 * EMA[t-1] + 0.05 * detach(road_KL[t])
```

The first update uses the original uniform reduction exactly. The weights
for each later batch depend only on earlier batches. The EMA is not part of
the gradient graph. A high imitation loss might indicate conflicting teacher
commands, not a difficult road or a likely driving failure.

## Driving gate

Freeze all three new students before scoring. Use ordinary greedy driving
with 82 inputs, no teacher and no road ID. Compare with 48 verified R28/R29
control records. Test the same six source roads and ten development
directions in five folds, official starts, JS `6c631c8`, kart 0 and reset
999. A strict finish requires a stock-replayed finish with zero automatic
rescues. For **each seed**, require more strict gains than losses on the ten
development directions and no lost strict finishes on any source road.
The ten directions have already been inspected. They are not a blind test,
and repeating them across seeds does not create 30 different layouts.

## Results: one source gain, two fewer development finishes without rescue

**No seed passed.** The adaptive students retained the original strict
source finishes and added one, but lost more development finishes than they
gained. Keep the equal-weight baseline for this comparison.

| Seed | Source strict /6, equal → adaptive | Development strict /10, equal → adaptive | Development gains | Development losses |
|---|---:|---:|---|---|
| 281 | 4 → 5 | 6 → 4 | — | `china_R02_rvs`, `mine_R02` |
| 282 | 5 → 5 | 5 → 5 | — | — |
| 283 | 5 → 5 | 6 → 6 | `moonhill_R04` | `mine_R02` |
| Total | 14 → 15 | 17 → 15 | 1 | 3 |

Seed 281 gained a strict `forest_R05` finish in 194.944 s. Seed 282 finished
`village_R03` in 139.104 s **with one rescue**; the other two adaptive
students ended there in `noProgress`. None finished that road strictly.
Including assisted finishes, source coverage changed from 15 to 16 of 18
and development coverage from 18 to 15 of 30. Rescue events changed from
two to one on the sources and from 13 to 14 on development roads.

Development strict counts by fold were 6 → 6, 3 → 3, 6 → 5, 2 → 0 and
0 → 1. The unchanged total for seed 283 hides a road swap, and the two
`mine_R02` losses remove both baseline successes in fold four.

### How much did the weights move?

Across 1,024 updates, the mean weight on `village_R03` rose from the uniform
16.67% to 17.14%, 17.15% and 17.15% for seeds 281–283. The average weights
on the five other roads ranged from 16.54% to 16.61%. These are coefficients
on the road losses, not measured gradient norms. This experiment tested a
small shift in emphasis, not every way of prioritizing difficult examples.

All three equal-weight fits matched the R28 tensors. Each actor had 90,381
parameters. The 48 new starts produced 31 finishes, 11 `noProgress`, four
`fell` and two `stuck` outcomes. Stock JS replay verified all 31 finishes
across 157,254 commands. The study used 177.13 CPU seconds including children.
Local summary SHA256:
`ef5cf44bce69b9d5da7b06719c7ef53986dbf66889bebc484f521e6570df5f73`.

## Reproduce offline

Requires the private R28 and R29 archives, verified teacher bank and prepared
JS workspace. Use one Torch thread, a fresh output directory and a limit of
450 CPU seconds including children.

```bash
just adaptive-road-loss --out runs/adaptive-road-loss-local
just test tests/test_adaptive_road_loss.py tests/test_source_width.py
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
