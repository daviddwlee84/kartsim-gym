# Does a higher rescue cost improve driving?

[Training signal](rescue-signal.md) · [Zero-rescue coverage](rescue-coverage.md) · [Eight-road parent](scratch-screen.md)

**Keep the original charge.** Raising it from 2.5 to 10 metres reduced
zero-rescue finishes from 76/177 to 73/177 and standard finishes from 82/177
to 80/177. Only seed 222 passed the paired rule. This tests one continuation
recipe, not whether rescue penalties are useful in general.

## Paired continuation

Start all six continuations from the same final Eight 143 scratch actor, SHA256
`3e5e2cbb91a96725500922e658cf0287a58e5e41fa7d7c7f140147b85a357c28`.
Reuse the eight training roads, not the 59 scored directions. No new roads or
reserved families. This is a development ablation, not a first visit by the
researchers. No evaluation action or successful trajectory is a training target.

For seeds 221, 222 and 223 compare the original 2.5 metre rescue charge to a
10 metre charge. Both JS training workers use the same observer. The extra
arm subtracts 0.375 reward per increment before float32 rounding. The stock
server handles evaluation. Keep event counts separate from the resulting
coverage: fewer training rescues need not mean more test finishes.

Use the base preset on KartSim `6c631c8`, 8 workers × 8 slots × 256 decisions ×
32 rounds, four epochs, minibatch 1,024, Adam learning rate 0.0001, entropy
0.01, no KL early stop. That is 524,288 learner decisions per arm and seed,
65,536 per training road, plus 9,600 warm-up decisions per run. The warm-up
does not count as learner exposure. Use the final exported actor, never the
fastest Home snapshot. Keep a pair even if no rescue occurred during learning.

A local one-round smoke (seed 221) had one warm-up rescue per arm and zero
learner rescue events. Both final actors were byte-identical. Do not count
this smoke as a replication. The shared worker also reproduced all four
fixed-action signal controls after the change to per-worker event logging.

## Evaluation rule

Verify the actor, training protocol, seeds, track hashes, worker schedule and
event logs. Use the same 59 development directions and groups as the original
paired comparison. Each final actor uses the stock JS server, greedy actions,
practice kart and official start seed 999. For every finish, replay the commands
through the counter probe, checking observations, progress, clock, outcome and
time. Preserve nonfinishers in both denominators. Their rescue counts are not
measured. Do not infer failure mechanisms from the outcome code.

Require **more zero-rescue finishes** without a decrease in ordinary finishes
or either weakest-fold score, for all three seeds. Within each fold, weight
road proxies equally, averaging their directions first. A pooled gain alone
does not pass. Count paired gains and losses on the same directions; neither
different seeds nor repeated actions supply new road families.

## Results

Each cell compares **original → higher cost**. The 59 directions repeat for
each seed; they are not 177 independent roads. Folds use the same proxy weights
as the original development panel.

| Seed | Training rescues | Standard /59 | Zero-rescue /59 | Weakest standard fold | Weakest strict fold | Strict gains / losses |
|---|---:|---:|---:|---:|---:|---:|
| 221 | 82 → 89 | 28 → 25 | 25 → 21 | 36.36% → 33.33% | 27.27% → 25.00% | 4 / 8 |
| 222 | 88 → 88 | 26 → 26 | 24 → 26 | 22.22% → 36.36% | 22.22% → 36.36% | 5 / 3 |
| 223 | 103 → 105 | 28 → 29 | 27 → 26 | 36.36% → 44.44% | 36.36% → 36.36% | 4 / 5 |

The six continuations used 3,145,728 learner decisions plus 57,600 warm-up
decisions. The first column excludes warm-up. Both arms failed every code 5–6
start. Across 354 starts, 162 finishes replayed exactly (799,062 decisions),
with 113 `noProgress`, 44 `fell` and 35 `stuck` endings. The three local score
runs used 1,196.02 CPU seconds in total. The two overlapping CPU training jobs
took 790.5 and 556.3 seconds including transfer and setup.

### Exploratory paired transitions

Rows are original-cost outcomes, columns are higher-cost outcomes for the same
seed and direction. Assisted means at least one automatic rescue in a finish.

| Original cost | Zero rescues | Assisted | DNF |
|---|---:|---:|---:|
| Zero rescues | 60 | 0 | 16 |
| Assisted | 0 | 2 | 4 |
| DNF | 13 | 5 | 77 |

None of the six assisted finishes became rescue-free. The thirteen new strict
finishes came from previous DNFs, while sixteen previously strict finishes
were lost. This comparison was added after inspecting individual results and
does not change the decision rule. It compares trained policies, not a replay
with the rescue mechanism disabled.

## Reproduce

Use the prepared eight-road JS training workspace and a trusted tensor-only
actor export. Run each seed separately. The scoring host also needs the R15
fold workspace and the R20 probe. All output directories must be new.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
for seed in 221 222 223; do
  just rescue-incentive --parent "$EIGHT_143" --seed "$seed" --out "runs/cost/seed-$seed"
  just incentive-score --study "runs/cost/seed-$seed" --out "runs/cost-score/seed-$seed"
done
# A single identical worker digest needs no extra evidence. For the R22 archive:
just incentive-score --study runs/cost-score --aggregate --rebuild "$R22_PROOF" --out runs/cost-report
```

The training process creates a temporary local bundle. Transfer only the
registration, `pair.json`, per-arm `actor.pt`, manifest, summary and event
logs for scoring. Do not share simulator files, weights or action tapes.

### Worker identity

The first aggregation failed because the three training bundles had different
raw digests. The stock server and actor inputs matched. A separate build-only
Colab run reproduced all three archived SHA256 values, using the entry path
from each training manifest. The only differing line was esbuild’s source
comment at line 149509. The normalized digest was
`1ef81fee3b3899df179ce56351009fcc471b978b6fdc63ae828639335e4b995d`.
No model was trained during the 195.0 s rebuild.

Run `just incentive-rebuild --inputs "$SPEC" --out "$R22_PROOF"` in a fresh
matching Linux build environment. The private JSON spec has `stock` (stock
server digest) and `workers`, keyed by decimal seed strings, each with `raw`
(the original training digest) and `basename` (the temporary directory name
from the parent of the recorded init file). Use the same checkout, compiler
and directory layout. No model weights are needed. The aggregator only accepts
the pinned R22 evidence file, checks each raw digest, stock server, pin and
comment location, and still rejects mixed workers without verified evidence.
The verified report SHA256 is
`c43afe10e3637fef7b2f8ea062a50b95f79bdb1c5568d325d0fe49cd8aeb93c8`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
