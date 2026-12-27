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

### How often did the charge apply?

Each arm supplied 1,572,864 learner decisions across three seeds, excluding
warm-up and evaluation. One decision covers one slot. The logs sum rescue
increments; several can share a decision. The public totals omit the number
of log rows with a positive increment.

| Arm | Increments | Per million decisions | Charged decisions (bounds) | Nominal reward deducted |
|---|---:|---:|---:|---:|
| Original | 273 | 173.569 | 69–273 | 273 × 0.125 = 34.125 |
| Higher | 282 | 179.291 | 72–282 | 282 × 0.500 = 141 |

The 555 increments come from separate trajectories. Of the 106.875 difference
in deductions before rounding and scaling, 105.75 is the surcharge on the
higher-cost trajectories and 1.125 is the nine additional increments priced
at the original rate. Other reward terms can offset a charge.

The pinned simulator checks low height and a reset request on the same vehicle
reference, even if the first reset replaces the vehicle. A successful reset
clears the slow-speed timer, ruling out a third increment that tick. Two ticks
per decision therefore allow at most four increments by code structure; the
episode rescue limit is checked afterwards. Whether four can occur is unknown.
Dividing each seed's count by four and rounding up gives lower bounds of
21 + 22 + 26 and 23 + 22 + 27 charged decisions, respectively.

### How far could the surcharge reach?

**Conditional calculation.** Keep the higher-cost samples, actions, values,
episode boundaries and each positive reward divisor `s[t]` fixed. Remove only
the surcharge on `n[t]` increments. In one slot, the change in generalized
advantage estimation (GAE) before minibatch normalization satisfies:

```text
D[256] = 0
D[t] = 0.375 n[t] / s[t] + γ λ (1 − done[t]) D[t+1]    (t = 255 down to 0)
```

The report specifies 256 decisions per rollout. The training defaults and
manifest checks support γ = 0.997 and λ = 0.95 indirectly; the public table
does not list those run parameters. A rescue on the last step of an episode
still contributes there and earlier in that episode. Termination, truncation
and rollout boundaries stop propagation. The truncation bootstrap stays fixed.

In exact arithmetic, **72–72,192 distinct higher-cost decisions** could have
changed advantages (about 0.00458%–4.58984%). Each charged decision contributes
at least to itself. Each of 282 increments reaches at most 256 decisions,
including its own. Contributions add where they overlap; count each decision
once. Exact coverage requires event positions and episode boundaries by slot.

For one increment, the contribution `k` decisions earlier in the same slot,
episode and rollout is `r^k` times its immediate contribution, with
`r = γ λ = 0.94715`. It first falls below 50%, 10% and 1% at lags 13, 43 and
85, respectively, if those lags exist. At lag 64 it retains about 3.096%.

What share of the **total direct change** comes from lags of 64 or more?
Let `L` count reachable decisions including the source. The share is zero
for `L ≤ 64`; otherwise it is `(r^64 − r^L) / (1 − r^L)`, which increases
with `L` to at most about 3.09591% at `L = 256`. For multiple increments,
weight each share by that source's total direct change, adding overlapping
contributions. The same bound holds with different frozen positive divisors
at each source. The share requires a nonzero total.

Float32 rounding can hide small changes. Recomputing reward scales or
normalizing advantages can affect other samples. These bounds establish no
gradient size, causal effect on driving or training benefit.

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
