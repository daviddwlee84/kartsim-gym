# Do two scratch drivers cover the same roads?

[Fold-drive panel](fold-drive.md) · [Split audit](fold-audit.md) · [Research log](../index.md)

**All three seed pairs improved in direction count and weakest-fold score.** Does the eight-road driver finish more directions
without reducing coverage on its weakest fold? Compare two final policies,
not the historical fold-drive scores. This is an exposed development panel,
not a new blind test or a way to select a training checkpoint.

## Inputs fixed before scoring

Both PPO runs start from scratch (`parent: null`). Each gets 128 updates of
8 workers × 20 environments × 256 decisions, or 5,242,880 decisions. The
`single` driver (training seed 141) practices only Home (`village_R01`). The
`eight` driver (seed 142) gets 655,360 decisions on each of the eight
`road_diversity.BASE` tracks, including Home. The scoring keys `parent` and
`candidate` mean `single` and `eight` respectively, **not** ancestry.

Check the `scratch-pair-v1` plan, both PPO budgets by track and both final
checkpoint and actor digests against the study summary. Hash `last.pt` only;
load the flat `actor.pt` state dictionaries with `weights_only=True` on CPU.
No best checkpoint, adaptation, search, route-specific policy or retry.

Use the [revised fold-drive registration](fold-drive.md#reproduce) and its
screened JS workspace at KartSim `6c631c8`. Check the pin, server, screen and
plan digests. Match all eight training tracks to the screen history and local
track bytes. Reject any source ID or byte overlap with the 59 directions.
Keep the registered geometry grouping, including the merged village proxy;
the whole-loop screen cannot rule out shared corners. Do not access reserved
roads or substitute failed directions.

## Scoring and interpretation

One deterministic official JS start per driver and direction, stock kart 0,
seed 999, one CPU thread. Run Home separately for each driver as an in-training
diagnostic only. Replay **every** finish, including Home, requiring identical
actions, outcome and time. A DNF counts as zero. A backend failure, incomplete
or duplicate grid, changed input or replay mismatch invalidates the comparison.

- **Primary:** average binary finishes within each proxy, average proxies equally
  within each of five folds, then take each driver's minimum fold mean.
- **Secondary:** average all 51 proxy means equally and report unweighted
  finishes out of 59, with gained and lost directions. Report differences as
  `eight` minus `single`. Home never enters these denominators.
- More directions with no weakest-fold decline motivates a matched-seed
  replication. Otherwise report the tie, loss or trade-off; do not substitute
  Home or the pooled score for the primary measure. Training seeds differ and
  there is only one run per arm, so this cannot isolate a causal effect of
  training grid size.

## Measured model-held-out coverage

Neither scratch driver saw any of the 59 test directions during training.
Both manifests had null initialization. Each used 24,000 extra warm-up
decisions and fixed `last.pt`. The two runs took 1,512.3 s in one CPU wrapper
including setup and transfers. No additional exposure to the 114 reserved
entries. This is one independent initialization per arm; distinguish training
exposure from researcher exposure. Replicate with paired seeds before
attributing the difference to road diversity alone.

| Metric | Single 141 | Eight 142 |
|---|---:|---:|
| Finishes | 6/59 | 21/59 |
| Folds 1 / 2 / 3 (%) | 18.18 / 18.18 / 0 | 36.36 / 45.45 / 25.00 |
| Folds 4 / 5 (%) | 10.00 / 11.11 | 30.00 / 38.89 |
| Weakest fold | 0% | 25.00% |
| Pooled equal-proxy | 11.76% | 35.29% |
| Worst proxy | 0% | 0% |
| Forward / reverse | 6/52 · 0/7 | 19/52 · 2/7 |
| Code 2 / 3 / 4 | 4/12 · 2/27 · 0/16 | 7/12 · 11/27 · 3/16 |
| Code 5 / 6 | 0/3 · 0/1 | 0/3 · 0/1 |
| Home diagnostic | 136.496 s | 144.960 s |

Eight gained 16 and lost one direction relative to Single. The minimum fold
improved, but 38 directions remained unfinished. Both reverse finishes
(`china_R02_rvs` and `village_I02_rvs`) count as directions, not new families.
All 27 test finishes and two Home diagnostics replayed. Reference rows SHA256
`073e87f1180bc23f3ed747d6a74ba1fa34e5eb4dd1af9103b7bfa502365fd7c1`.

### Post-hoc reflection

Repeat with `--mirror` and a fresh output directory. Keep the [earlier
inference rule](mirror-probe.md) unchanged. Single fell from 6 to 3/59 (no
gains, three losses); Eight rose to **24/59** (seven gains, four losses).
Eight reached 42.16% equal-proxy coverage but its weakest fold declined from
25.00% to 11.11%. Home took 141.600 and 143.600 s respectively. All finishes
replayed. These are the same weights and roads. Retain ordinary inference for
the primary comparison; do not choose different inference rules per road.

## Seed-matched follow-up protocol

The initial screen was exploratory. Without changing the source roads, budget,
optimizer or final-weight rule, train the missing Eight 141 and Single 142 in
one batch and a new complete 143 pair in a second. The original actors remain
frozen. Only 143 is a completely new training seed. The original and follow-up
VM packages differ by an optional lag hook that is disabled for every scratch
run. All use the same pin and immediate proposal path. Seed pairing controls
initialization, not the different state distributions or all VM variation.

Require more finishes and higher weakest-fold completion for **each** seed.
Use ordinary inference only. No mixture, per-direction adaptation or choice
between reflection and ordinary inference. Verify manifest arguments, null
initialization, actor and checkpoint digests and all replays. Report paired
gains and losses. An aggregate total over three seeds is not 177 independent
roads. The 59 directions are model-held-out but researcher-exposed.

```bash
for schedule in counterpart paired; do
    just fresh-driver --schedule "$schedule" --out "runs/train-$schedule"
    just fresh-score --study "runs/train-$schedule" --schedule "$schedule" --baseline runs/fold-drive-a --screened runs/fold-screen-a --out "runs/score-$schedule"
done
just paired-scratch --studies "$STUDY" runs/train-counterpart runs/train-paired --scores runs/fresh-score-a runs/score-counterpart runs/score-paired --screened runs/fold-screen-a --baseline runs/fold-drive-a --out runs/paired-analysis
```

The optional `--legacy` flag on `paired-scratch` adds a separate JS run
on the five older development directions per actor. These are diagnostics,
not part of the 59-direction comparison. In particular, R01 reverse shares
its family with Home. Do not describe it as family-held-out.

## Matched results

The follow-up met its screen on each seed, not just in aggregate. Gained and
lost count Eight vs Single within the same seed. Fold percentages weight
proxies equally, not directions.

| Seed | Single / 59 | Eight / 59 | Gains / losses | Minimum fold, single → eight | All proxies, single → eight |
|---|---:|---:|---|---|---|
| 141 | 6 | 26 | 22 / 2 | 0% → 33.33% | 11.76% → 46.08% |
| 142 | 10 | 21 | 12 / 1 | 9.09% → 25.00% | 15.69% → 35.29% |
| 143 | 7 | 28 | 21 / 0 | 0% → 36.36% | 11.11% → 48.04% |

Across the same 59 directions, **23/177 vs 75/177** (12.99% vs 42.37%,
+29.38 percentage points). Only three paired training seeds, two partially
observed before the follow-up. Each of the three Eight models finished 2/7
reverse directions, but none finished a code 5 or 6 direction. Fifteen
directions were solved by every Eight actor, 33 by at least one; the latter
is not single-driver performance. On the separate five older development
roads, Single finished 1, 1 and 2; Eight finished 2, 2 and 2. None of the six
finished R01 reverse or R12.

The complementary and paired wrappers took 1,243.7 and 1,700.4 seconds in
parallel. The 354 primary rows cover 31,457,280 training decisions in six runs
including the two reused runs, not counting warm-up or evaluation. Verified
all finish recordings and checked the three score digests. Combined report
SHA256 `7a9a4e23d2bc708c1c386af214d8927fe236945fdc7080f3a2a0fc9591644156`.

### Reflection sensitivity across seeds

All six actors also ran with `--mirror`, not included above. Single finished
3, 14 and 11; Eight finished 24, 24 and **33**. The last result belongs to one
actor, Eight 143, and is a post-hoc observation, not a selected universal
model. Eight 141 dropped two directions in net coverage; Eight 142 lost
weakest-fold coverage as reported earlier. Even Eight 143 with reflection
finished only 3/7 reverse and 0/4 code 5–6 cases. Prioritize a separate
training-diversity study over choosing an inference rule per track.

## Independent model averaging

Apply the same arithmetic mean to raw logits from the three Eight policies
on every decision. Each network first uses its own normalization. No route ID,
weight fitting, mirror or per-track choice. Use the same 59 exposed directions,
JS controls and replay requirements. Compare against the strongest individual
unreflected actor (143) chosen after seeing its score. This costs three actor
passes per step. It is not the previous [majority vote](road-vote.md).

The blend completed 25/59 vs 28/59 for 143 (two gained, five lost). Its
weakest fold declined from 36.36% to 27.27%. Equal-proxy coverage was 43.14%,
reverse 2/7 and code 5–6 coverage 0/4. The gate failed. The union of successes
across policies does not guarantee one effective ensemble.

```bash
just scratch-blend --screened runs/fold-screen-a --baseline runs/fold-drive-a --out runs/scratch-blend
```

## Did the blend or mirror finish new directions?

The blend drove once per direction. Its 25 finishes matched the mean of
the three unreflected Eight drivers: `(26 + 21 + 28) / 3 = 25`. It gained
two directions over 143 and lost five. Either gain could already belong to
141 or 142, so the blend added **zero to two** directions beyond the three
drivers' combined coverage.

[Reflection](mirror-probe.md#what-is-reflected) ran the same weights twice
per decision. Across the three Eight seeds, finishes rose from 75 to 81 in
177 starts. Matching by seed and direction reveals **at least 12 gains
and at least six losses**. Seed 142 gained seven and lost four, yet
its weakest fold fell from 25.00% to 11.11%. Seed 143's net gain requires
at least five gains, and 141's net loss requires at least two losses.

Mirrored 143 alone and the three unreflected drivers' post-hoc union each
covered 33 directions. Both missed all four code 5–6 directions, so they
shared at least `33 + 33 − 55 = 11` finishes and at most 33. Identifying
the overlap requires results by direction. These exposed-road comparisons
count finishes even with rescues. The tables give no rescue-free comparison
or timing measurements for the extra forward passes.

## Reproduce after training

Use a completed local scratch study and a new output directory. Keep plans,
rows, summaries, checkpoints and action archives under `runs/`, outside Git.

```bash
just fresh-driver --out "$STUDY"
just fresh-score --study "$STUDY" --screened runs/fold-screen-a --baseline runs/fold-drive-a --out runs/fresh-score-a
```
