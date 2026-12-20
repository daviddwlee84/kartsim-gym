# Does doubling the training roads help at a fixed budget?

[Research log](../index.md) · [Research queue](research-queue.md) · [Learning map](../learn/index.md)

**All three pairs cleared the original simulator-finish gate.** Only one cleared the [later zero-rescue comparison](rescue-coverage.md). The question is
whether a single PPO driver trained from scratch on sixteen roads finishes
more development directions than a driver trained on eight, without losing
coverage in its weakest fold.

## Matched training pairs

Use KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4` throughout. Train both
arms independently from scratch with each of **151, 152 and 153**. The eight-road
control uses `road_diversity.BASE`; the sixteen-road candidate adds all of
`road_diversity.ADDED` in order. The scoring label `parent` means the control,
not a checkpoint ancestor. Neither arm inherits weights or normalization
statistics. Use the final actor, never the fastest Home snapshot.

Each arm runs native PPO with the `race` schedule (pace then polish), a
256-unit network, initial learning rate 0.0003 and no KL early stop. Match the
initialization seed, stage resets and 150 warm-up decisions per environment.
Use no action delay or sticky actions. Each arm gets 128 updates × 16 workers ×
10 environments × 256 decisions = **5,242,880 training decisions**, excluding
warm-up and timed evaluations. The control gets two workers per road (655,360
decisions); the candidate gets one (327,680). A loss could reflect less
practice per road. This comparison does not isolate diversity at equal
per-road exposure or test other choices of added roads.

## Frozen development panel

Reuse the revised fold-drive split: **59 directions, 51 layout proxies, five
folds**. The panel is held out from these models, but previous studies have
exposed its outcomes to researchers. It is not a blind test. Check the frozen
registration, screen, fold plan, JS server and direction files. All sixteen
training IDs must be in the screen history with distinct, matching file hashes.
Reject training/evaluation overlap by either ID or hash. Do not substitute roads.

For each model, drive once per direction from the official start with the raw
deterministic policy, JS engine, practice kart and evaluation seed 999. Do not
mirror, sample or search. Replay every finish open-loop and require matching
actions, time and outcome. A DNF counts as zero; an incomplete grid or failed
verification invalidates the comparison. Run Home separately for both models
and verify its finishes too. Home is a training road and never enters the gate.

## Decision rule

Count finishes out of 59, including both directions where available. Separately,
average the binary finishes within each layout proxy, then average proxies
equally within each fold. Compare the minimum of the five fold means for each
model. Inspect gained and lost directions and report **code 5 and code 6**
separately as finishes / directions, including zeros. These are diagnostics,
not extra votes.

Advance only if sixteen has **strictly more direction finishes and at least as
high a minimum fold mean in every one of the three pairs**. A tie on the minimum
is acceptable; a tie on finishes is not. Even a large pooled improvement cannot
make up for a regression in one seed. With missing or invalid pairs, withhold
the decision. Otherwise, if the gate fails, keep eight as the control and inspect
which directions traded off before changing the budget.

## Fixed-budget results

| Seed | Eight / 59 | Sixteen / 59 | Gained / lost | Weakest fold, 8 → 16 | Equal proxies, 8 → 16 | Home seconds, 8 → 16 |
|---|---:|---:|---:|---|---|---|
| 151 | 24 | 25 | 8 / 7 | 27.27% → 27.27% | 42.16% → 42.16% | 139.824 → 150.288 |
| 152 | 20 | 21 | 10 / 9 | 27.27% → 31.82% | 34.64% → 38.89% | DNF → 137.856 |
| 153 | 24 | 28 | 10 / 6 | 27.27% → 33.33% | 41.18% → 49.02% | 142.816 → 141.088 |

Eight and Sixteen completed **68/177 and 74/177** respectively (38.42% and
41.81%, +3.39 percentage points). All three improved the direction count
and none lost weakest-fold coverage. There were 28 gains and 22 losses, not
six gains without regressions. The narrow net effect warrants replication at
equal per-road exposure. Only three training seeds; the same directions recur.
Do not compare with the [earlier 75/177](scratch-screen.md#matched-results)
as a direct control: training seeds and worker topology changed.

| Stratum | Eight | Sixteen |
|---|---:|---:|
| Forward | 64/156 | 69/156 |
| Reverse | 4/21 | 5/21 |
| Code 2 | 22/36 | 19/36 |
| Code 3 | 33/81 | 40/81 |
| Code 4 | 13/48 | 14/48 |
| Code 5 | 0/9 | 1/9 |
| Code 6 | 0/3 | 0/3 |

The one deterministic code 5 finish was Sixteen 153 on `china_R09` in
292.112 s. The [rescue audit](rescue-free.md) found **one automatic section
rescue** in that finish. It counts under the original simulator rules, but
there were no rescue-free greedy finishes across the 24 code 5–6 starts.
Code 2 regressed. Eight ended 50 times in `noProgress`, 38 in
`fell`, 21 in `stuck`; Sixteen ended 65, 24 and 14 times respectively.
No missing outcomes. Eight 152 failed Home (`noProgress`), which is outside
the primary denominator. All 142 test and five Home finishes replayed.

The two parallel CPU wrappers took 2,851.0 s (151, 153) and 1,494.0 s (152),
including preparation and transfer. The six actors used 31,457,280 training
decisions plus 144,000 warm-up decisions. Aggregate report SHA256
`921b08eb51dd7905b33235bc5a2e68fa8fe5e1e967bc558863c92dae2a008200`.

## Reproduce one pair

Use a prepared training workspace and the original screened workspace and
fold-drive plan. Run the training command on the training host. Transfer the
complete seed directory before scoring offline. Repeat with 152 and 153, using
a fresh output directory for each pair.

```bash
just source-scale --seed 151 --out runs/source-scale/out/seed-151
just scale-score --study runs/source-scale/out/seed-151 \
  --baseline runs/fold-drive-a --screened runs/fold-screen-a \
  --out runs/scale-score/seed-151
```

The scorer checks both training manifests, per-road budgets and checkpoint
digests before loading the flat tensor exports. It hashes `last.pt` without
loading it. Each score directory contains the frozen `plan.json`, 118 evaluation
rows in `rows.json`, verified finish traces and `summary.json`. Check the
`training_seed` on each summary. `pair_pass` refers only to that seed;
`study_pass` in `scripts/scale_score.py` checks the three summaries together.
Keep raw artifacts under `runs/`. To validate all three pairs, recompute the
registered metrics from the 354 individual rows, and check the replay files:

```bash
just scale-report \
  --studies runs/source-scale/out/seed-151 runs/source-scale/out/seed-152 runs/source-scale/out/seed-153 \
  --scores runs/scale-score/seed-151 runs/scale-score/seed-152 runs/scale-score/seed-153 \
  --baseline runs/fold-drive-a --screened runs/fold-screen-a --out runs/scale-report
```

## Separate stochastic feasibility probe

The first returned pair, 152, had no greedy finish on the three code 5 roads
or the sole code 6 road. For each of those four directions and both actors,
draw one complete trajectory from the stochastic parent-free policy per Torch
seed 7110–7117. Use the identical JS start, action order and replay test. Freeze
the draw list before sampling. Same weights and action seeds are correlated;
this is neither 64 independent training seeds nor a best-of-eight driver.
These attempts **do not** change any primary deterministic result.

Sixteen finished China R09 in 296.368, 294.864 and 292.976 seconds at draws
7110, 7112 and 7113. All three replayed. Eight finished none. The full 64
attempts had 44 falls, 12 `noProgress`, five `stuck` and three finishes. Every
Desert R03 attempt fell. The same draw list was then used for seeds 151 and 153, not as part of the
discovery sample. Sixteen 151 finished China R09 once at draw 7110 and
Sixteen 153 three times at 7110, 7114 and 7116. Across 192 attempts there
were 7 finishes, 108 falls, 58 `noProgress`, 18 `stuck` and one truncation.
Every finish was on China R09 with Sixteen (7/24 vs Eight 0/24 on this road).
Of those seven, four had no automatic section rescue. Across all four difficult
directions the [strict result](rescue-free.md) is 4/192 vs 7/192 under the
original rules. Counts of rescues on nonfinishers were not audited here.
Every finish replayed. Do not count multiple stochastic attempts as different
roads or as additional independent learners.

```bash
just hard-draws --study "$STUDY" --baseline runs/fold-drive-a --screened runs/fold-screen-a --out runs/draws-152
```
