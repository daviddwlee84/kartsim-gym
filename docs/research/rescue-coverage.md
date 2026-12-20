# Does training on sixteen roads still help without rescues?

[Source-scale experiment](source-scale.md) · [Hard-road audit](rescue-free.md) · [Reset causes](reset-cause.md)

**The three-seed advantage does not survive the stricter score.** Under
simulator rules, Sixteen beat Eight 74/177 to 68/177. Without automatic
rescues, Sixteen finished 62/177 (35.03%) against Eight's 64/177 (36.16%).
The audit passed, but only seed 153 met the stricter driving criterion.
This is a sensitivity check on a previous result, not evidence that eight
training roads are generally better.

The original score counts every simulator finish. The strict score counts a
finish only if the simulator never returned the kart to a section automatically.
Both use **every start** in the denominator. We observe the original physics;
we do not disable rescues or simulate what would have happened without them.

## Comparison

R15 trained six actors from scratch: eight or sixteen training roads for each
of seeds 151, 152 and 153, with 5,242,880 learner decisions per actor. Use the
final deterministic actors, not the fastest Home checkpoints. All six drove
the same 59 model-held-out directions. These directions are now familiar to
the researchers. This is neither a new training run nor a sealed-road test.

Two questions have separate criteria:

1. **Audit validity:** reproduce every archived finish and measure the automatic
   rescue count. Missing, duplicated or mismatched measurements invalidate the
   comparison. Never treat a missing result as a zero.
2. **Driving comparison:** apply the original paired rule to the stricter
   endpoint. Sixteen must finish more directions and not regress on its weakest
   fold for **each seed**. Within each fold, average directions within a road
   proxy first, then weight the proxies equally. Compare each driver's minimum
   across the five original folds. Do not regroup roads after seeing rescues.

## Paired results

Every cell compares **Eight → Sixteen** on the same 59 directions. Assisted
counts finishes that included at least one automatic rescue. Gains and losses
compare the two strict finish sets within a seed.

| Seed | Standard | Assisted | Zero rescues | Weakest fold, strict | Strict gains / losses |
|---|---:|---:|---:|---:|---:|
| 151 | 24 → 25 | 1 → 4 | 23 → 21 | 27.27% → 18.18% | 6 / 8 |
| 152 | 20 → 21 | 0 → 5 | 20 → 16 | 27.27% → 9.09% | 6 / 10 |
| 153 | 24 → 28 | 3 → 3 | 21 → 25 | 27.27% → 33.33% | 8 / 4 |
| Total | 68 → 74 | 4 → 12 | 64 → 62 | — | 20 / 22 |

There were 7 rescue events in Eight's four assisted finishes and 15 in
Sixteen's twelve. Counting races rather than events explains the reversal:
Sixteen's six additional standard finishes came with eight additional assisted
finishes. This does not tell us whether either driver would have recovered on
its own. All 212 nonfinishers remain in the denominators with unknown rescue
counts. Neither arm completed a code 5 or 6 direction without a rescue.

### Exploratory overlap

Across all six actors, 24 directions had **no** zero-rescue finish, six had
exactly one, and five had all six. The distribution for zero through six
successful actors is `24, 6, 7, 1, 7, 9, 5`. The union of 35/59 assumes perfect
selection among these actors; the best single observed result was 25/59.
This is not a student score or a bound on what a new policy can learn.
Do not train on these evaluation trajectories and call the result held out.

## Reproduce offline

Use KartSim `6c631c8`, JS official starts, practice kart 0, evaluation seed 999.
The private `runs/` inputs are `fold-screen-a`, `fold-drive-a`, `r15-analysis`,
`r15-score`, `r15-scale-a`, `r15-scale-b` and the frozen `ground-loss-d` probe
with its original profile link. No additional tracks, sampling or training.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_rescue_coverage.py tests/test_rescue_free.py tests/test_stall_trace.py
just rescue-coverage --out runs/rescue-coverage-local
just rescue-coverage --out runs/rescue-coverage-local --summarize-only
```

Use a new directory. The tool checks the registration, simulator, road hashes,
training manifests, actor bytes, row digests and archived actions. It drives
only the original finishes. Match the original action sequence and exact
terminal record, then run the independent [wheel probe](ground-loss.md).
Match the observations and progress at KRL1 float32 precision, clock, outcomes
and finish time. Count changes in `car.rescues` on each 16 ms physics tick,
excluding spawn. Check the seed 153 China R09 count against the earlier audit.

One Torch thread and one JS worker at a time. The 900 CPU-second budget includes
completed children. Start controls only below 875 s and independent probes
below 885 s. Those are admission checks, not a hard scheduler limit. A per-seed
file is not a complete result: require `summary.json` with all three pairs.
`standard` preserves the original endpoint; `metrics` uses the strict one.
`assisted` counts finishes with a rescue, `rescue_events` counts individual
rescues in those finishes, and `unresolved` counts nonfinishers whose rescues
were not measured here. A zero-rescue finish need not be collision-free.

The first run used 652.66 CPU seconds for 142 verified finishes and 684,369
decisions. The original summary SHA256 is `5c96c29df4a308a5aec9834bc47622719c354179f213b4ae4f8f2dabb2c6530b`.
A subsequent offline recount matched all pairs and computed the overlap.
For that recount the three ledger digests were added to a separate copy of
the summary after the run. Fresh runs include them directly. Recount checks
the files and scores, not the physics a second time.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
