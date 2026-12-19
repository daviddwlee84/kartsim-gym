# Can home pace or five roads pick a generalist?

[Research log](../index.md) · [Evaluation](../learn/evaluation.md) · [Paired reset study](road-diversity.md#paired-replications-seeds-6163) · [First visits](first-visits.md)

**Neither distinguished a reliable winner here.** Among six final R6 children,
the fastest at home finished only 1/11 later layouts. All six tied on the
five-road development panel, yet finished between one and four later layouts.
This is a **post-hoc** audit of known outcomes, not a new test or a choice of
checkpoint. Both panels are development data.

## Reuse the same platform

The eight-road parent (`36b5a5e11e98…`) started both reset schedules at seeds
61, 62 and 63. D used default resets; H used 75% official resets. Each child
trained on the same 16 roads for 128 rounds (1,048,576 decisions). Compare
`last.pt` only, never a best round, blend or per-road switch. The parent is a
retention baseline, not a seventh candidate.

Use stock kart 0, deterministic official starts, JS, seed 999, pin `6c631c8`.
The [local retention probe](road-diversity.md#can-blending-with-the-parent-restore-lost-finishes)
provides the unmixed parent and child times on home, five development and eight
added training roads. The native training-job evaluations are **not** scores
in this comparison. One of 98 control runs differed in DNF progress and length
across platforms, not finish status. The cause remains unresolved. The later
panel is all 11 eligible layouts from the original first-visit screen. No
training, simulator calls, new layouts or reserved directions were needed.

## Two selection rules, no tie-break by later results

Rank by lower home seconds or by higher development finish count. Score the full
top tie by its mean and range of later finish counts, equivalent in expectation
to uniform selection within that tie. Uniform selection among all children gives
13/6 = 2.17 finishes out of 11. Use Kendall's tau-b on the six children, with
home seconds negated so positive means agreement. The 15 pairs share models,
seeds and roads; they are not independent trials.

- **Home:** H61 alone ranked first (115.904 s), with 1/11. Five pairs agreed,
  eight reversed and two tied only on later finishes (tau-b = −0.215). Within
  each seed the faster child finished fewer later roads: 1 vs 2, 2 vs 4, 1 vs 3.
  Three comparisons do not justify reversing the rule.
- **Development:** all six finished the same 2/5. All 15 pairs tied on the
  predictor, two also on the later score. Tau-b is undefined, not zero. The
  top tie returns the uniform 2.17/11 (range 1–4), not the best observed 4/11.

## Count what changed, not just the net

Relative to the parent, **K** keeps a finish, **G** gains a finish from a DNF,
**L** loses a finish to a DNF. Child finishes = K + G; parent finishes = K + L.
The parent finished 4/13 (2 development + 2 added) and 2/11 later. Home is
separate. A loss on the later panel means absence of a parent capability, not
forgetting a road seen during training. Each cell uses one start per model and
road, not a probability of success.

| Child | Home s | Dev /5 | Added /8 | Dev + added K/G/L | Later /11 | Later K/G/L |
|---|---:|---:|---:|---:|---:|---:|
| D61 | 122.272 | 2 | 1 | 3/0/1 | 2 | 0/2/2 |
| H61 | 115.904 | 2 | 1 | 3/0/1 | 1 | 0/1/2 |
| D62 | 116.096 | 2 | 0 | 2/0/2 | 2 | 1/1/1 |
| H62 | 118.048 | 2 | 1 | 3/0/1 | 4 | 1/3/1 |
| D63 | 119.888 | 2 | 2 | 4/0/0 | 3 | 1/2/1 |
| H63 | 119.504 | 2 | 1 | 3/0/1 | 1 | 0/1/2 |

Across children the first 13 roads had **zero gains and six losses**, all
losses on added training roads. Later there were **ten gains and nine losses**.
D61 matched the parent's total but kept neither finish. Even retaining all four
earlier finishes (D63) did not guarantee retaining both later ones.

## Reproduce from local artifacts

Use the three original study directories in seed order, the local diagnostic
JS summary and the [published first-visit snapshot](first-visits.md#reproduce-offline).
The audit verifies all six final weight files against the study summaries and
registered policy hashes, links the parent by digest, checks split, budget and
track hashes, and requires complete unique JS records (84 child controls with
14 consistent parent values, 77 first visits). It checks the published plan,
screen and summary digests. It does not reload the parent or replay any run.
Use a fresh output directory; keep the inputs and JSON local.

```bash
just selection-audit \
  --studies runs/r6-starts-a/out/starts runs/r6-rep-c/out/seed-62 runs/r6-rep-c/out/seed-63 \
  --controls runs/retention-r6-local/summary.json \
  --visits runs/first-visits-b --out runs/selection-audit
just test tests/test_selection_audit.py
```

## Next decision

Keep home pace as a regression check, not a transfer selector. Before training
another paired cohort, freeze a broader development panel using already visited
roads and record parent successes separately from failures. Test a rule that
requires no lost parent finishes before crediting gains. If all candidates fail
or tie, keep the parent. Evaluate the frozen rule on a separate, predeclared
development block and compare against uniform selection across seeds. Do not
tune the rule on these six children or spend the reserve to break a tie.
