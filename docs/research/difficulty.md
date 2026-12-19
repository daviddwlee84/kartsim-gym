# Do the test roads cover the difficulty range?

[Model guide](../models.md) · [Coverage contract](coverage-registry.md) · [Family audit](families.md) · [Evaluation](../learn/evaluation.md)

**The original four cross-track tests all have difficulty code 2.** The eight
training layouts contain one code 2, six code 4 and one code 5. Keep benchmark
v1 for regression, not as evidence that the driver can handle every grade.
The frozen generalist failed on two Village layouts labelled 2, yet finished
`gold_R01` (4) and `mechanic_R01` (3) on [first exposure](novel-roads.md).
A catalog rating is not a prediction of this policy's success.

## Where the labels come from

KartSim's [directory exporter](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/tools/economy-export/track-directory.mjs#L22)
retains integer `difficulty` metadata. These are pinned simulator catalog
codes, not a verified publisher rating scale or a community poll. Some
[extra tracks](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/resources/extra-tracks.ts#L73)
default to 0, and [one UI](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/ui/custom-game-window.ts#L47-L49)
caps stars at five. Keep 0 separate rather than calling it easiest; keep 6
separate rather than calling it six stars. Absent values have their own
`missing` bucket. No popularity or policy outcomes enter the split.

## Catalog audit

One canonical speed entry per direction. Aliases are not extra votes. All
membership hashes match the earlier [inventory](coverage-registry.md).

| Raw code | All | Development / quarantined | Reserved | Development family proxies with this code |
|---|---:|---:|---:|---:|
| 0 | 115 | 79 | 36 | 58 |
| 1 | 21 | 17 | 4 | 17 |
| 2 | 67 | 50 | 17 | 31 |
| 3 | 132 | 94 | 38 | 46 |
| 4 | 68 | 54 | 14 | 33 |
| 5 | 32 | 29 | 3 | 14 |
| 6 | 5 | 3 | 2 | 1 |
| **Total entries** | **440** | **326** | **114** | — |

A family can span codes. The reserved set was chosen for lack of prior exposure,
not to equalise this table. Do not discard hard cases or move known roads into
the final set to improve its balance.

## Five-fold development rehearsal

```bash
just coverage-registry --upstream "$KARTSIM_ROOT" --folds 5 --out runs/coverage-registry/folds.json
```

Add `--include-development-ids` to save local validation assignments to the
new output file. No reserved IDs are exported. The split is deterministic:
keep the lexical family intact, assign rare codes and large groups first,
then minimise the increase in squared imbalance of code counts, total size
and reverse counts, scaled by their global counts. This **metadata rehearsal**
did not load any simulator tracks, fit models or score holdouts.

| Fold | Entries | Groups | Reverse | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67 | 36 | 8 | 16 | 3 | 10 | 19 | 11 | 5 | 3 |
| 2 | 64 | 42 | 8 | 16 | 4 | 10 | 19 | 11 | 4 | 0 |
| 3 | 65 | 40 | 8 | 16 | 4 | 10 | 19 | 11 | 5 | 0 |
| 4 | 67 | 32 | 10 | 15 | 3 | 10 | 18 | 10 | 11 | 0 |
| 5 | 63 | 35 | 11 | 16 | 3 | 10 | 19 | 11 | 4 | 0 |

All three development entries at level 6 share one proxy. **No K greater than
one can put that family in every validation fold without leakage.** Report
that group's result once and mark absent strata as unavailable, not zero.

## How to run a valid study

1. Audit support and geometry before running a policy. Quarantined entries
   are not automatically eligible for training. Merge close variants and rerun
   the assignment on reviewed families. A theme-disjoint test is stricter than
   a family-disjoint test within a theme. The rehearsal does not certify either.
2. Fit one new model per fold and seed on the other folds only. Fit observation
   statistics and teachers there too. A parent that already trained on the
   validation fold disqualifies zero-shot claims. Compare candidates using
   identical decisions, starts and seeds. Five folds × three seeds costs 15
   training runs **per candidate**, before refitting.
3. Report out-of-fold completion by code, direction and family. Give both the
   per-layout rate and equal-weight mean across represented difficulty levels
   1–6; always report 0 and missing separately. Report the worst family and
   failures, not just the mean. Repeated episodes do not add independent roads.
4. Use development results to choose the recipe. Refit once, freeze it, then
   evaluate **all** reviewed reserved roads once. Keep the 114-entry ledger,
   including blocked and unresolved rows. This is not another tuning fold.

Reference: [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
describes the grouped stratification problem. Our small heuristic also tracks
direction and is not scikit-learn's implementation.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
