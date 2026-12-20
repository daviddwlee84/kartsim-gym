# Which kart interrupts a passing attempt?

[Same-base approaches](same-base-passes.md) · [Handoff control](handoff-control.md) · [Research queue](research-queue.md)

**Eight fell below the progress threshold first in 40 of 65 interrupted
adapter branches, Single in 25.** Neither kart recorded a rescue anywhere in
the 138 adapter or 23 base continuations. First failure identifies a seat and
a step, not which driver caused the slowdown.

## What counts as an interruption?

R23 replays the training panel from R22, not a new selection of passes. Eight
142 (ego) approaches Single 141 (rival) on `village_R01` with JS at `6c631c8`,
practice karts, collisions and slipstream enabled, reset seed 999. Of 64 starts
(two slots × odd signed delays from −31 to +31), 41 had no qualifying setup.
Use all 23 first closing setups, nine in slot 0 and 14 in slot 1. Replay the
unadapted base and all three frozen R17 visible adapters (161–163), each with
peer inputs visible and masked. No training, evaluation rivals or reserved roads.

The frozen R22 summary binds the panel and plan by SHA-256. Regenerate each
selected prefix and check its packets through the cut. Starting **after** the
16-frame setup, count 96 decisions even if the first one fails. Keep R22's
`score()` unchanged. For each seat, compare successive route readings in the
original precision. A step below 0.32 m or a rescue counter change breaks
continuous motion. Retain every flag at the first such step, including ties.
Count actual rescue increments over the **whole** window, excluding prior
rescues. Low route progress alone is not evidence of a rescue or a stopped kart.

An interrupted window fails. Otherwise a clean pass needs a crossing (absolute
route gap at most 2 m and physical distance at most 8 m), a lead of at least
5 route metres throughout the last 16 frames and zero new contact ticks.
Diagnose misses in that order, without moving thresholds or rescoring.

## First interruption and uninterrupted outcomes

All 23 base scores and 69 paired scores matched R22 exactly, including status,
clean pass, contact ticks and steps. One worker used 141.88 of 240 CPU seconds.
The first two outcome columns are interrupted; the other four are uninterrupted.
There were no first-step ties. Contact-only means both geometry tests passed.

| Driver | Eight first | Single first | No crossing | No held lead | Contact only | Clean |
|---|---:|---:|---:|---:|---:|---:|
| Base (23) | 9 | 5 | 5 | 3 | 1 | 0 |
| Visible (69) | 21 | 13 | 17 | 12 | 1 | 5 |
| Masked (69) | 19 | 12 | 18 | 15 | 2 | 3 |

In slot 0 the Eight-first / Single-first / uninterrupted counts were 7/4/16
visible and 7/3/17 masked; in slot 1 they were 14/9/19 and 12/9/21. The median
first interruption was step 39 in each adapter mode (47 for base), counting
from one among interrupted windows only. Both seats fell below threshold at
some point in 15 visible and 15 masked branches; first flags avoid double counting.

## Paired outcomes

| Visible / masked motion | Pairs | Visible clean | Masked clean | Contact ticks V / M |
|---|---:|---:|---:|---:|
| Both uninterrupted | 34 | 4 | 3 | 5 / 4 |
| Only visible uninterrupted | 1 | 1 | 0 | 0 / 0 |
| Only masked uninterrupted | 4 | 0 | 0 | 2 / 1 |
| Both interrupted | 30 | 0 | 0 | 8 / 21 |
| All | 69 | 5 | 3 | 15 / 26 |

The aggregate contact reduction came from pairs where **both** branches were
interrupted. It did not hold among mutually uninterrupted pairs. Keep the
original scoring rule; investigate missed crossings and lost leads alongside
progress failures rather than treating these interruptions as rescues.

Three clean passes were shared. Of the two visible-only passes, one came
against an interrupted masked branch and one did not. Even when both branches
kept moving, 30/34 pairs failed in both modes. Motion is a post-action outcome,
not an independent matching variable: this subset cannot estimate a causal
visibility effect. The 69 pairs reuse just 23 histories against one training
rival and do not establish transfer.

## Reproduce offline

Requires the original `runs/r22-same-base` artifacts, the same private
[actor and adapter inputs](peer-substitution.md) and a prepared JS workspace.
Use a fresh output directory. `plan.json` binds the reference and weights;
`summary.json` includes each control, pair, first-step flags, flag counts,
rescue deltas and aggregate comparisons by slot and paired status.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_pass_interruptions.py tests/test_same_base_passes.py tests/test_handoff_control.py
just pass-interruptions --out runs/pass-interruptions
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
