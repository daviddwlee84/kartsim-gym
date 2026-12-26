# R112: Locked Exceed gaps

**Independent checks passed. Evidence for mechanism replication is insufficient.**
Would swapping only the target's measured features reverse Exceed at the first
command divergence when the Normal scores were close?

The sole near case, `forest_R02-3-0` at offset 43 (decision 216, target seat 2),
had no five-head command divergence in 96 decisions. The Normal and Lift Exceed
on-minus-off gaps were +0.005096 and +0.012307. Swapping the target's eight
features in both directions exchanged the gaps and kept both winners on.
Near positives were 0/1 locked and 0/1 interpretable. With fewer than two
interpretable near starts in each of the 3-, 5- and 8-kart groups (1, 0, 0),
the coverage requirement failed. Replication also required a positive on each
road. Rates are undefined in groups without interpretable cases. This result
leaves the earlier [single case](rival-exceed-fork.md) intact and cannot establish
absence of the mechanism, driving prevalence, collision avoidance or learning gains.

## From 18 starts to seven common windows

Four starts missed. All 14 triggers received one Lift run in registered order.
In 13, the target's throttle changed (178 edits total) and its mean forward
speed fell. Speed includes post-contact observations. Seven starts had a
nonempty common window: from one decision after the first edit to just before
the earlier arm's first focal or target contact, rescue or retirement, capped
at offset 95. No edit gives an empty window. Only the near case reached offset 46.
All ten observed first command differences occurred after contact.

The seven windows contain 177 dependent decisions. Only eight locked points
were exposed across **seven distinct starts**: `forest_R02-3-0` contributed
both far offset 1 and near offset 43. Keep the two comparisons separate.
The two anchors at each point also share a start, and seats on a road share conditions.

| Group | Starts | Triggers | Near locked / exposed / positive | Far locked / exposed / positive |
| --- | ---: | ---: | ---: | ---: |
| forest_R02 | 9 | 8 | 1 / 1 / 0 | 6 / 6 / 0 |
| desert_R02 | 9 | 6 | 0 / 0 / 0 | 3 / 1 / 0 |
| 3 karts | 6 | 3 | 1 / 1 / 0 | 3 / 2 / 0 |
| 5 karts | 6 | 6 | 0 / 0 / 0 | 2 / 1 / 0 |
| 8 karts | 6 | 5 | 0 / 0 / 0 | 4 / 4 / 0 |
| Total | 18 | 14 | 1 / 1 / 0 | 9 / 7 / 0 |

All exposed points were interpretable. Far positives were 0/9 locked and 0/7
interpretable. Both unexposed far points were at offset 1: `desert_R02-3-2`
first changed at 2; `desert_R02-5-0` had no edit and no speed reduction.
Neither is a negative. Among triggers, 13 lacked a near lock and five lacked
a far lock. All nine far locks occurred at offset 1.

## Protocol and independent checks

The [R109](rival-swap-replication.md) Home parent with Set 41 faced Eight 143
on two known Eight training roads, reset seed 999, JS collisions and slipstream
enabled. The first eligible approach at decisions 128–1023 started a 96-step
window. `just rival-normal-lock` fixed the first absolute gap ≤0.010 (near)
and the first ≥0.020 (far) separately
from offset 1 before focal or target contact, rescue or retirement. Following
independent custody, `just rival-locked-lift` changed target Forward to Neutral
at offsets 0–15. Exposure required an earlier edit, lower mean target speed at
1–15 and a point before censoring in both arms. Offline swaps tested whether
Exceed followed the donor both ways at the first complete command divergence
with stable controls. An absolute factual or swapped gap ≤0.00001, including
zero, makes an exposed point ambiguous. None were ambiguous.

The reviewer reconstructed the lock, proposals, edits, clocks and scores from
the stored observations and weights. All 144 vectors matched (eight points ×
two anchors × nine queries). Restoration and same-value substitution preserved
the factual scores, masked swaps preserved masked scores, and masked, zero-target,
zero-all and solo Exceed winners agreed across arms. The score file matched byte
for byte. The audit covered recorded evidence; internal physics was not replayed.

Normal and Lift used 7,599 and 3,503 decisions respectively, 32/36 resets and
39.52/180 recorded CPU seconds including children. Timing comes from local logs.
The batch is closed. Run `just test tests/test_rival_locked_lift.py` to check
the stored results under `runs/rival-normal-lock-r112` and `runs/rival-locked-lift-r112`.
Set `R112_SCORER` to the registered `exceed.py` for the hash-checked v1 boundary tests.

### What a public checkout can verify

The public changes include the collection and analysis code, tests and aggregate
results. The original trajectories, model weights, custody records and external
v1 scorer are private. A clean checkout with Torch can check tie handling and
the exclusive contact cutoff. The archive and scorer tests skip when their
inputs are absent. Passing that subset alone cannot reproduce the reported
counts, verify the registration order or reconstruct the scores. The full
13-test check needs both local run directories, Torch and the registered scorer.
It reads recorded results and synthetic cases without launching a race.
