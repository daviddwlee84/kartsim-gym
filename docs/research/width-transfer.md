# Does better source imitation transfer to roads outside training?

[Source width](source-width.md) · [Development folds](fold-drive.md) · [Which roads are fresh?](freshness-review.md)

## Frozen comparison

Run **all six** final actors from the [R28 width comparison](source-width.md).
No retraining or selection. Each 256/512 pair started from scratch with seed
281, 282 or 283 and used the same 245,760 sampled examples from six sources.
Verify the archived plan, actor hashes and paired draw hashes. Include all
16 training directions inherited from Eight 141 and Sixteen 151 in the
exclusion set, not just the six with demonstrations.

Only use the 59 previously exposed development directions. Reject training
hash overlap, check source IDs against the 326-entry development ledger and
exclude the training proxies. Within each revised fold, sort by SHA256 of
`r29:` plus the direction ID. Take two directions without reusing a proxy
under either the original or revised grouping. Freeze all ten before driving.

| Fold | Direction (code) | Direction (code) |
|---|---|---|
| 1 | `beach_R03` (2) | `park_R01` (2) |
| 2 | `china_R13` (3) | `wkc_R06` (4) |
| 3 | `china_R02_rvs` (4) | `desert_R04` (3) |
| 4 | `mine_R02` (3) | `mine_R06` (4) |
| 5 | `moonhill_R04` (3) | `forest_R03` (4) |

These directions are outside the recorded training sets, not researcher-blind.
Matching proxy and hash exclusions does not certify independent road geometry.
There is one reverse direction and no difficulty code 5 or 6. No reserved
layouts were used. The same ten roads recur across seeds, not 30 distinct roads.

Use greedy official starts, JS `6c631c8`, practice kart 0 and reset 999. Check
rescue counters for all races and stock-replay every finish with identical
commands, outcome, progress and time. Standard counts all finishes; strict
requires no rescue. In **each** pair, width 512 must strictly extend the 256
strict finish set without losing a direction. A tie or a gain with a loss fails.

## Results

**Both widths finished on roads outside their recorded training sets. Wider
actors did not consistently improve transfer.** Standard coverage was 18/30
at both widths. Strict coverage was 17/30 at 256 and 16/30 at 512. Only seed
281 passed the paired gate. Keep width 256 as the reference.

| Seed | Standard /10, 256 → 512 | Strict /10, 256 → 512 | Strict gains | Strict losses |
|---|---:|---:|---|---|
| 281 | 6 → 7 | 6 → 7 | `moonhill_R04` | None |
| 282 | 6 → 5 | 5 → 4 | None | `desert_R04` |
| 283 | 6 → 6 | 6 → 5 | `moonhill_R04` | `china_R02_rvs`, `mine_R02` |

Each of the following counts is out of three frozen actors at that width.

| Fold | Direction | Strict 256 | Strict 512 |
|---|---|---:|---:|
| 1 | `beach_R03` | 3 | 3 |
| 1 | `park_R01` | 3 | 3 |
| 2 | `china_R13` | 0 | 0 |
| 2 | `wkc_R06` | 3 | 3 |
| 3 | `china_R02_rvs` | 3 | 2 |
| 3 | `desert_R04` | 3 | 2 |
| 4 | `mine_R02` | 2 | 1 |
| 4 | `mine_R06` | 0 | 0 |
| 5 | `moonhill_R04` | 0 | 2 |
| 5 | `forest_R03` | 0 | 0 |

All three assisted finishes were on `mine_R02`: both 282 actors and wide
283 each used one rescue. The best individual result was 7/10 strict, not a
validated selection rule. The three directions with no strict finishes are
regression cases, not a new blind test. Better training KL in all three
[source pairs](source-width.md) did not guarantee better driving here.

## Evaluation budget and retry

The first run stopped before start 60. Its 350 CPU-second cap reserved 15
seconds before starting another race. It wrote 59 counter records and 36
finish tapes but no complete score report. This was a resource stop, not a
driver failure. Do not count these starts as extra trials or infer the other
terminal outcomes from rescue counts.

The evaluation-only retry uses a fresh directory and a 480 CPU-second cap
with the same 15-second margin. The archived comparison test checks that
only the budget changed, compares the first 59 counter records and 36 finish
tapes byte for byte, then recomputes both scores and all paired fold counts
from the complete retry. The first run did not retain full command sequences
for unfinished races, so those cannot be compared command by command.

The complete retry used 333.77 CPU seconds including children. All 59 prior
counter records and all 36 prior finish tapes matched byte for byte. The 60
starts in the retry produced 36 finishes, 16 `noProgress`, six `fell` and two
`stuck`, over 212,823 decisions. All 172,475 finishing commands replayed.
Only this complete run contributes to the scores. Its summary SHA256 is
`85d8ff7583492c556b7cbc9d3efdb4fac35795482f3ba2156bb3916de7d1064e`.

## Reproduce offline

Use the original R28 `runs/source-width-r28` archive and its teacher inputs,
`runs/fold-audit.json`, `runs/fold-screen-a` and `runs/fold-drive-a`. The
report and ledger digests are fixed in the script. One worker, one Torch
thread, 480 CPU seconds including children. Use a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_width_transfer.py tests/test_source_width.py
just width-transfer --out runs/width-transfer-local
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
