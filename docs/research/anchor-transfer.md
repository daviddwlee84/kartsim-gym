# Do the R40 anchors keep their parents' development finishes?

[Retention on training roads](retention-anchor.md) · [R29 development panel](width-transfer.md) · [R28 parents](source-width.md)

**No. All three anchors lost at least one strict direction.** Across 30
paired starts, the anchors gained one strict finish and lost five. Strict
coverage fell from 17/30 to 13/30. Keep the R28 parents as the reference.

## Frozen comparison

R40 adapted the width-256 mixed actors to `village_R03` while matching each
frozen parent on training states from five other roads. Two seeds gained a
strict target finish and kept their other strict training roads. R41 tests
**all three** final anchored checkpoints, including the failed seed 282,
against their own unmodified R28 checkpoints. No training, tuning, seed
selection or new direction selection took place.

Reuse the exact ten **previously exposed development directions** from the
complete R29 retry, two per fold. R29 excluded the 16 inherited teacher
training directions and checked track hashes and proxy groups. R41 reads the
archived selection directly, not the full catalog. No reserved layouts were
opened. These ten directions recur across seeds; they are not 30 independent
roads. Proxy exclusions cannot guarantee distinct geometry.

Freeze the six checkpoint hashes, archive digests, directions, folds and gate
before scoring. Drive each actor greedily from the official start on JS
`6c631c8`, practice kart 0, reset seed 999. A standard finish may use rescues;
a **strict** finish requires none. A gain means only the anchor finished
strictly on that seed and direction; a loss means only its parent did.
Every seed must have more gains than losses and **no lost strict direction
in any fold**. No aggregate or within-fold replacement can erase a loss.

## What changed?

Counts run from parent to anchor. Rescue events include unsuccessful starts.

| Seed | Standard /10 | Strict /10 | Rescue events | Strict gains | Strict losses |
|---|---:|---:|---:|---|---|
| 281 | 6 → 6 | 6 → 5 | 5 → 10 | None | `mine_R02` |
| 282 | 6 → 7 | 5 → 5 | 5 → 6 | `moonhill_R04` | `china_R02_rvs` |
| 283 | 6 → 3 | 6 → 3 | 3 → 3 | None | `park_R01`, `wkc_R06`, `china_R02_rvs` |
| Total | 18 → 16 | 17 → 13 | 13 → 19 | 1 | 5 |

- Seed 281 still finished `mine_R02`, but needed two rescues instead of zero.
- Seed 282 finished `moonhill_R04` unaided in 141.248 s but stopped making
  progress on `china_R02_rvs`. Its two assisted finishes were `mine_R02`
  (one rescue, as with its parent) and `china_R13` (two rescues).
- Seed 283 passed the R40 training-road gate but lost three strict finishes
  here: `stuck` on `park_R01` and `wkc_R06`, `noProgress` on `china_R02_rvs`.
  Its unchanged rescue total did not signal these failures.

### Strict finishes by fold

Each seed contributes two directions per fold. The last column combines the
three seeds, not three independent samples of geometry.

| Fold | Directions | 281 /2 | 282 /2 | 283 /2 | Total /6 |
|---|---|---:|---:|---:|---:|
| 1 | `beach_R03`, `park_R01` | 2 → 2 | 2 → 2 | 2 → 1 | 6 → 5 |
| 2 | `china_R13`, `wkc_R06` | 1 → 1 | 1 → 1 | 1 → 0 | 3 → 2 |
| 3 | `china_R02_rvs`, `desert_R04` | 2 → 2 | 2 → 1 | 2 → 1 | 6 → 4 |
| 4 | `mine_R02`, `mine_R06` | 1 → 0 | 0 → 0 | 1 → 1 | 2 → 1 |
| 5 | `moonhill_R04`, `forest_R03` | 0 → 0 | 0 → 1 | 0 → 0 | 0 → 1 |

**Decision:** do not promote this adaptation recipe for transfer. The
comparison measures the combined effect of target adaptation and anchoring
against no adaptation. Without an adapt-only arm here, it cannot isolate the
anchor's contribution. One deterministic reset on a familiar panel cannot
establish performance on unseen roads or under disturbances.

## Verification and reproduction

All 30 parent rows and rescue traces matched the original R29 controls,
including all 18 parent tapes byte for byte. The 60 starts comprised 210,925
decisions: 34 finishes, 15 `noProgress`, seven `fell` and four `stuck`.
All 34 finishes, including four assisted finishes, replayed on stock JS with
identical actions, time, progress and outcome (164,094 commands).

Use the local R28 checkpoints, complete R29 retry with its counter log and
tapes, R40 exports and prepared JS workspace. Use a fresh output directory,
one Torch thread and one JS worker at a time. The study used 199.80 CPU s
including children and 156.87 s wall time. The entire command took 200.07
CPU s and 158.31 s wall time, below the 480 CPU-second cap.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export TMPDIR="$PWD/runs/r22-tmp"
just test tests/test_anchor_transfer.py
just anchor-transfer --out runs/anchor-transfer-r41
just test tests/test_anchor_transfer.py
```

Local SHA256 identifiers:

- R29 controls: `85d8ff7583492c556b7cbc9d3efdb4fac35795482f3ba2156bb3916de7d1064e`
- R40 source: `464a98110a2b5faca7dfbda834bb4de811937d234973bda75d8090e54674c509`
- R41 plan: `05b24193afd085185e5583ddfdac044473d43c1d9d0a99d9f990623003aefe49`
- R41 summary: `ce1ecdca69af45b15726a5325908cf14cbf8cee804008d7b4f93c7bbfd63a584`

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
