# Does reflecting demonstrations improve transfer?

[Inference reflection](mirror-probe.md) · [R28 training controls](source-width.md) · [R29 development directions](width-transfer.md)

**No seed passed.** Reflecting half the training draws produced two strict
development gains and four losses. Coverage fell from 17/30 to 15/30. Strict
training coverage stayed at 14/18, but the same roads did not always survive.
Keep the original mixed students as the reference.

## One change during imitation

For each seed (281, 282, 283), initialize a width-256 actor from scratch and
compute observation normalization once on the 30,332 original training states.
Clone this initialization, including the critic and normalization. Give each
actor its own Adam optimizer, 1,024 updates at 0.0003 and the same R28 index
matrix, verified by SHA256. Only the actor changes. Each update uses 40 draws
with replacement from each of the six teacher trajectories.

- **Control:** use the original observations and teacher logits. Require every
  final state tensor to equal the archived R28 checkpoint exactly.
- **Mirror:** replace the first 20 of each road's 40 draws, not the first half
  of the whole batch. Apply `mirror_probe.reflect` to raw observations before
  normalization: negate signed lateral and steering features and gate offsets,
  and reverse each ray bank. Apply `PERM` to the same teacher rows, swapping
  left and right steering logits while keeping the other logits intact.

This replaces 122,880 of 245,760 draws per student; it does not double the
dataset or the number of updates. Both arms use the same five-head imitation
loss. The reflection is a local observation transform, not a simulated race
on a physically mirrored road. There is **no inference reflection**, action
averaging, checkpoint selection or seed selection.

## Paired driving test

All three controls reproduced R28 tensor for tensor. Verify the original 18
source and 30 development control rows against the hash-bound R28 and complete
R29 retry archives, including rescue logs and finish tape hashes. Reuse those
rows without driving the controls again. Freeze all three new checkpoints
before their first start. Drive each greedily on the six training roads and
the same ten previously exposed R29 development directions, two per fold.
Use official starts, stock kart 0, reset 999 and JS `6c631c8`.

Strict means a stock-replayed finish with zero rescues. Each seed must gain
more strict development directions than it loses **and** retain every strict
training road. A development tie fails. A gain on one training road cannot
compensate for losing another.

## Results

Counts run from control to mirror. Each change names a paired strict finish.

| Seed | Source /6 | Source change | Development /10 | Development gains | Development losses |
|---|---:|---|---:|---|---|
| 281 | 4 → 5 | Gained `forest_R05` | 6 → 5 | None | `mine_R02` |
| 282 | 5 → 5 | None | 5 → 4 | `mine_R02` | `beach_R03`, `china_R02_rvs` |
| 283 | 5 → 4 | Lost `desert_R02` | 6 → 6 | `moonhill_R04` | `mine_R02` |

Seed 283 illustrates both failure modes: its development gain replaced an
existing strict finish and it lost a training road. No student finished
`village_R03`. The mirrored actors ended there with `stuck` at 816 decisions
(281) and `noProgress` at 3,174 and 3,906 decisions (282 and 283).

| Panel | Standard finishes | Strict finishes | Rescue events, all starts |
|---|---:|---:|---:|
| Six training roads | 15 → 14 /18 | 14 → 14 /18 | 2 → 0 |
| Ten development directions | 18 → 15 /30 | 17 → 15 /30 | 13 → 11 |

Development strict counts by fold (six starts each) were **6 → 5**, **3 → 3**,
**6 → 5**, **2 → 1** and **0 → 1**. Fewer rescues did not imply more finishes.
All 29 new finishes were strict. The remaining starts ended in `noProgress`
(11), `stuck` (5) or `fell` (3). All 150,685 finishing commands replayed on
stock JS with matching actions, time, progress and outcome, out of 182,725
new driving decisions.

**Decision:** do not adopt this fixed 50% replacement recipe. It trades away
original draws as well as introducing reflected ones. The comparison cannot
separate those effects or establish that every transformed state is physically
realizable. The same ten familiar directions recur across three seeds with
one deterministic reset. These are not 30 independent roads or a blind test.
No reserved layouts were used.

## Reproduce offline

Use the R25 and R26 training archives, original R28 checkpoints, R28 and R29
retry control archives with counters and tapes, and prepared JS workspace.
Use a fresh directory, one Torch thread and one JS worker at a time.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export TMPDIR="$PWD/runs/r22-tmp"
just test tests/test_mirror_imitation.py
just mirror-imitation --out runs/mirror-imitation-r43
just test tests/test_mirror_imitation.py
```

The study used 151.87 CPU seconds including children and 115.57 s wall time.
The full command took 152.28 CPU seconds and 117.13 s wall time under the
450 CPU-second cap. The second test run checks the local artifacts when present.

Local SHA256 identifiers:

- Plan: `f095db70bd209cc8a4d83a27b8a16bda83eeb711bd290d7421ffade94503b473`
- Exports: `cbca102dec50f72a9821d77733ce7b029748d914ab9125780e3d3d2455e74b79`
- Summary: `a24f0751547e73593137dbf5ff2f77ca930a088cffce04c42b95dd8d6af149ce`

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
