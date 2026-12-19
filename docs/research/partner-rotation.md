# Reproduce both teammate-marker rotations

Use this check to distinguish a benefit of correct identity from a preference
for one nearest-first peer position. The [first placebo](partner-placebo.md)
already tested the next valid peer (+1). Test the previous valid peer (−1)
without changing the focal driver's real teammate, gap, gauge or peer order.
Wrap around, skipping padding. The shifts coincide with two valid peers;
leave the observation alone without a live focal marker or an alternative.

## Run offline

Use the prepared JS workspace at `6c631c8ca1c8ad5986823602b1b5da181052a9e4`
and [transfer checkpoints](team-transfer.md#run-the-fixed-panel). The default
compact expert is `runs/r2-state-a-send/init.pt` (SHA256
`222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`).

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 NODE_OPTIONS=--v8-pool-size=1
just test tests/test_partner_rotation.py tests/test_partner_placebo.py tests/test_team_transfer.py
just partner-rotation
```

Use `--out runs/partner-rotation-repeat` for a fresh directory. The recipe
requires the original `runs/partner-placebo/summary.json` (SHA256
`1c391b708e618230f7164475b93bc3306275cb59e8f6485e270d760317730416`),
not a regenerated file with different timings. It checks the linked transfer
file, all six checkpoint hashes, radio parentage and normal race outcomes.
It copies true and +1 rows unchanged; their probe counts refer only to +1.

Before reset, `runs/partner-rotation/plan.json` fixes all 24 setups: final
R4 shared-gauge radio seeds 11/21/31 × shared/expert partner × single/eight
rivals × grids (0,2)/(1,3). Run only −1, reset 999, 300 s limit on familiar
`village_R01`. One worker, 62.95 CPU seconds including JS (180 s cap).
No training, new split or reserved tracks.

## Check the output

Gate on all 24: true must strictly beat **each** shift on pooled focal-team
rank points (10/8/6/4; DNF zero) without more focal-team DNFs. The +1
comparison was known before this check. Contacts are grid-wide pair-contact
ticks, not crashes. Expected `summary.json` values in **true / +1 / −1** order:

| Setups | Points | Focal DNFs | Rival DNFs | Contacts |
|---|---:|---:|---:|---:|
| Shared (12) | 178 / 190 / 178 | 0 / 0 / 0 | 0 / 0 / 1 | 2241 / 2054 / 2041 |
| Expert (12) | 178 / 184 / 188 | 0 / 0 / 0 | 0 / 0 / 0 | 1841 / 1918 / 1872 |
| All (24) | 356 / 374 / 366 | 0 / 0 / 0 | 0 / 0 / 1 | 4082 / 3972 / 3913 |
| All cars finished in all arms (23) | 338 / 356 / 348 | 0 / 0 / 0 | 0 / 0 / 0 | 3967 / 3845 / 3730 |

Expect `gate_passed: false`. True scored higher/equal/lower in 4/12/8 setups
against +1 and 5/13/6 against −1. Dropping the full triple for the −1 rival
timeout (shared, 11, eight, grid 0/2) leaves both deficits unchanged. Do not
infer that wrong labels generally help: three seeds on one known track cannot
establish that, and the unchanged gap can still identify the teammate.
