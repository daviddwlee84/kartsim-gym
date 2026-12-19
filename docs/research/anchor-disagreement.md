# Reproduce the Gold steering intervention

[Parent KL rehearsal](anchor-study.md) · [Research queue](research-queue.md)

Use this probe to distinguish **agreement on demonstration states** from
**recovery under feedback**. Gold R01 was a training road and a demonstration,
not a holdout. Reuse the eight-road parent `36b5a5e11e98` and the six terminal
R10 actors (524,288 PPO decisions each). No training or other roads are needed.

## Run offline

Use the original JS workspace `runs/first-visits-b/workspace` on `6c631c8`,
`runs/r3-inputs/eight.pt`, `runs/r10-score` and the original seed folders
under `runs/r10-anchor-{a,b}/out` (a: 101, 103; b: 102). Choose a fresh output.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
just test tests/test_anchor_disagreement.py -q
just anchor-disagreement --out runs/anchor-disagreement-verified
```

Allow 11 serial JS starts: seven baselines, two interventions and two open-loop
checks (23.91 CPU seconds locally). Use kart 0, official start, seed 999 and
one-row deterministic inference. The probe pins the score plan and summary by
SHA256, checks track and weights, and matches all seven outcomes, times,
decision counts and terminal progress values. Only the five prior finishes
have archived commands to compare. The parent commands must also match each
native donor digest.

## Check the reference output

Compare each actor with the parent on the **same 4,529 pre-action observations**,
using each actor's own normalization. Counts are mismatched decisions; several
heads can differ at once. Do not compare actions at equal times on separate drives.

| Actor | Any | Steer | Accel | Drift | Booster | Exceed | Longest steer run | Unassisted JS |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Parent | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 144.912 s |
| Control 101 | 1935 | 1056 | 78 | 153 | 582 | 481 | 17 | 145.184 s |
| Anchor 101 | 307 | 103 | 11 | 32 | 72 | 93 | 2 | `noProgress` at 3566.487 m |
| Control 102 | 1723 | 660 | 62 | 274 | 503 | 526 | 22 | 138.336 s |
| Anchor 102 | 301 | 103 | 6 | 23 | 77 | 103 | 2 | `noProgress` at 1064.270 m |
| Control 103 | 1997 | 832 | 31 | 184 | 594 | 770 | 16 | 143.472 s |
| Anchor 103 | 328 | 116 | 16 | 26 | 71 | 106 | 3 | 144.976 s |

For each failure, keep the original actor as its own control. At its first
live steering disagreement, ask the parent for steering on each current state
for 16 decisions (0.512 s). Keep the other four heads and all later actions
under student feedback. Verify identical observations through the fork and
identical prior commands, including against the parent.

Both forks have one common command before decision 1 (zero-based). Only that
decision changes, from right to neutral. Expect replay-verified finishes of
**144.896 s** (101, +3426.543 m terminal progress) and **150.528 s** (102,
+5928.883 m). The reference `summary.json` SHA256 is
`730f9191fc0063c3648f9430ea1ad084da456d8c2a166b7215b67c06c4ec4453`.

**Gate: not met.** Require three consecutive disagreements on one head before
the first exact difference in forward speed, lateral speed or yaw rate. Both
failures already differ at observation 2; neither has sustained steering
changes anywhere on the demonstration. Anchor 103 also differs on steering at
1 and finishes unaided. The early input changes the outcome of these two
selected runs, but does not predict failure or establish a general remedy.
Do not count assisted finishes toward the original promotion gate.
