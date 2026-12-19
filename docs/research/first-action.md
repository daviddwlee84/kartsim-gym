# Reproduce the decision-1 steering test

[Gold intervention](anchor-disagreement.md) · [R10 training](anchor-study.md) · [Research queue](research-queue.md)

**Gate:** Compare all gained and lost completions rather than only failed trajectories.

Can the single edit that rescued two Gold runs help on the whole old panel?
Use the same two frozen R10 anchors, not the unanchored training arms. Their
common eight-road parent is `36b5a5e11e98`; the terminal actors are
`fe2b13df1b00` (101) and `852761cc2ff9` (102). No training or split changes.
For each seed use all 16 exposed development layouts plus home and the eight
added training layouts, without filtering by score.

## Run offline

Keep the original JS workspace `runs/first-visits-b/workspace` on `6c631c8`,
`runs/r10-score` and `runs/r10-anchor-{a,b}/out/seed-<seed>/anchor/actor.pt`
(a: 101, b: 102). Use a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
just test tests/test_first_action.py -q
just first-action --out runs/first-action
```

Run each actor twice from the official start (JS, kart 0, seed 999, 300 s
limit). Match observations and policy choices through zero-based decision 1.
In the second race set only that decision's steering to `none` for one repeat
interval (32 ms). Leave the four other heads alone. From decision 2 the same
deterministic actor drives from live observations, without a teacher.

## Check the output

The script checks the frozen plan, scores, track and actor hashes. Require exact
agreement with all 50 original outcomes, times, decision counts and terminal
progress values. Only the 12 original finishes have archived actions to match.
Already-neutral pairs must reproduce every command and metric. Replay every
edited finish in JS and require identical commands and metrics. Count a gain
only for failure to finish becoming a finish; a loss is the reverse.

| Anchor | Pairs | No-ops | Original finishes | Neutral finishes | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 25 | 20 | 7 | 8 | 1 | 0 |
| 102 | 25 | 20 | 5 | 7 | 2 | 0 |

All 50 controls matched. All four edited finishes replayed. Both anchors
regained `gold_R01` (144.896 and 150.528 s). On `wkc_R02`, 102 went from
stuck to 145.248 s and 101 improved from 143.488 to 136.384 s. Both still
failed on `village_R13`, `jurassic_R01` and `moonhill_R01`. The other 40
pairs were exact no-ops. Development finishes rose from 8/32 to 9/32;
training finishes rose from 4/18 to 6/18.

The comparison covers every gain and loss, but two gains repeat the Gold
result that motivated the edit. Only one additional layout gained a finish.
These are assisted runs on exposed roads, not evidence for a general rule
or an improvement to the unassisted checkpoints.

**Budget missed:** 100 policy starts and four JS replays took 206.64 CPU s
(184.92 user + 21.72 system), 26.64 s above the 180 s cap, excluding tests.
Do not schedule this full reproduction under the same cap. Reference
`summary.json` SHA256: `3d3ed754c9db203d96485063d5deeeccdc5b6fa04e6919d7eb90ba1dbb79f4b4`.
