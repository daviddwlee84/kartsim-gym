# Why do all six teachers stop at the same progress on Desert R01?

[Teacher gaps](teacher-gaps.md) · [Reading the reset ledger](reset-cause.md) · [Evaluation](../learn/evaluation.md)

**All six drivers triggered three surface resets each.** The simulator ended
all six races at the rescue limit. The common 2,718.908 m reading is the
progress **after** a rescue, not the location of a physical fall.

## Check the controls first

R27 revisits only `desert_R01`, a training source for all six [R15](source-scale.md)
actors. Use the final Eight and Sixteen scratch checkpoints for seeds 151–153
(5,242,880 learner decisions each), not a selected checkpoint or a student.
Repeat R26's greedy official starts on JS `6c631c8`, seed 999, practice kart 0.
No training, intervention, split change or reserve evaluation.

The frozen R26 summary binds the plan and actor hashes. Pair the original
counter log with the **full** R26 row order before filtering to Desert. Require
exact agreement on all terminal fields, including progress and decision count,
and the entire counter record. R26 saved no action tapes for failures, so the
second pass replays the reconstructed controls, not archived actions.

Use the hash-locked R18 ground bundle and in-process observer. Match float32
observations and progress to the reconstructed JS control at spawn and every
decision, including the terminal observation. Check the physics clock, outcomes
and rescue counts. Before reading any mechanism, require all six rows and match
every section-reset call and counter increment to the original zero-based event
tick plus one. Reject missing, conflicting or unidentified request writers.

## What repeated?

All 13,869 decisions aligned. Ticks below are one-based, 16 ms each. The last
column measures progress **before the decision containing the first rescue**.

| Actor | Decisions | Rescue ticks 1 / 2 / 3 | First approach (m) |
|---|---:|---|---:|
| Eight 151 | 2,306 | 4140 / 4376 / 4612 | 2,839.702 |
| Sixteen 151 | 2,287 | 4106 / 4340 / 4574 | 2,840.227 |
| Eight 152 | 2,473 | 4175 / 4575 / 4946 | 2,828.085 |
| Sixteen 152 | 2,275 | 4062 / 4306 / 4550 | 2,835.324 |
| Eight 153 | 2,225 | 3977 / 4214 / 4450 | 2,835.891 |
| Sixteen 153 | 2,303 | 4138 / 4372 / 4606 | 2,838.140 |

The observer saw 95 `reset_surface` writes. Identical writes within one tick
can request the same rescue repeatedly. They paired with **18** `request`
calls and **18** increments, not 95 independent events. No rail return, rail
geometry, low-height, stall or unresolved request accounted for a rescue.
All six third rescues took `rescue_limit`, not `engine_or_missing_ground`.

Across all 18 events, the decision began at 2,827.152–2,840.931 m and ended at
2,718.908 m. These are decision boundaries, not contact coordinates. The
surface handler identifies a simulator trigger, not a particular obstacle,
a physical fall, or the action that would avoid it. The six `fell` labels
alone establish none of these. Unlike the [R18 example](reset-cause.md),
there was no initial rail-return rescue here. Repeated attempts within one
race are not independent trials.

For a follow-up, compare the **first approach** to a verified rescue-free
crossing before testing an action change. This panel has no successful
control and supplies no new demonstration or evidence of transfer.

## Reproduce offline

Use the prepared local Node/torch environment, the R15 actor exports, the
original `teacher-gaps-r26` workspace and the `ground-loss-d` bundle with its
profile link. Keep the copied server, counters, branch hits and plans under
`runs/`. Choose a new output name each time.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
export KARTSIM_GYM_MLFLOW=0 PYTHONDONTWRITEBYTECODE=1
just test -p no:cacheprovider -q tests/test_desert_resets.py
just desert-resets --out runs/desert-resets-local
```

One JS worker at a time, 180 CPU seconds allowed. The measured run used
40.25 CPU seconds including exited children at summary creation (40.58 CPU
seconds for the full command, 37.95 s wall). The eight targeted tests passed
separately in 3.23 s wall. The timing guard checks between processes, not
inside a running worker.

- R26 summary SHA256: `2f956f372422ce7dba5c9d26dc52126cb4e77afbcff9a93f5dc7d6286d452af6`
- R26 counter SHA256: `3e34486e9c120ea00903bf8b708d9b03bea66982e0d009afc6fb7c236b933887`
- R27 summary SHA256: `59aaef94b8821880890b8fc56318a1faaf67bd181da38ad46dddce131fe687d1` (includes timing; compare rows on rerun)

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
