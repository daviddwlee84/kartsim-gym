# Does live feedback help after a steering override under changing delay?

## Frozen protocol input

Use the three unreflected final Eight actors and six development track/kart
pairs from [scratch recovery](scratch-recovery.md), not selected finishes.
Each actor started from scratch (128 PPO updates, 5,242,880 decisions, 655,360
per source road). No training, new layout, reserve access or model selection.
Only the queue schedule is new. Reuse the scratch audits and actor hashes,
KartSim `6c631c8`, strict native, official starts, evaluation seed 20700.
The offline runner checks the local pin, not remote freshness.

1. For each of 18 cells record one undisturbed deterministic proposal tape.
   Use target delays **0 → 2, 173 → 5, 593 → 1, 1231 → 4** (zero-based
   decision → delay in 32 ms decisions) on every start. Only the evaluator
   sees the schedule, queue and metrics. Check each applied command against
   an independent FIFO and native input echoes, including the terminal step.
2. Allocate left and right to every cell (36 slots). Replay the original
   proposals through index 239, then overwrite only steering on proposals
   240–247, retaining all other donor heads. Do not flush the queue. Require
   identical reset and pre-override histories against the donor and identical
   histories through release between arms: observations, proposals, applied
   commands, cursor, progress and indexed FIFO including the five pending
   proposals. Fail closed on disagreement.
3. At 248 resume the same deterministic raw policy on current observations
   or play the **undisturbed** proposals at their original indices. Never
   shift, extend or pad the tape. Live runs to game termination. Fixed stops
   at termination or tape exhaustion (censored, not a game DNF). Record
   unchanged windows separately and check that they reproduce the donor.
   Keep donor DNFs, including those too short to release, and terminations
   during forcing. Do not substitute a new offset or drop a slot.
4. Primary comparison: changed, released pairs with a finishing donor. Count
   finishes **by the donor's decision count** on both sides of each pair.
   The gate requires strictly more live-only than fixed-only finishes for
   each actor and for each steering direction pooled over actors. This
   screens for timely recovery; it penalizes slower recoveries. Report full
   simulator finishes separately, including late live finishes. Never infer
   a fixed DNF from a cutoff. Separately count peak progress gains of at
   least 100 m from release within 375 subsequent decisions (12 s); mark a
   short exhausted tape without a hit as unknown. Also summarize changed
   forks with a DNF donor separately. Local progress cannot pass the gate.

The two directions share a donor; the slots are not independent trials.
This tests feedback versus one fixed tape, not delay identification, wall
recovery specifically, or generalization to unseen roads.

## Offline invocation

Set the three variables to the audited study roots. Use an unused output
folder under `runs/`. One worker, one Torch thread, 165 CPU seconds including
native children. The runner saves this protocol with the plan before reset,
retains completed rows on a budget stop and withholds the gate if incomplete.
Read `summary.json` for measured counts and the gate; raw rows stay private.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_recovery_transfer.py tests/test_scratch_recovery.py
just recovery-transfer --original "$ORIGINAL" --counterpart "$COUNTERPART" --paired "$PAIRED" --out runs/recovery-transfer
```

## Matched results

All 18 undisturbed starts and both overrides per start were kept. Four donors
failed with `noProgress`; 14 finished. Seven of 36 steering windows changed no
command. All 29 effective overrides reached release; no playback ran out of
commands. The 90 native starts used 279,520 verified decisions and 30.86 CPU
seconds. Repeated directions from one donor are correlated.

| Changed windows with a finishing donor | Pairs | Live by donor deadline | Live final | Fixed final |
|---|---:|---:|---:|---:|
| Eight 141 | 6 | 3 | 6 | 0 |
| Eight 142 | 7 | 5 | 7 | 0 |
| Eight 143 | 9 | 5 | 9 | 0 |
| Total | 22 | 13 | 22 | 0 |

The common-deadline gate passed for all three actors and both sides (left
4/9, right 9/13, fixed 0 for both). Nine live recoveries finished late.
Live and fixed reached the local +100 m threshold in 22/22 and 18/22 cases
respectively. Fixed ended in 17 `noProgress` and five `stuck` failures.

The seven effective cases with a **failed** donor are a separate diagnostic:
one live finish vs none fixed; both modes reached +100 m twice. Including
these cases gives 23/29 eventual live finishes vs 0/29 fixed. These are
unassisted continuations: no teacher or manual takeover after release.
The experiment establishes that live observation feedback can restore driving
under this particular steering and changing-delay schedule. It does not
establish delay identification, universal wall recovery or robustness on every
road. The next replication must vary the perturbation timing before tuning.

## Timing replication protocol

After the 240 result, repeat the same unmodified policies, donors, seeds,
queue schedule, comparisons and gate with `--offset 400` and `--offset 800`
in separate fresh outputs. Keep five and one pending proposals respectively
at release. The original 240 result is not part of this replication gate.
Require the original common-deadline test at **each** additional offset. An
early donor or a no-op is retained separately, never replaced. Report eventual
finishes for all effective released pairs including those from failed donors.

## Replication results

All 18 donor proposal sequences and complete donor observation digests matched
across offsets. These are repeated interventions on the same trajectories,
not independent tracks or 72 independent drivers. There were no tape cutoffs
among the primary comparisons. All first-stage input histories and pending
queues matched before the live vs fixed branches diverged.

| Offset | Changed with finishing donor | Timely live / fixed | Eventual live / fixed | Local +100 m live / fixed |
|---|---:|---:|---:|---:|
| 240 (original) | 22 | 13 / 0 | 22 / 0 | 22 / 18 |
| 400 | 24 | 15 / 0 | 24 / 0 | 24 / 17 |
| 800 | 26 | 14 / 0 | 26 / 0 | 26 / 22 |

The two follow-ups passed independently. Timely live finishes by seed
141/142/143 were 4/8, 4/7 and 7/9 at 400 and 4/9, 6/7 and 4/10 at 800.
Left/right timely finishes were 8/11 and 7/13 at 400 and 7/14 and 7/12
at 800. Fixed had none. The 400 run used 90 starts and 277,487 verified
decisions (29.37 CPU s); 800 used 82 starts and 277,271 decisions (28.67 CPU s).

Across all three timings, 108 planned side windows yielded 14 no-ops, four
early donors and 90 effective released pairs. On the 72 with finishing donors,
live finished 42 by the deadline and 30 later. On the other 18, live finished
5 (1/7, 1/7, 3/4); fixed had no finish and one censored tape at 400. Thus **77
of 90** live continuations finished. The 72/72 conditional result does not
apply to the original failures. This is a reproducible benefit over aligned
playback, not a demonstration of general collision avoidance or lag inference.

Repeat the command above with `--offset 400` and `--offset 800`, each with a
fresh `--out`. The original invocation still defaults to 240.

Use the three full directories in order (240, 400, 800). This reads the
saved proposals, pre-intervention and release snapshots, donor hashes and
queue contents, not just the three summary counts. It does not execute any
new races.

```bash
just recovery-report --studies runs/recovery-transfer runs/r17-recovery-400 runs/r17-recovery-800 --out runs/recovery-aggregate
```
