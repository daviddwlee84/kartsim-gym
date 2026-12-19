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
