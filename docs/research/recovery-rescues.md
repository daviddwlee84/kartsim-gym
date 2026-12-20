# Did the changing-delay recoveries need automatic rescues?

[Recovery transfer](recovery-transfer.md) · [Rescue-free finishes](rescue-free.md) · [Research log](../index.md)

## R21 protocol

Audit the existing R17 trajectories, not new independent trials. Keep all 18
unique changing-delay donors (including four DNFs) and every eventual live
finish after a changed, released override at decisions 240, 400 or 800, on
both sides. Of 108 slots, exclude 14 no-ops and four early donor slots.
Keep the original 72 changed slots with finishing donors separate from the
18 with DNF donors. Measure all 72 and five live finishes respectively;
leave the 13 live DNFs and all fixed continuations unmeasured. Do not replace
any failed verification or select by speed, kart or observed rescue count.

Reuse the unmodified, greedy eight-road scratch actors (training seeds
141–143; no parent, training or split change), evaluation seed 20700 and
KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`. The exposed panel is
`village_R01` (practice, 1398 and 83), `wkc_R04` (1398), `china_R07`
(practice) and `village_R12` (83). No new layouts. Keep the original lag
schedule (2, 5, 1, 4 decisions starting at 0, 173, 593, 1231), eight
steering proposals and pending FIFO at release. One worker, one Torch
thread, 340 CPU seconds including verification; stop short of the cap.

Require an exact instrumented JS match to the native R17 trace, including
reset and subsequent observations, proposals, applied actions, queue cursor,
progress and terminal flags. Check pre-override and release snapshots, final
outcome, decision count and finish time. Count only observed increases in
`car.rescues` during physics ticks, before auto-reset. Check the event prefix
against the donor before forcing. A rescue-free finish requires **zero**
increases over the whole race. Also distinguish events during the forced
window from those after release. No reset labels from inferred conditions.

## Measured result

**No automatic rescues occurred in any of the 77 live finishes or 18 original
donors.** All 95 replays matched. The 14 finishing donors and four
`noProgress` donors each had zero counter increments. The following columns
count the same R17 interventions, not additional evidence from fresh starts.

| Donor outcome | Offset | Changed slots | Rescue-free live finishes | Of those, by donor decision count | Live DNFs not measured |
|---|---:|---:|---:|---:|---:|
| Finished | 240 | 22 | 22 | 13 | 0 |
| Finished | 400 | 24 | 24 | 15 | 0 |
| Finished | 800 | 26 | 26 | 14 | 0 |
| **Finished total** | | **72** | **72** | **42** | **0** |
| DNF | 240 | 7 | 1 | 1 | 6 |
| DNF | 400 | 7 | 1 | 1 | 6 |
| DNF | 800 | 4 | 3 | 2 | 1 |
| **DNF total** | | **18** | **5** | **4** | **13** |

For a DNF, the decision count marks failure, not a finish time. All five
finishes in that group were rescue-free, but only **5/18** changed slots
finished. Even among the finishing donors, 30 of the 72 live finishes took
longer than the donor. Rescue-free does not imply fast or collision-free.

## Verification and limits

The JS observer used the stock eval server with the archived kart ID and
checked the actual car ID. Practice, 1398 and 83 each contributed six donors
and respectively 31, 28 and 18 live finishes. Each track/kart process reused
official auto-resets only when the complete seeded R17 history matched.
The observer checked the cumulative tick increments against the car counter
after every decision and logged the terminal value before auto-reset. A
separate join of the raw counter records to the R17 archives confirmed 95
complete records, all starting and ending at zero. The replay took 83.11 CPU
seconds for 445,819 decisions and 891,595 physics ticks.

This rules out counted automatic rescues as an explanation for these
finishes. It does not establish general robustness or how the 13 unsuccessful
live continuations failed. Offsets and sides share donors, and rescues were
observed on exact JS reproductions, not read from native internals. There
was no positive event in this panel; see the [separate R20 audit](rescue-free.md)
for examples where a finish did involve a rescue. Retain R17's paired
interpretation and record the counter directly on future failures as well.

## Reproduce offline

Use the prepared pinned workspace and the original local archives. The script
checks SHA-256 over each R17 panel (all JSON files in filename order),
validates the R17 plans, slots and common tapes, and checks track, profile,
server and actor hashes. Only verified actor bytes are loaded with
`weights_only=True`. The actors are `out/study/eight/actor.pt` under
`runs/r14-counterpart-a`, `runs/r13-fresh-a` and `runs/r14-paired-a` in seed
order. The panels are `runs/recovery-transfer`, `runs/r17-recovery-400` and
`runs/r17-recovery-800`. Use a fresh output directory:

```sh
UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 just recovery-rescues --out runs/recovery-rescues-repeat
```

The measured `runs/recovery-rescues/` contains `plan.json` (SHA-256 prefix
`b9e3ffcd0754`), the private observer workspace with `counts.jsonl`, and
`summary.json` (`3aeb9894c5fd`). The plan captured the protocol before the
first replay. These artifacts are local, not bundled with the site.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
