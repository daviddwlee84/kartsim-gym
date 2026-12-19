# When the actuator delay changes mid-race

[Fixed-delay recovery](delay-recovery.md) · [Delayed actions](../learn/delay.md) · [Research log](../index.md)

**Can the driver notice a change, and does noticing it help?** The adaptive
wrapper identified the new lag after all 21 changes it experienced. It did
not add a finish over a single lock: **13/20 vs 13/20** on changing schedules,
also 13/20 without a guard. The two extra finishes on the five **fixed** controls
were already available to the original guard. Do not credit them to adaptation.

## Actuator and controller contract

One decision is 32 ms. The evaluator receives proposal `u[i]` before delivering
`u[k]` to the native engine, with `k = max(previous_k, i - target[i])`, initially
`previous_k = 0`. This repeats the first proposal during fill. A rise from 1 to
3 holds the most recently played command twice; a fall from 3 to 1 skips two
stale commands. Holds repeat the **command**, not the observation or physics.
The cursor never reverses, reads a future proposal or flushes the history.
The final target remains in force through termination. This models a receiver
adjusting its playout buffer, not independent packet jitter.

All arms use the same frozen, deterministic eight-track PPO and its normal
observation. Only the evaluator sees the schedule, cursor, applied commands,
route progress and race clock. No fork index, track or kart ID goes into the
guard. It uses wall contact and absolute forward speed below 20 km/h; the
estimator uses only the driver's **submitted** commands and successive five-field
input echoes. The evaluator separately checks each actual echo against the
command sent to native. It never passes that check to the driver.

- **Baseline:** ordinary policy throughout.
- **Once:** eliminate inconsistent constant lags 0–6 as in `EchoDelay`; stop
  checking at the first unique lag.
- **Adaptive:** keep checking that lag. On contradiction, invalidate it, discard
  that echo and the next five from the fit, then eliminate candidates again.
  Keep all proposals across the change. The six-sample exclusion covers the
  longest possible hold within the assumed bound. It is counted from an echo
  mismatch, not a known event. No unique answer means no correction.

At a slow contact both guards project only the input echoes through the last
`estimated_lag` proposals and ask the same PPO again. Lag zero leaves the state
unchanged. An edit means a different proposal on that very observation. The
response to an echo can affect only the **next** decision or later.

## Matched continuations

Entries are zero-based decision indices, not progress gates or the historical
contact cut. Each profile runs on every pair below.

| Profile | Initial lag | Changes (decision → lag) | Changes reached / scheduled |
|---|---:|---|---:|
| Fixed control | 2 | none | — |
| Rise | 1 | 537 → 3 | 5/5 |
| Fall | 3 | 1009 → 1 | 4/5 |
| Return | 2 | 733 → 4, 1649 → 2 | 8/10 |
| Onset, exploratory follow-up | 0 | 865 → 2 | 4/5 |

The baseline starts at the official grid. Each guarded run replays the baseline
**proposals** up to, but not including, the first switch, warming the actuator
and estimator. The fixed control is live from the start. The driver receives no
switch notification. After the cut each arm drives closed-loop, including across
the second switch. The evaluator requires identical proposals, executed commands,
post-step observation bytes and step metadata during replay, then identical
history up to the first edit. It also checks that the first eligible slow contact
is shared. Later contacts need not be matched. On `village_R12` kart 83, fall,
return and onset ended after 337, 600 and 600 decisions respectively, before
the first switch. They count as DNFs, not successful or failed detections.

## Reading the scores

Each cell is **baseline / once / adaptive**, in native finish seconds. `N` is
`noProgress`, `S` is `stuck`. No time is imputed for either. These are 25
matched conditions (75 races), not independent samples of a population.

| Layout, kart | Fixed | Rise | Fall | Return | Onset |
|---|---|---|---|---|---|
| `village_R01`, 0 | N / 131.856 / 131.856 | 141.552 / 139.584 / 139.584 | 122.624 / 122.624 / 122.624 | 140.336 / 140.336 / 140.336 | N / N / N |
| `village_R01`, 1398 | 128.720 / 129.584 / 129.584 | 134.176 / 130.736 / 130.736 | 117.808 / 117.808 / 117.808 | 130.336 / 129.616 / 129.616 | 119.552 / 119.552 / 119.552 |
| `wkc_R04`, 1398 | N / 142.080 / 142.080 | 150.144 / 150.144 / 150.144 | 136.160 / 136.928 / 136.928 | 144.496 / 144.496 / 144.496 | 136.240 / 136.240 / 136.240 |
| `china_R07`, 0 | 149.008 / 153.120 / 153.120 | S / S / S | 142.256 / 142.256 / 142.256 | 151.232 / 152.864 / 152.864 | S / S / S |
| `village_R12`, 83 | N / N / N | N / N / N | N / N / N | N / N / N | N / N / N |
| Finishes (each out of 5) | 2 / 4 / 4 | 3 / 3 / 3 | 4 / 4 / 4 | 4 / 4 / 4 | 2 / 2 / 2 |

The original positive-to-positive panel finished 11/15 in each arm. **All 15**
once/adaptive trace hashes matched, even when the estimated lag differed. Most
of the forecast overwrites the echo with the newest pending command at *any*
positive lag; side steering can depend on earlier commands. A more accurate lag
need not change the input to PPO. We added onset **after seeing this**, because
locking at zero prevents any projection. The original 20 rows including fixed
controls reproduced on the expanded run; they are counted once.

Across all 20 changing conditions, 17 reached a switch and 16 had a subsequent
eligible contact. Adaptive made 46 edits in 136 eligible decisions, editing 11/20
races. Compared with baseline it was faster on 3/13 shared finishes, slower on
2/13 and tied on 8/13. Both guards lost 0.768 s on WKC fall and 1.632 s on
China return. No finish was gained or lost on changing schedules.

**Where adaptation actually changed actions:** on home kart 0 with onset, the
first eligible contact was at decision 3028. Adaptive changed 12 proposals,
starting at 3034; the first different executed command was at 3036. Once and
baseline had identical traces. Peak progress above the contact state over the
next 375 decisions (12 s, truncated at termination) was 0.163 m for both vs
0.182 m for adaptive. All three stalled. This was the only once/adaptive trace
difference in 20 changing cases. In contrast, at fixed 64 ms the same kart's
peak gain went from 0 to 459.515 m under **either** guard.

## Identification is not recovery

Count post-step observations from the first affected action, inclusive. Detection
is leaving the prior lock; reacquisition is the first unique new target, not
merely retaining a stale lock when the target returns. Of 25 scheduled changes,
21 were reached. Adaptive detected 21/21 in 1–15 observations (median 2), and
reacquired 21/21 in 7–23 (median 10, 320 ms), ending each segment correct.
Once detected 0/21; on four returns its unchanged estimate became correct again.
Both guards initially identified 25/25 lags. No fixed control lost its lock.

Of 49,792 observations from the first change onward, adaptive had 43 wrong and
180 unknown post-step estimates; once had 38,658 wrong and none unknown. These
are relative to the **target**, not instantaneous age during a hold. They are
not independent trials or a measure of safe driving. Repeated commands can hide
a switch indefinitely. Short dwell times, noisy or absent echoes, reordering,
lags outside 0–6 and camera-only driving are not covered. Before promoting this
as a recovery method, test a controller sensitive to the entire pending sequence
on new development conditions and require additional matched finishes.

## Reproduce offline

Use an already prepared strict native workspace at
`6c631c8ca1c8ad5986823602b1b5da181052a9e4` (local pin checked, no remote check),
seed 20700, one environment at a time, one Torch thread. The R3 compact export
has SHA256 `36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`,
not the historical training archive's file hash. No training, split change,
reserved roads or new seeds. The 60-race first pass used 32.23 CPU seconds;
the expanded 75-race pass used 37.29 CPU seconds (40.74 s elapsed), including
startup. The output directory must be new.

```bash
export OMP_NUM_THREADS=1 UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
just test -p no:cacheprovider tests/test_adaptive_delay.py tests/test_delay_recovery.py
just adaptive-delay --generalist runs/r3-inputs/eight.pt --out runs/adaptive-delay/reproduction
```

`summary.json` records the pin, input hashes, profiles and all rows. Check
`prefix_n` for early termination, `identification` for segment exposure and
`trace_sha256` for equality of proposal, applied action and observation bytes.
`edits` stores decision, original and submitted flat commands, and estimated
lag. `from_first_trigger` is null without a slow contact; its offsets are
relative to that trigger, not to the actuator switch.

## Timing follow-up: intervene before contact?

`just adaptive-delay --timing --out runs/adaptive-delay/timing` repeats the
25 cases with three live controllers from the official start, no copied
prefix. This is a post-hoc comparison: the baseline makes no edits; adaptive
projects the queue only during slow wall contact; continuous projects it at
every decision with a unique estimate. All use the same actuator. As early
commands can now differ, do not interpret this as a matched crash state.

| Profile | Baseline | Adaptive at wall | Continuous |
|---|---:|---:|---:|
| Fixed | 2/5 | 4/5 | 4/5 |
| Rise | 3/5 | 3/5 | 4/5 |
| Fall | 4/5 | 4/5 | 4/5 |
| Return | 4/5 | 4/5 | 4/5 |
| Onset | 2/5 | 2/5 | 2/5 |
| Total | 15/25 | 17/25 | 18/25 |

Continuous recovered China R07 on the rise (146.656 s) and onset (151.840 s)
profiles, but lost the WKC onset race (wall-only: 136.240 s). It changed
28,082 proposed commands versus 110 for wall-only, counted against the raw
policy on each controller's own states. Across 16 common finishes it was
faster in six and slower by 0.957 s on average (median difference +2.768 s).
One net extra finish is not enough to prefer continuous correction by default.

<!-- related-lessons:begin -->
## Related lessons

- [13 · Delayed actions](../learn/delay.md)
<!-- related-lessons:end -->
