# Does steering earlier clear the first Desert approach?

[Reset mechanism](desert-resets.md) · [Post-reset steering](desert-reentry.md) · [Evaluation](../learn/evaluation.md)

**Neither fixed direction cleared the region.** All 12 pulses changed the
observed trajectory, but none took a driver beyond 2,850 m before its first
rescue. Delaying a rescue can be misleading: Eight 152 with left steering
lasted 332 ticks longer before rescue (5.312 s), yet its peak fell from
2,828.085 to 2,827.937 m.

## How to trigger without looking ahead

R29 moves the [R28](desert-reentry.md) pulse to the first approach. Freeze
one rule before driving: at the first completed decision reporting at least
**2,800 m**, force the next eight steering choices left in one arm and right
in the other (256 ms). Use `KartSimEnv.step()` progress, not a countdown from
a future rescue. Progress is simulator feedback for an external intervention,
not a new actor input. Keep the other four heads live and return all control
to the greedy actor after the pulse. Never retrigger.

Match commands, observation bytes and progress through the trigger, including
the unmodified first steering request. A rescue already reached on the matched
control prefix rules out a late pulse. Check the actual rescue ticks afterward.
Retain missed triggers and commands that already requested the forced direction.
An entirely unchanged arm must reproduce the original trace and outcome.

Score the maximum progress at completed decision boundaries **strictly above
2,850 m** before any rescue. Exclude the whole decision containing the first
rescue, even if it occurs on the second tick. For a race without rescues,
include the final decision. A strict finish requires a finish with zero
rescues; even then a forced steering pulse would be external assistance,
not learned behavior.

## What changed compared with the originals?

Use the same six final [R15 Eight and Sixteen actors](source-scale.md), training
seeds 151–153, on `desert_R01`, a training source for all of them. Official
greedy starts, practice kart 0, seed 999, JS `6c631c8`. No training, split
change or reserve evaluation. Before running either arm, all six controls
matched R27's terminal records, all 18 rescue ticks and the progress on each
side of those rescue decisions. They also matched the R28 original rows and
rescue clocks.

| Actor | Trigger (m) | Original peak (m) | Left peak (m) | Right peak (m) | Changed commands left / right |
|---|---:|---:|---:|---:|---:|
| Eight 151 | 2,800.157 | 2,839.702 | 2,836.261 | 2,836.156 | 3 / 8 |
| Sixteen 151 | 2,800.617 | 2,840.227 | 2,840.302 | 2,841.554 | 3 / 8 |
| Eight 152 | 2,800.278 | 2,828.085 | 2,827.937 | 2,827.964 | 7 / 6 |
| Sixteen 152 | 2,800.851 | 2,835.324 | 2,835.166 | 2,834.670 | 7 / 5 |
| Eight 153 | 2,800.992 | 2,835.891 | 2,838.839 | 2,836.940 | 3 / 5 |
| Sixteen 153 | 2,801.308 | 2,838.140 | 2,837.807 | 2,838.662 | 6 / 6 |

Both arms triggered for every actor at the same paired progress. Left changed
29/48 commands and right 38/48 relative to live requests. There were 29
single-command no-ops, no missed triggers and no wholly unchanged pulses.
Original, left and right each scored **0/6 strict crossings, 0/6 finishes and
0/6 strict finishes**. Every race recorded three rescues, ending `fell` at
2,718.908 m. The protocol requires exact stock JS action replay, time, progress
and outcome for any finish; there were none to replay.

Stop here: these pulses provide no passing example for recovery training.
The negative result concerns one trigger and duration in six paired drivers,
not every possible approach. Decision samples do not locate physical contact,
and rescue counts do not identify the intervention runs' reset mechanisms.

## Reproduce offline

Use the local R15 actors, `desert-resets-r27` archive and workspace,
`desert-reentry-r28` summary, prepared stock JS server and torch environment.
Choose a fresh output name. The plan is written before the first control.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
export KARTSIM_GYM_MLFLOW=0 PYTHONDONTWRITEBYTECODE=1
just test -p no:cacheprovider -q tests/test_desert_approach.py
just desert-approach --out runs/desert-approach-local
```

One JS worker at a time, 41,728 decisions, 180 CPU seconds allowed. The run
used 58.91 CPU seconds through summary creation and 59.37 CPU seconds for the
full command (61.77 s wall). Seven targeted tests passed separately in 3.40 s
wall. The budget guard checks between workers. Compare rows on rerun because
the summary includes timing.

- R29 plan SHA256: `e4a7efb03ffa6bb5e68088720bcdf23fa25f5a4c1db103940d1eac3b85fe0740`
- R29 summary SHA256: `c5238090750c7f9d8755ad2efa9a933c629235c5ea28c62e4ed2b6d6530d9a5d`

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
