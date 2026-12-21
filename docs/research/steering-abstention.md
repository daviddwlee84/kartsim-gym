# Does waiting for a second wall flag protect clean finishes?

[Recovery](../learn/recovery.md) · [First-contact steering](wall-steering.md) · [R88 retention](steering-retention.md)

**No. R94 retained 46 of 48 clean finishes but lost all three original
conversions.** Waiting avoided all three R88 regressions and introduced two
others. Keep uninterrupted Live driving as the default. A contact can be
brief even when the Student needs help.

## What was fixed before the comparison?

Use the same 51 official starts as [R88](steering-retention.md). At the
first pair of consecutive pre-action `wall_contact` flags, start Right on
the **second** flag. An isolated flag does not disarm the rule: a later
pair can still trigger it. Override only steering for eight decisions
(256 ms), then hand back control permanently. All other heads use current
Student observations. No look-ahead, road-specific thresholds or second
pulse. Terminal observations cannot trigger a command.

The frozen R28 width-256 Students (seeds 281–283) drove greedily on JS
`6c631c8`, kart 0, reset 999, repeat 2. No training or split changes. The
[development census](student-development-coverage.md) supplied 16 directions
where all three Students finished without rescue. Require **48/48** such
finishes and, separately, **3/3** `village_R14` Live failures converted to
rescue-free finishes after a direct edit and at least one decision back
under Student control. Neither gate can compensate for the other.

## Why the conversions disappeared

Each `village_R14` Live run had contacts, but none had two adjacent flags.
All three therefore kept the Live commands through failure. These are
trigger misses, not failed Right pulses.

| Seed | Live flags | First decision | R88 Right (s) | R94 = Live |
|---|---:|---:|---:|---|
| 281 | 3 | 619 | 201.920 | `noProgress` |
| 282 | 8 | 1,349 | 205.392 | `noProgress` |
| 283 | 5 | 1,921 | 205.824 | `stuck` |

## Which clean starts changed?

A miss means no adjacent pair anywhere on Live. A no-op means the rule
triggered but the Student already chose Right for the whole pulse.
All 48 starts count, including misses, no-ops and failures.

| Seed | Strict | No contact | Isolated only | No-op | Changed | Direct edits |
|---|---:|---:|---:|---:|---:|---:|
| 281 | 15/16 | 2 | 9 | 1 | 4 | 32 |
| 282 | 16/16 | 5 | 10 | 0 | 1 | 8 |
| 283 | 15/16 | 5 | 8 | 0 | 3 | 17 |
| All | 46/48 | 12 | 27 | 1 | 8 | 57 |

All three clean starts lost by R88 had only isolated contacts. Abstention
restored the Live finishes on `china_R02_rvs` (281, 202.736 s), `china_R02`
(282, 202.736 s) and `beach_R04` (283, 68.560 s). But `china_R02_rvs` lost
a **different seed**, 283, and `wkc_R06` lost 281. Both ended in
`noProgress`. No R94 start had a rescue or ended during a pulse.

All nine triggers are below. Decisions are zero-based; times are seconds.
Only one pulse began immediately after the first contact. Waiting usually
selected a later encounter, not just a one-decision delay.

| Direction | Seed | First flag | Trigger | Edits | Live | R88 | R94 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `china_R02` | 281 | 362 | 2,239 | 8 | 210.176 | 208.368 | 210.176 |
| `china_R02_rvs` | 283 | 563 | 799 | 8 | 205.344 | 205.344 | DNF |
| `forest_R07` | 281 | 221 | 4,765 | 0 | 156.720 | 156.368 | 156.720 |
| `forest_R07` | 283 | 224 | 2,282 | 1 | 156.224 | 155.520 | 158.576 |
| `village_R10` | 282 | 2,672 | 2,673 | 8 | 139.216 | 139.120 | 139.648 |
| `wkc_R03` | 281 | 546 | 2,485 | 8 | 167.744 | 167.744 | 161.888 |
| `wkc_R03` | 283 | 655 | 2,007 | 8 | 169.200 | 169.200 | 165.216 |
| `wkc_R06` | 281 | 4,259 | 4,303 | 8 | 167.632 | 166.464 | DNF |
| `wkc_R07` | 281 | 550 | 573 | 8 | 163.808 | 163.808 | 164.144 |

Among 46 strict pairs, R94 minus Live had median 0 ms: two faster, three
slower and 41 ties. One tie (`china_R02`, 281) had a different action tape.
This excludes both failures and does not establish a speed advantage.

## Verification and limits

Rechecked the hash-bound R88 plan, grid, scores, 102 previously stock-replayed
control tapes and counters, and 51 Live flag histories. Without a qualifying
pair, the deterministic rule cannot depart from Live: reuse 42 verified
Live runs (194,270 decisions), not 42 new simulations. For all nine triggers,
run the online rule from reset and check the Live prefix, proposals, steering
edits and rescue counters. All nine new tapes (44,624 decisions), including
the no-op and both failures, matched stock JS replay on commands, outcome,
time and terminal progress. The no-op also matched Live flags and result.

One CPU Torch thread, one JS worker at a time, 42.63 CPU seconds including
children (360 s cap), 31.67 s elapsed. This is a reused development panel,
not an independent evaluation. Three conversions on one direction do not
establish general recovery. The rule changes both **whether** and **when**
to intervene. A next test should hold the first decision fixed and compare
abstention using only state already available there, under the same two gates.

## Reproduce offline

Requires the private R28 checkpoints, R88 archive and counter bundle,
prepared stock workspace and local Node. Use a fresh output directory.
The archive test checks the named R94 output when present.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export TMPDIR="$PWD/runs/r22-tmp"
just steering-abstention --out runs/steering-abstention-r94
just test tests/test_steering_abstention.py
```

SHA-256 for this run (the summary includes measured times):

- R88 input: `d1d8400a187fdd3ca93ed959a13c46bca6d03a22860282a87d5c754c2907e726`
- R94 plan: `ffce847a3b14a4aee994d03b4a3ffc392be17c5ec744e73e98401d71d790a3fd`
- R94 summary: `8d7cf695380ad16563590793b8986ef9ee5b11049c4c7e1bbe87faa6fad57a98`

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
