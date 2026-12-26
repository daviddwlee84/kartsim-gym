# Did the four-step coast prevent contact or delay it?

[Evaluation](../learn/evaluation.md) · [32-decision control](rival-coast-control.md) · [Original approaches](rival-lift-logits.md)

**R101 · 2026-12-27 · Gate failed.** All three apparent Lift avoidances at
32 decisions became contacts by decision 65. At 96, Live and Coast each
had contact on 9/13 Lift approaches. Keep the original driver.

## Verification and scoring

R101 uses the same 13 selected `village_R01` approaches, Set seed 41,
Home expert rivals, reset 999, JS `6c631c8`, practice karts, collisions
and slipstream enabled, catchup disabled. No training, new roads, upstream
refresh or changes to the policy. Keep the R100 factorial comparison:
rival Normal or Lift at offsets 0–15, focal Live or Coast at offsets 1–4.
All drivers respond to their current observations thereafter.

From reset, validate each branch against its hash-bound R100 record before
decision 33: opening and prefix digests, all 32 joint commands, focal
acceleration proposals, 33 frames and outcomes. Continue to decision 96
(3.072 s) on the same clock. Live controls must also match the longer R79
and R93 tapes. A focal or selected rival retirement fails the gate and
invalidates paired progress. Never replace an interrupted start.

An **event** is an approach with at least one focal kart impact. A delayed
collision is an R100 avoidance where Coast first hits in 33–96. A new
collision at 96 means Coast hit while Live stayed clean through 96. Count
additional impact reports in 33–96 separately, including repeats. Recovery
in metres is the change in Coast minus Live route progress from 32 to 96.
A positive change can still leave a deficit. Require all original Lift
avoidances to survive, lower Lift incidence in each grid, no new Normal
events or extra rescues and nonnegative mean progress difference in every
grid and branch.

## Results by size

All 52 prefixes matched and all windows reached 96 with every seat active
and no additional rescues. Arrows run from Live to Coast. First hits in the
extension count previously clean branches; late impacts include repeats.
Progress is the mean over paired approaches in metres, weighted by start.

| Karts | Rival | Starts | Events at 96 | First hits 33–96 | Impacts 33–96 | Δ32 | Δ96 | Recovery |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | Normal | 2 | 1→1 | 1→1 | 14→1 | −7.18 | −16.00 | −8.82 |
| 3 | Lift | 2 | 2→2 | 0→1 | 2→2 | −5.68 | −11.87 | −6.20 |
| 5 | Normal | 4 | 1→1 | 1→0 | 1→0 | −5.98 | −14.01 | −8.03 |
| 5 | Lift | 4 | 2→3 | 0→1 | 13→1 | −4.49 | −7.99 | −3.50 |
| 8 | Normal | 7 | 1→2 | 0→1 | 4→2 | −4.54 | −10.69 | −6.15 |
| 8 | Lift | 7 | 5→4 | 1→2 | 5→50 | −4.34 | −11.69 | −7.34 |
| All | Normal | 13 | 3→4 | 2→2 | 19→3 | −5.39 | −12.53 | −7.14 |
| All | Lift | 13 | 9→9 | 1→4 | 20→53 | −4.59 | −10.58 | −5.99 |

Under Lift the three original avoidances became first Coast hits at 65,
44 and 40. A new five-kart contact (slot 0) offset a later eight-kart
avoidance (slot 4). Under Normal, Coast avoided three and introduced four
contacts; two of the four first occurred after 32. The original Normal
avoidance survived. Total focal impact counts were 31→6 Normal and 32→60
Lift. Eight-kart slot 1 alone supplied 42 of the 60 Lift Coast impacts.
Only one Normal and two Lift deficits reached parity or better.

## Paired approaches

First focal impact decision Live → Coast (dash: none through 96), signed
progress difference at 96 and recovery since 32, in metres. Slots start at 0.

| Karts | Slot | Normal first | Δ96 | Recovery | Lift first | Δ96 | Recovery |
|---|---|---|---:|---:|---|---:|---:|
| 3 | 0 | –→65 | -23.957 | -13.641 | 26→65 | -2.424 | +5.337 |
| 3 | 2 | 64→– | -8.039 | -4.002 | 11→15 | -21.322 | -17.729 |
| 5 | 0 | –→– | -18.837 | -15.093 | –→55 | +1.373 | +5.154 |
| 5 | 2 | –→31 | -36.681 | -27.667 | 28→31 | -26.831 | -19.203 |
| 5 | 3 | 33→– | -0.529 | +4.087 | 11→15 | -6.506 | -6.506 |
| 5 | 4 | –→– | +0.000 | +6.546 | –→– | +0.000 | +6.546 |
| 8 | 0 | –→– | -9.861 | -5.717 | –→– | -10.309 | -6.165 |
| 8 | 1 | –→87 | -1.849 | -0.375 | 29→44 | -8.883 | -7.433 |
| 8 | 2 | 19→– | -2.983 | +0.518 | 19→40 | -4.070 | -1.266 |
| 8 | 3 | –→12 | +4.725 | +4.694 | 12→12 | -1.326 | -0.364 |
| 8 | 4 | –→– | -26.236 | -17.037 | 34→– | -12.052 | -2.860 |
| 8 | 6 | –→– | -2.607 | +1.265 | 15→19 | -9.428 | -7.234 |
| 8 | 7 | –→– | -36.029 | -26.378 | –→– | -35.743 | -26.092 |

## Next decision

One road, one seed and selected approaches cannot establish generality or
race outcomes. A delayed focal impact could involve a different kart.
Replay the 52 saved branches with passive pair IDs per physics tick. Require
unchanged commands, frames and counters. Group consecutive same-pair hits
into bouts and separate the designated rival from other karts. Check whether
the three delays kept the same counterpart and whether slot 1's 42 impacts
reflect sustained contact. Leave ambiguous pairs unresolved.

## Reproduce

Use the [R100 inputs](rival-coast-control.md#reproduce-locally) and the original
`runs/rival-coast-control-r100` plan, summary and 52 records. The script
pins that exact report including its timing. Use a fresh output directory.

```bash
just rival-coast-horizon --archive "$ARCHIVE" --out runs/rival-coast-horizon-r101
just test tests/test_rival_coast_horizon.py tests/test_rival_coast_control.py
```

42,676 world decisions including prefixes; 36.91 CPU seconds including
children (180 s cap), 32.61 s elapsed. Summary SHA256 including timing:
`f22cee3e80606a4aa97daf304e4f61272b92c306452c7d6e743323d74650465b`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
