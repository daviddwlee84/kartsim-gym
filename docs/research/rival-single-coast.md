# Does one neutral decision protect the approach?

[Evaluation](../learn/evaluation.md) · [Contact partners](rival-contact-pairs.md) · [96-step window](rival-coast-horizon.md)

**R103 · 2026-12-27 · Negative.** One step kept Lift target incidence at
8/13, introduced two third-kart contacts under Lift and four under Normal,
and lost progress in every grid mean. Keep the original driver.

## Fixed comparison

Use the same 13 selected approaches on familiar `village_R01`, JS `6c631c8`,
Set seed 41, Home expert rivals, practice karts, reset 999, collision and
slipstream on, catchup off. No training, upstream lookup or reserve data.
Hash-check the 52 archived zero- and four-step records from R101 and R102;
reconcile every seat and field counter with the pair traces. Run only the
26 new branches. Under Normal or the R93 rival Lift at offsets 0–15,
replace focal Forward with Neutral at offset 1 for 32 ms. Match opening
and prefix hashes, the first edit and the first resulting frame to Four.
Resume live proposals at offset 2. Use all 96 decisions (192 physics ticks).

The plan requires fewer Lift target-positive approaches overall than Zero,
no new third-kart approaches in either branch, no new Normal contacts,
no extra focal rescues or interruptions and no mean progress loss at any
size in either condition. Four is a comparator. A new event means a paired
approach changed from no contact of that category to at least one. The
other direction is an avoidance. Count a new bout after any gap in the same
pair's contact ticks. First means the earliest focal contact; later means
a subsequent bout, possibly with the same kart. Categories can overlap.

## Outcomes

All 78 windows completed without a rescue or retirement. Each row below
uses 13 approaches. T = selected rival, O = any other kart. First and later
are counts of approaches. Bouts and ticks are totals for the focal kart.

| Rival | Steps | Any | T / O | First T / O | Later T / O | Bouts T / O | Ticks T / O |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | 0 | 3 | 2 / 1 | 2 / 1 | 1 / 1 | 4 / 3 | 15 / 16 |
| Normal | 1 | 6 | 1 / 5 | 1 / 5 | 0 / 0 | 1 / 5 | 1 / 5 |
| Normal | 4 | 4 | 0 / 4 | 0 / 4 | 0 / 1 | 0 / 6 | 0 / 6 |
| Lift | 0 | 9 | 8 / 3 | 8 / 1 | 5 / 3 | 16 / 6 | 26 / 6 |
| Lift | 1 | 10 | 8 / 5 | 6 / 4 | 6 / 3 | 12 / 8 | 14 / 8 |
| Lift | 4 | 9 | 7 / 5 | 5 / 4 | 5 / 2 | 10 / 9 | 36 / 24 |

Each pair is **new / avoided** for One relative to its comparator. Metres
are One minus comparator, averaged over starts. Under Lift, the drop from
eight to six target-first starts misses two targets hit later (3/0, 8/2).

| Rival | Comparator | Any | T | O | Mean Δm | 3 karts | 5 karts | 8 karts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 0 | 4 / 1 | 0 / 1 | 4 / 0 | −8.25 | −8.78 | −9.29 | −7.49 |
| Normal | 4 | 3 / 1 | 1 / 0 | 2 / 1 | +4.28 | +7.22 | +4.72 | +3.20 |
| Lift | 0 | 2 / 1 | 2 / 2 | 2 / 0 | −9.09 | −4.10 | −8.89 | −10.63 |
| Lift | 4 | 1 / 0 | 1 / 0 | 1 / 1 | +1.49 | +7.77 | −0.90 | +1.06 |

## Individual approaches

Each string lists bouts in chronological order for **0 / 1 / 4** steps;
dash means clean. Deltas compare One with Zero and Four respectively in
metres. Slots are zero-based. The raw intervals identify individual peers.

| Karts | Slot | Normal | Δ0 | Δ4 | Lift | Δ0 | Δ4 |
|---|---|---|---:|---:|---|---:|---:|
| 3 | 0 | – / O / O | -15.68 | +8.28 | TO / OTO / O | +2.42 | +4.85 |
| 3 | 2 | TTT / – / – | -1.88 | +6.16 | TT / TT / TT | -10.62 | +10.70 |
| 5 | 0 | – / – / – | -1.53 | +17.31 | – / T / T | -4.75 | -6.12 |
| 5 | 2 | – / O / O | -36.84 | -0.16 | T / O / O | -28.08 | -1.24 |
| 5 | 3 | T / T / – | +1.19 | +1.72 | TTTTT / TT / T | -2.73 | +3.78 |
| 5 | 4 | – / – / – | +0.00 | +0.00 | – / – / – | +0.00 | +0.00 |
| 8 | 0 | – / – / – | -7.68 | +2.18 | – / – / – | -8.13 | +2.18 |
| 8 | 1 | – / – / O | -0.87 | +0.98 | TT / T / TTOO | -12.74 | -3.86 |
| 8 | 2 | OOO / O / – | +0.72 | +3.70 | OOOO / OTOO / OT | -3.96 | +0.11 |
| 8 | 3 | – / O / OOO | +4.50 | -0.22 | TOT / TOT / OTOOO | -0.59 | +0.74 |
| 8 | 4 | – / – / – | -23.72 | +2.52 | TT / – / – | -9.23 | +2.83 |
| 8 | 6 | – / – / – | -0.07 | +2.54 | T / TT / TT | -14.39 | -4.96 |
| 8 | 7 | – / O / – | -25.34 | +10.69 | – / O / – | -25.34 | +10.40 |

## Sensitivity and decision

Excluding eight-kart slot 1 leaves 12 starts. In 0 / 1 / 4 order, Lift
target incidence is 7 / 7 / 6, other incidence 3 / 5 / 4, any incidence
8 / 9 / 8, bouts 20 / 19 / 15 and ticks 30 / 21 / 18. The One versus
Four tick comparison reverses from 22 versus 60 to 21 versus 18. Normal
any incidence is 3 / 6 / 3, bouts 7 / 6 / 5 and ticks 31 / 6 / 5.
One loses 8.86 m Normal and 8.78 m Lift against Zero, gaining 4.56 m and
1.94 m against Four. The gate still fails.

One road and adapter cannot establish generality. Contact duration does
not measure severity. In each rival condition, the first post-pulse focal
command difference from Zero was at offset 2 on 11 starts, 3 on one and
10 on one. Next isolate feedback after the pulse: keep rivals
live, replay the focal Zero commands at offsets 2–8 after One, then resume
live control. Compare with One and Zero through 96 on all starts. Test
whether the large progress deficits shrink without new contacts or rescues.
This uses recorded commands for diagnosis only.

## Reproduce

Use the [private R102 inputs](rival-contact-pairs.md#reproduce-locally)
and `runs/rival-contact-pairs-r102` with its original report, plan and 52
tick records. Select a fresh output directory.

```bash
just rival-single-coast --archive "$ARCHIVE" --out runs/rival-single-coast-r103
just test tests/test_rival_single_coast.py
```

21,338 new world decisions including prefixes; 22.49 CPU seconds including
children (180 s cap), 18.90 s elapsed. Summary SHA256 including timing:
`177bbffc4e84766d67619d9ac34121c2abc30fbe3c0e2b695f8f6c2ac1aa136b`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
