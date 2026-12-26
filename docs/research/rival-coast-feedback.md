# Does replaying seven focal commands recover progress after coasting?

[Evaluation](../learn/evaluation.md) · [One neutral decision](rival-single-coast.md) · [Contact attribution](rival-contact-pairs.md)

**R104 · 2026-12-27 · Negative.** Compared with immediate control after
one neutral command, replay lost 2.79 m on Normal and gained 0.32 m on
Lift at 96 decisions. Removing eight-kart slot 1 reversed the Lift result.
Keep the original driver. The replay uses counterfactual information.

## Protocol and checks

Use all 13 R103 approaches on `village_R01`, JS `6c631c8`, Set seed 41,
Home expert rivals, practice karts, reset 999, collisions and slipstream on,
catchup off. Local archives only. Zero is the unmodified focal driver and
One coasts at offset 1, resuming immediately. In Replay, match One through
offset 1, replace only the focal command at offsets 2–8 with the same
slot's Zero command under the same rival condition, then resume at 9.
Other karts stay live throughout, including the registered rival Forward
to Neutral substitution in Lift at offsets 0–15. No training or new roads.

Hash-check Zero and One, match opening and prefix, first edit, first frame
after the edit and both first contact ticks. Recompute live focal and rival
proposals on current observations. The policy is feed-forward. At every
step verify all active seats' five previous-action features against executed
inputs, including steering chords. Preserve live proposals and command
echoes in the records. No observation is restored from Zero. Reconcile
tick telemetry against the field and per-seat counters.

At 96 require better mean progress than One in both conditions, no new
contact-positive approaches, no additional rescues and no interruptions.
Also apply the stricter per-grid check from the queue. Both failed. All 26
new branches completed; no rescues or retirements in any arm. In each
condition 62 of 91 replayed commands changed the live proposal, 29 matched.
Eight-kart slot 3 reproduced One without edits. These comparisons are
conditional on visited states, not independent samples of driver ability.

## Progress and paired contacts

Mean signed route metres, Replay minus comparator at **8 / 32 / 96**.
New / avoided counts compare the same 13 starts per condition. A category
counts once if touched at any point. A target and another kart can both
occur within one approach.

| Rival | Reference | Metres | Any new / avoided | Target | Other |
|---|---|---|---|---|---|
| Normal | Zero | −0.466 / −3.850 / −11.035 | 3 / 3 | 0 / 2 | 3 / 1 |
| Normal | One | −0.070 / −0.717 / −2.789 | 0 / 3 | 0 / 1 | 0 / 2 |
| Lift | Zero | −0.466 / −3.098 / −8.770 | 1 / 1 | 1 / 3 | 1 / 0 |
| Lift | One | −0.070 / −0.320 / +0.317 | 0 / 1 | 0 / 2 | 0 / 1 |

At 96, Replay minus One on grids of 3 / 5 / 8 was −4.632 / −2.445 /
−2.459 m Normal and −1.651 / −1.444 / +1.886 m Lift. Replay touched a
kart on 3/13 Normal and 9/13 Lift approaches. These totals match Zero
but hide substitutions between starts.

### Excluding eight-kart slot 1

The 12 remaining starts give the same new and avoided counts. Replay
minus One becomes −0.076 / −0.786 / −3.062 m Normal and −0.076 /
−0.356 / −0.707 m Lift. Against Zero the differences are −0.491 /
−4.124 / −11.923 m and −0.491 / −3.311 / −9.490 m respectively.
Slot 1 gained 12.61 m under Lift. Its only changed proposal was steering
at offset 2 (neutral to right). A single start drives the sign change.

## Individual starts

Slots start at zero. Each letter marks a consecutive same-pair contact
bout in chronological order: T selected rival, O another kart, dash clean.
The three strings are **Zero / One / Replay**. Both progress columns give
Replay minus reference at **8 / 32 / 96** in metres, rounded to 0.01.

### Normal

| Karts | Slot | Edits | Bouts | vs Zero | vs One |
|---|---|---|---|---|---|
| 3 | 0 | 7 | – / O / O | -0.88 / -8.79 / -21.35 | 0.00 / 0.00 / -5.67 |
| 3 | 2 | 7 | TTT / – / – | -0.75 / -3.83 / -5.48 | -0.46 / -2.61 / -3.60 |
| 5 | 0 | 5 | – / – / – | -0.17 / -0.41 / -1.77 | 0.00 / +0.27 / -0.24 |
| 5 | 2 | 5 | – / O / O | -0.73 / -7.95 / -39.49 | 0.00 / +0.01 / -2.65 |
| 5 | 3 | 7 | T / T / – | 0.00 / -4.40 / -5.69 | 0.00 / -3.20 / -6.88 |
| 5 | 4 | 4 | – / – / – | -0.77 / -2.84 / 0.00 | -0.37 / -1.63 / 0.00 |
| 8 | 0 | 7 | – / – / – | -0.61 / -2.29 / -1.34 | -0.11 / -0.29 / +6.35 |
| 8 | 1 | 1 | – / – / – | -0.17 / -0.56 / -0.38 | 0.00 / +0.10 / +0.49 |
| 8 | 2 | 7 | OOO / O / – | 0.00 / -3.31 / -3.60 | 0.00 / -2.52 / -4.32 |
| 8 | 3 | 0 | – / O / O | -0.16 / +0.41 / +4.50 | 0.00 / 0.00 / 0.00 |
| 8 | 4 | 5 | – / – / – | -0.75 / -7.60 / -28.12 | 0.00 / -0.06 / -4.40 |
| 8 | 6 | 1 | – / – / – | -0.28 / -0.78 / -0.49 | 0.00 / -0.01 / -0.43 |
| 8 | 7 | 6 | – / O / – | -0.79 / -7.70 / -40.25 | +0.02 / +0.62 / -14.90 |

### Lift

| Karts | Slot | Edits | Bouts | vs Zero | vs One |
|---|---|---|---|---|---|
| 3 | 0 | 7 | TO / OTO / OO | -0.88 / -6.24 / +0.57 | 0.00 / 0.00 / -1.86 |
| 3 | 2 | 7 | TT / TT / T | -0.75 / -3.00 / -12.07 | -0.46 / -2.01 / -1.45 |
| 5 | 0 | 5 | – / T / T | -0.17 / -0.41 / -3.68 | 0.00 / +0.27 / +1.07 |
| 5 | 2 | 5 | T / O / O | -0.73 / -6.57 / -30.73 | 0.00 / +0.01 / -2.65 |
| 5 | 3 | 7 | TTTTT / TT / T | 0.00 / 0.00 / -6.92 | 0.00 / 0.00 / -4.20 |
| 5 | 4 | 4 | – / – / – | -0.77 / -2.84 / 0.00 | -0.37 / -1.63 / 0.00 |
| 8 | 0 | 7 | – / – / – | -0.61 / -2.29 / -1.78 | -0.11 / -0.29 / +6.35 |
| 8 | 1 | 1 | TT / T / T | -0.17 / -0.54 / -0.13 | 0.00 / +0.10 / +12.61 |
| 8 | 2 | 7 | OOOO / OTOO / OOO | 0.00 / -2.62 / -1.94 | 0.00 / -2.03 / +2.02 |
| 8 | 3 | 0 | TOT / TOT / TOT | -0.16 / -0.30 / -0.59 | 0.00 / 0.00 / 0.00 |
| 8 | 4 | 5 | TT / – / – | -0.75 / -7.60 / -14.25 | 0.00 / -0.06 / -5.02 |
| 8 | 6 | 1 | T / TT / TT | -0.28 / -0.17 / -2.24 | 0.00 / +0.86 / +12.15 |
| 8 | 7 | 6 | – / O / – | -0.79 / -7.70 / -40.25 | +0.02 / +0.62 / -14.90 |

## Next diagnostic and reproduction

One road and seed cannot establish generality. The seven commands mix
steering and other changes. Cross replay of steering alone with replay of
the four remaining heads at 2–8. One and full Replay supply the two existing
corners. Check progress and paired contacts with and without slot 1. This
tests sensitivity to the control channels without deploying a replay.

Use [R103 inputs](rival-single-coast.md#reproduce) and the private
`runs/rival-single-coast-r103` plan, summary and 26 records. Use a fresh
directory. The 26 new windows cover 21,338 world decisions with prefixes,
24.53 CPU seconds including children (180 s cap), 20.87 s elapsed. Summary
SHA256 including timing: `5dbb4b93d7ff4a2613c29bd9ca851d2232077e79447310e3c1efc98b422c971a`.

```bash
just rival-coast-feedback --archive "$ARCHIVE" --out runs/rival-coast-feedback-r104
just test tests/test_rival_coast_feedback.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
