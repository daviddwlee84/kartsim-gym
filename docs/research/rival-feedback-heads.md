# Which early commands matter after coasting?

[Evaluation](../learn/evaluation.md) · [Full replay](rival-coast-feedback.md) · [Contact partners](rival-contact-pairs.md)

**R105 · 2026-12-27 · Negative.** Both partial replays lost mean progress
against One in both conditions. Steering also introduced a Normal target
contact. End replay tuning on these starts and keep the original policy.

## Paired factorial design

R105 keeps the R104 panel: 13 selected approaches under both Normal and
Lift on familiar `village_R01`, seed-41 Set, frozen Home expert rivals,
reset 999, JS `6c631c8`, practice karts, collisions and slipstream on,
catchup off. No training, upstream refresh or reserved roads.

Zero is the unmodified focal driver. All four factorial cells coast for one
decision at offset 1. Use Zero from the same approach and rival condition
as donor at offsets 2–8. One (A) uses live commands, Steering (S) replays
only steering, Rest (R) replays acceleration, drift, booster and exceed,
and Both (B) replays all five. Recompute all remaining commands on live
observations. Resume full control at offset 9. Other karts stay live with
the established rival Lift intervention. This diagnostic needs a donor
trajectory and cannot be used directly as an online driver.

For S and R, match prefix, pulse and first post-pulse frame to One. Audit
actual commands against donor and live proposals, all active seats' five
previous-command observation fields and per-tick contact counters. Require
unchanged commands to reproduce One when no override takes effect. Verify
the archived Zero, One and Both records by hash and recompute their scores.

The same partial arm must beat One in mean signed route progress at 96 in
both rival conditions, with no newly affected target or third-kart approach,
extra focal rescue or interruption, on both the full panel and the panel
excluding eight-kart slot 1. Neither a different winner per condition nor
netting new contacts against avoidances qualifies.

## Estimands

At each checkpoint, average the steering contrasts `(S−A + B−R)/2` and
the remaining-head contrasts `(R−A + B−S)/2` over the same approaches.
The interaction is the difference of differences `B−R−S+A`. Positive
metres mean more progress. For contact incidence use the same contrasts
on counts of affected approaches; positive means more approaches hit.
Count each category once per approach over the full 96 decisions. A kart
can touch both the selected rival and a third kart in the same window.
These are descriptive contrasts on selected, dependent histories. State
divergence can change later live actions, even on heads never overwritten.

## Results

All 52 new windows ran to 96. Across all five arms there were no rescues
or retirements. In each condition S changed 29 steering proposals out of
91; R changed 0 acceleration, 3 drift, 47 booster and 19 exceed proposals.
One S and two R starts per condition had no effective edit and matched One.

Mean progress difference in metres at **8 / 32 / 96**, then **new / avoided**
approaches by partner category through 96. Each row compares 13 paired
starts. T = selected rival, O = any other kart. A is the primary control.

| Rival | Arm vs reference | Metres | T | O |
|---|---|---|---|---|
| Normal | S − A | 0.000 / −0.132 / −7.611 | 1 / 1 | 0 / 1 |
| Normal | R − A | −0.070 / −0.731 / −4.600 | 0 / 1 | 0 / 1 |
| Normal | B − A | −0.070 / −0.717 / −2.789 | 0 / 1 | 0 / 2 |
| Normal | S − Zero | −0.396 / −3.265 / −15.857 | 0 / 1 | 3 / 0 |
| Normal | R − Zero | −0.466 / −3.865 / −12.845 | 0 / 2 | 4 / 1 |
| Normal | B − Zero | −0.466 / −3.850 / −11.035 | 0 / 2 | 3 / 1 |
| Lift | S − A | 0.000 / −0.014 / −3.664 | 0 / 0 | 0 / 1 |
| Lift | R − A | −0.070 / −0.423 / −2.507 | 0 / 0 | 0 / 0 |
| Lift | B − A | −0.070 / −0.320 / +0.317 | 0 / 2 | 0 / 1 |
| Lift | S − Zero | −0.396 / −2.792 / −12.751 | 2 / 2 | 1 / 0 |
| Lift | R − Zero | −0.466 / −3.201 / −11.595 | 2 / 2 | 2 / 0 |
| Lift | B − Zero | −0.466 / −3.098 / −8.770 | 1 / 3 | 1 / 0 |

### Factorial contrasts

Progress columns give the steering main effect, remaining-head main effect
and interaction, respectively. Contact rows use counts of affected starts.

| Rival | Metric | Steering | Remaining heads | Interaction |
|---|---|---:|---:|---:|
| Normal | Step 8 (m) | 0.000 | −0.070 | 0.000 |
| Normal | Step 32 (m) | −0.059 | −0.658 | +0.146 |
| Normal | Step 96 (m) | −2.900 | +0.111 | +9.422 |
| Normal | T events | 0 | −1 | 0 |
| Normal | O events | −1 | −1 | 0 |
| Lift | Step 8 (m) | 0.000 | −0.070 | 0.000 |
| Lift | Step 32 (m) | +0.044 | −0.365 | +0.117 |
| Lift | Step 96 (m) | −0.420 | +0.737 | +6.489 |
| Lift | T events | −1 | −1 | −2 |
| Lift | O events | −1 | 0 | 0 |

The positive interaction at 96 means the combined loss was smaller than
adding the two isolated losses would predict. It does not imply either
partial replay helped. Under Lift only B avoided target contact at both
3/0 and 8/2 relative to A; neither partial replay avoided either target.

### Sensitivity

Without eight-kart slot 1 (12 starts), S minus A at 8 / 32 / 96 was
0.000 / −0.152 / −8.286 m Normal and 0.000 / −0.024 / −5.020 m Lift.
R minus A was −0.076 / −0.794 / −3.981 m Normal and −0.076 / −0.461 /
−2.496 m Lift. All new and avoided counts above stayed unchanged.
Interactions at 96 were +9.205 m Normal and +6.809 m Lift.

### Individual paired starts

Each contact column gives categories touched in **Zero / A / S / R / B**
order. A dash means clean. Deltas are metres versus A at 96 decisions;
the summary also stores per-arm progress at 8 and 32, partner IDs and ticks.

| Karts | Slot | Normal contacts | S | R | Lift contacts | S | R |
|---|---|---|---:|---:|---|---:|---:|
| 3 | 0 | – / O / O / O / O | +0.14 | -3.82 | TO / TO / TO / TO / O | -0.66 | -0.52 |
| 3 | 2 | T / – / T / – / – | +2.42 | -13.37 | T / T / T / T / T | +2.31 | -8.42 |
| 5 | 0 | – / – / – / – / – | -1.79 | -0.88 | – / T / T / T / T | -0.02 | +0.25 |
| 5 | 2 | – / O / O / O / O | -2.65 | -2.46 | T / O / O / O / O | -2.65 | -2.46 |
| 5 | 3 | T / T / – / – / – | -11.83 | -6.57 | T / T / T / T / T | +2.49 | -2.13 |
| 5 | 4 | – / – / – / – / – | 0.00 | 0.00 | – / – / – / – / – | 0.00 | 0.00 |
| 8 | 0 | – / – / – / – / – | +4.29 | +4.65 | – / – / – / – / – | +4.49 | +4.65 |
| 8 | 1 | – / – / – / – / – | +0.49 | -12.02 | T / T / T / T / T | +12.61 | -2.65 |
| 8 | 2 | O / O / O / – / – | -3.79 | -4.71 | O / TO / TO / TO / O | +8.06 | +0.31 |
| 8 | 3 | – / O / O / O / O | 0.00 | 0.00 | TO / TO / TO / TO / TO | 0.00 | 0.00 |
| 8 | 4 | – / – / – / – / – | -4.40 | -3.32 | T / – / – / – / – | -5.02 | -4.31 |
| 8 | 6 | – / – / – / – / – | -0.43 | 0.00 | T / T / T / T / T | +12.15 | 0.00 |
| 8 | 7 | – / O / – / O / – | -81.38 | -17.29 | – / O / – / O / – | -81.38 | -17.31 |

S reproduced the +12.61 m Lift gain at 8/1 but lost 81.38 m at 8/7 in
both conditions despite avoiding contact there. A post hoc check excluding
8/7 moves S versus A to −1.46 m Normal and +2.81 m Lift. The registered
decision is unchanged. These are repeated comparisons on one road, not
evidence about fresh encounters, finishing position or safety in general.

## Next experiment

Close this replay series. Freeze a new panel on development roads only,
using distinct rival policies and one first qualifying encounter per start.
Hash openings and reject overlap with the current panel before scoring.
With the unmodified driver compare Normal and Lift, counting pre-impact
responses, target and third-kart contact, progress and missing encounters.
Require at least two unique qualifying starts per size before interpreting
the results. No donor commands or selection on contact outcomes.

## Reproduce locally

Use [the R104 archives](rival-coast-feedback.md#next-diagnostic-and-reproduction)
and the original `runs/rival-coast-feedback-r104` plan, report and 26 records.
Select a fresh output directory.

```bash
just rival-feedback-heads --archive "$ARCHIVE" --out runs/rival-feedback-heads-r105
just test tests/test_rival_feedback_heads.py
```

52 new branches, 42,676 world decisions including prefixes, 44.93 CPU
seconds including children (180 s cap), 40.88 s elapsed. Summary SHA256
including timing: `8e38343c45275cd50b60d5cd0fb97d0d5ee0f5bf507d8fafee98826787c75260`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
