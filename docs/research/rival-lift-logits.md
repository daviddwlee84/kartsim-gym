# Can rival measurements move scores without changing actions?

[Evaluation](../learn/evaluation.md) · [Rival throttle lift](grid-rival-lift.md) · [Set encoder](set-opponents.md)

**Yes. All five action heads responded in score space in every one of the
13 slowing approaches. None switched its greedy choice.** This is evidence
of input sensitivity in the frozen adapter, not of learned following,
braking or safer driving.

## Exchange measurements only

R96 keeps all 13 [R93](grid-rival-lift.md) cases in which the rival actually
slowed in both visibility modes. Two of the original 16 grid slots lacked
an approach and one had an edit without a lower mean speed. Reproduce both
Visible races per selected slot: normal and lift. Keep the R79 seed-41
Set adapter and its frozen Home expert parent, live expert rivals, JS
`6c631c8`, `village_R01`, practice karts, reset 999, collisions and slipstream
on, catchup off. There is no retraining, new rival or unfamiliar road.

Use offsets 1–15 after the trigger. Stop before the first new impact or
rescue of either focal or selected rival in either run. At each offset:

1. Fix the normal ego state and mask. Query the model with the normal and
   lift **entire peer matrices**. Require matching occupancy.
2. Repeat with the lift ego state and mask fixed. Reconstruct the actual
   command on both factual inputs. Never drive using a swapped input.
3. Zero the measurements in both variants, preserving the mask. Require
   exactly equal logits under this Presence control. This is a pipeline
   sanity check, not evidence that the model understands another driver.

Within each head subtract the mean logit before measuring the maximum
absolute change. A constant shift changes neither softmax nor the winner.
The greedy margin is the largest raw logit minus the second largest. Require
at least two different starting slots per size with the same head above
0.00001 on both ego anchors at the same offset. The cutoff is a numerical
diagnostic, not a threshold for useful behavior.

## Results

| Karts | Starts | Pre-impact offsets | Slots above cutoff per head | Greedy flips |
|---|---:|---:|---:|---:|
| 3 | 2 | 26 | 2/2 | 0 |
| 5 | 4 | 56 | 4/4 | 0 |
| 8 | 7 | 102 | 7/7 | 0 |

Both anchors returned identical pairs of score vectors at all 184 offsets.
They are not 368 independent samples. The following descriptive medians use
one pair per offset. The middle column is the top-two gap with normal peers;
the last is the absolute change in that gap under the swap.

| Head | Median max centered change | Median normal margin | Median absolute margin change |
|---|---:|---:|---:|
| Steer | 0.000890 | 0.750291 | 0.001174 |
| Acceleration | 0.000427 | 17.794380 | 0.000205 |
| Drift | 0.000528 | 4.089971 | 0.001056 |
| Booster | 0.000877 | 0.892159 | 0.001754 |
| Exceed | 0.000818 | 0.832599 | 0.001636 |

For acceleration, even the smallest normal margin was 6.236 while the
largest centered change was 0.002052. The acceleration choice was never
close to flipping in this sample. Other heads can have smaller margins;
no head changed its choice. This does not isolate a single rival because
all measured peer rows were exchanged. Test the contribution of the frozen
solo actor versus the residual head before changing the training objective.

## Reproduce offline

Requires the verified R93 archive, R79 controls and prepared Home workspace.
The 26 full replays matched the original 86,939 world decisions, clocks,
proposals and speed histories. Cost: 78.31 CPU seconds including children
(320 s limit), 75.16 s elapsed. Summary SHA256:
`61523134f497840ad9245497470501de71aa704ddde44091e6e111be523451fc`.

```bash
just rival-lift-logits --out runs/rival-lift-logits-local
just test tests/test_rival_lift_logits.py tests/test_grid_rival_lift.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
