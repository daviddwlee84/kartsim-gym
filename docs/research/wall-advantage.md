# Can a model choose when Back helps at first contact?

[Recovery](../learn/recovery.md) · [Paired wall branches](wall-counterfactual.md) · [Warning classifier](rescue-warning.md)

**Not reliably across seeds.** The selector chose Back on eight of 54 starts.
Only two of those eight had comparable windows. One gained 18.47 m, the
other lost 5.40 m. The small positive average does not establish a useful
recovery policy.

## Predict the difference, not the failure

R86 uses the frozen R85 outcomes for R28 Students 281–283 on the 18 shared
failure directions (JS `6c631c8`, stock kart 0, reset 999). There is no new
driving. Both choices start at the same first wall contact. Back overrides
acceleration for 16 decisions and returns control; Live continues as before.
The target is the difference in average route progress at offsets 81–96.
An assisted or short window has no label, not a zero label.

Use the R68 proxy grouping to hold out all seeds and both directions of
each layout together. For each of 16 groups, fit only on complete pairs
outside it. Standardize the 58 R58 motion, gate and ray features using
training means and population standard deviations (floor 0.00001), clip
to ±8 and fit ridge regression with an unpenalized intercept. The penalty
on the sum of squared errors is the training count times the squared weight
norm. Choose Back only if predicted gain is strictly positive. No threshold
search or use of held-group outcomes in fitting. These are development
roads, not a sealed evaluation or one deployable model.

## Compare with doing nothing

Make decisions for all 54 starts. For the common 44 eligible pairs score
zero for choosing Live, or the measured gain for choosing Back. The hindsight
ceiling chooses whichever branch actually did better. Require a positive
mean versus Live for each seed and overall, and a higher overall mean than
always choosing Back.

| Seed | Eligible | Back chosen / all | Chosen without label | Always Back (m) | Selector (m) | Hindsight (m) |
|---|---:|---:|---:|---:|---:|---:|
| 281 | 14 | 3/18 | 2 | −14.228 | +1.319 | +3.238 |
| 282 | 16 | 2/18 | 2 | −27.175 | 0.000 | +0.003 |
| 283 | 14 | 3/18 | 2 | −20.768 | −0.386 | +1.336 |
| All | 44 | 8/54 | 6 | −21.017 | +0.297 | +1.456 |

The two measured selections were `mine_R07` (281, +18.47 m) and `desert_R03`
(283, −5.40 m). The six unscored selections were all three `ice_R02` starts,
`mine_R05` for 281 and `mine_R07` for 283 with assistance, plus a short
window on `mine_R05` for 282. On that last start Back ended in `stuck`
after 1,020 decisions versus 1,983 to `noProgress` for Live.

Counting all 54 selected outcomes gives 32 `noProgress`, 14 `fell`, eight
`stuck` and no finishes. Live had 12 falls. Neither branch finished on any
start, so a selector between these exact branches cannot supply a finish.
Do not tune this threshold on the same outcomes. Test a different maneuver
and account for early termination before fitting another selector.

## Which choices had a measurable gain?

Only two of the eight Back choices entered the 44-pair mean. The other
42 eligible pairs contributed zero because the selector chose Live.

| Choice | Eligible | Rescue in either or both runs | Short window | Starts |
|---|---:|---:|---:|---:|
| Back | 2 | 5 | 1 | 8 |
| Live | 42 | 1 | 3 | 46 |

Eligibility depends on both [R85 branches](wall-counterfactual.md), so it is
known only afterward. Check length first. On `mine_R05` (282), only Back
ended too soon. Contact preceded Back's end at 1,020 decisions, leaving
more than 96 decisions on Live's 1,983-decision run. Short windows can also
contain rescues. For complete windows, the rescue column counts pairs
with a rescue from reset through the window end. The public counts do not
identify which branch needed help or which was rescued first.

For a sensitivity check, suppose a separate utility covers all 54 starts
on one scale. Give the 46 Live choices zero difference from Live by identity
and keep the two measured Back gains. If the six unscored Back choices
average `u` relative to Live, the total difference is about `13.07 + 6u`.
It turns negative below a break-even average of roughly **−2.18**. The
published gains are rounded. This hypothetical comparison leaves the six
progress labels missing and establishes no causal effect. Live, always Back
and the selector each finished **0/54** starts.

## Reproduce offline

Verify the R85 inputs, both tapes, rescue counters and labels. Local cost:
1.18 CPU seconds (30 s limit). Summary SHA256:
`7b90412d46c55f47563d61f3c0acc2179d9e5e99389e981789194983c20f042b`.

```bash
just wall-advantage --out runs/wall-advantage-local
just test tests/test_wall_advantage.py tests/test_wall_counterfactual.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
