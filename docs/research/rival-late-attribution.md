# Did the selected rival cause the late command switch?

[Evaluation](../learn/evaluation.md) · [Fresh approaches](rival-fresh-approaches.md) · [Scoring method](rival-lift-logits.md)

**R107 · 2026-12-27 · Attribution gate passed at one decision.** At offset
46, replacing the selected rival's measurements alone flipped Exceed in
both directions. None of the seven later acceleration differences followed
the exchanged row. This establishes sensitivity of the first choice in one
approach. The effect on driving remains untested.

## Target-only intervention

Keep all 16 usable R106 approaches, the original 845 common offsets and
both factual histories. Use the same Set seed 41, Home expert, Single 141
and Eight 142 opponents, practice karts on `china_R07` and `wkc_R04`,
reset 999 and JS `6c631c8`. No new roads, training or upstream refresh.
Replay both factual runs and require the full saved records to match,
including the history hashes, joint commands, frames and pair telemetry.

In a temporary build, record the seat IDs after the simulator sorts peers
by distance. IDs never enter the policy. At each pre-action observation
locate the selected seat separately in Normal and Lift. Keep ego state,
other rows, row order and occupancy fixed. Copy only the target's eight
features from the opposite history into its current row. Repeat in the
other direction. Incompatible masks or seat sets remain unresolved.

Restore the original row and require exact score and action reconstruction.
Mask only the target and require identical logits before and after swapping.
Also zero only that row with occupancy preserved, zero all measurements
with occupancy preserved, and remove the adapter entirely (Solo). Measure
the largest absolute logit change after centering each head. Count a score
response above 0.00001 on both anchors at the same offset. Test the first
R106 divergence, Exceed at offset 46 on `wkc_R04`, five karts, Eight 142,
focal slot 4, target 2. Require the two swapped winners to follow the donor
and no divergence under any null. The swapped commands are never executed.

## The first switch

All 32 factual continuations matched R106. All 1,690 anchor queries
reconstructed the recorded commands and exact original scores. Masking
the target eliminated all score changes from exchanging its values. No
offset was unresolved. Target rank differed on 87/845 paired offsets.
On the 796 offsets with identical ego state and identical other rows by
seat, swapping the target reproduced the opposite factual logits exactly.

At offset 46 the ego's 82 features and every other seat's measurements
were identical. Target 2 was fourth nearest under Normal and nearest under
Lift. The fixed-row swaps recovered the opposite branch's entire score
vector despite this ordering change. The signed Exceed gap below is
`score(on) − score(off)`. Positive selects on.

| Target treatment | Normal ego | Lift ego |
|---|---:|---:|
| Factual | −0.00170672 | +0.00111242 |
| Opposite history | +0.00111242 | −0.00170672 |
| Target masked out | −0.00638717 | −0.00638717 |
| Only target zeroed, still present | +0.04069024 | +0.04069024 |
| All measurements zeroed, count preserved | +0.16357522 | +0.16357522 |
| Solo actor | −0.08347732 | −0.08347732 |

The gap shifted by 0.00281914 logit units across a narrow boundary. At
offset 47 ego histories already differed. At 49, Normal chose Neutral
with either target row and Lift chose Forward with either row. A direct
target swap therefore does not explain that acceleration difference. It
cannot isolate indirect effects of earlier commands, other karts or physics.

## All events

One approach out of 16 had a changed greedy choice under the swap, only
at 46 and only for Exceed. None changed during the original 16-decision
lift. Counts below are **approaches**, with dependent offsets shown
separately. The threshold measures numerical sensitivity, not usefulness.

| Head | Sensitive approaches | Sensitive offsets | Largest centered change | Normal / Lift swap flips (approaches) |
|---|---:|---:|---:|---:|
| Steering | 16 | 845 | 0.008806 | 0 / 0 |
| Acceleration | 15 | 839 | 0.005195 | 0 / 0 |
| Drift | 16 | 826 | 0.003608 | 0 / 0 |
| Booster | 15 | 838 | 0.007406 | 0 / 0 |
| Exceed | 16 | 840 | 0.009335 | 1 / 1 |

Per approach: C = china_R07, W = wkc_R04; S = Single 141, E = Eight 142.
Grid/slot uses zero-based seats. Rank changes count offsets where the
target occupied different rows. Sensitive offsets follow the head order
above. The largest Exceed change came from a different start with no flip.

| Road/rival | Grid/slot | Offsets | Rank changes | Sensitive offsets | Max Exceed change |
|---|---|---:|---:|---|---:|
| C/E | 3/0 | 7 | 0 | 7 / 7 / 7 / 7 / 7 | 0.0004884 |
| C/E | 3/1 | 14 | 0 | 14 / 14 / 14 / 14 / 14 | 0.0011437 |
| C/S | 5/2 | 11 | 0 | 11 / 11 / 11 / 11 / 11 | 0.0005033 |
| C/E | 5/0 | 94 | 0 | 94 / 94 / 93 / 94 / 91 | 0.0021325 |
| C/E | 5/2 | 90 | 1 | 90 / 90 / 90 / 90 / 90 | 0.0027828 |
| C/E | 5/4 | 95 | 0 | 95 / 95 / 94 / 95 / 95 | 0.0013902 |
| C/S | 8/4 | 1 | 1 | 1 / 0 / 1 / 0 / 1 | 0.0000353 |
| C/E | 8/0 | 95 | 0 | 95 / 95 / 91 / 95 / 95 | 0.0033853 |
| C/E | 8/4 | 95 | 0 | 95 / 94 / 93 / 95 / 95 | 0.0022073 |
| C/E | 8/7 | 34 | 10 | 34 / 34 / 34 / 34 / 34 | 0.0018587 |
| W/E | 3/0 | 95 | 0 | 95 / 95 / 95 / 95 / 93 | 0.0026439 |
| W/S | 5/2 | 4 | 0 | 4 / 4 / 4 / 4 / 4 | 0.0002215 |
| W/E | 5/0 | 95 | 33 | 95 / 95 / 94 / 95 / 95 | 0.0093347 |
| W/E | 5/4 | 95 | 42 | 95 / 92 / 87 / 92 / 95 | 0.0024998 |
| W/E | 8/0 | 15 | 0 | 15 / 14 / 13 / 12 / 15 | 0.0013468 |
| W/E | 8/4 | 5 | 0 | 5 / 5 / 5 / 5 / 5 | 0.0003816 |

## Decision and limits

The runner checked score reconstruction and masked swaps during execution.
The archive lacks the complete score vectors for those checks, so an offline
review can verify the recorded choices and swaps only in part.

The selected case was known from R106. The target row includes position,
relative velocity and heading, so this cannot identify a throttle sensor
or tactical intent. The two factual anchors share the same ego state at
46 and do not provide independent replications. Synthetic swaps after
divergence can mix incompatible histories. Keep the policy unchanged.

Next cross only the executed Exceed bit at offset 46 with Normal and Lift
on this approach. Keep the other four heads and rivals live and resume all
heads at 47. Compare the later command cascade, acceleration at 49, pair
contacts, rescues and progress through 95. Check the previous-command
observation separately from immediate physical effects. Treat this as one
mechanism check; repeat on independent encounters before generalizing.

## Reproduce locally

Requires the [R106 inputs](rival-fresh-approaches.md#reproduce-locally)
plus the original `runs/rival-fresh-approaches-r106` plan, summary and
per-start records. Choose a fresh output directory.

```bash
just rival-late-attribution --archive "$ARCHIVE" --out runs/rival-late-attribution-r107
just test tests/test_rival_late_attribution.py
```

14,950 world decisions including prefixes; 35.40 CPU seconds including
children (180 s cap), 27.16 s elapsed. Summary SHA256 including timing:
`edbea3bb971e085858bbfcf2f85691af3139e811d2703fa9e15081ae1211291d`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
