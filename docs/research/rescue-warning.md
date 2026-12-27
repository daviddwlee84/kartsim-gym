# Can a live warning recover the two demonstrations?

[Recovery](../learn/recovery.md) · [Oracle timing](assisted-timing.md) · [Wall predictor](live-wall-trigger.md)

**Both target starts finished without rescue, but the classifier failed as a
warning.** Every China alert came far too early, and all nine clean Beach
controls triggered. The resulting runs show that an opening change can alter
the final outcome, not that the driver recognized an impending rescue.

## Train without the target roads

Keep the frozen R81 drivers on JS `6c631c8`, kart 0, official starts and
reset 999. Take the six assisted Live runs on `ice_R03`, `mine_R06` and
`gold_R03` only. For a first rescue tick `t`, use decisions strictly before
`floor(t / 2)`. Label frames 88–104 decisions before that decision positive,
the rest negative: 102 positive and 17,390 negative frames. They represent
six events, not 102 independent examples. The labels describe proximity to
the [oracle clock](assisted-conversion.md), not proven helpful actions.

Fit the R58 32-unit tanh classifier with its 58 local motion, gate and ray
features, training-only standardization, seed 8301 and 256 Adam updates
(LR 0.001; 128 samples per class per update). Freeze before evaluation.
The runtime driver receives no course ID, elapsed time, progress, rescue
history or future labels. At the second consecutive score at least 0.5,
apply Back for 16 decisions once, then resume full policy control. Balanced
sampling means scores should not be read as calibrated probabilities.

Test the four remaining assisted starts and all nine drivers on `beach_R04`,
the alphabetically first R69 road with nine strict finishes. These roads
were excluded from classifier fitting, not sealed from research. Require both
original R81 winners to finish without rescue after a changed and released
pulse and all Beach starts to stay strict without triggering.

## First alerts versus the original control clock

| Driver | Direction | First alert | Oracle center | Decisions early | Live → warning rescues | Warning finish |
|---|---|---:|---:|---:|---:|---:|
| Sixteen 152 | `china_R01` | 150 | 4,215 | 4,065 | 1 → 0 | 166.656 s |
| Sixteen 153 | `china_R09` | 28 | 3,434 | 3,406 | 1 → 1 | 285.808 s |
| Student 281 | `china_R09` | 38 | 7,199 | 7,161 | 1 → 0 | 275.888 s |
| Student 282 | `china_R09` | 33 | 7,198 | 7,165 | 2 → 2 | 276.256 s |

No first alert landed within eight decisions of its center. In a retrospective
check even the maximum control score inside that window was below 0.5 for
both conversions (0.247 and 0.395). All 13 evaluation pulses changed commands.
The nine Beach alerts came at decisions 88–248. All nine drivers retained
strict finishes, but the no-alert requirement failed. Before crediting the
classifier, test the same starts with each other's opening clocks.

## Did the first alert predict a rescue within 16 decisions?

This is a post hoc check on unmodified Live runs. R83 used 16 decisions
for the intervention. Its 102 positive frames came from six first rescues
at leads of 88–104 decisions. It labeled leads 1–16 negative and omitted
the rescue decision itself.

The 19 Live runs separate by road: [R81](assisted-conversion.md) supplied
ten assisted finishes (six for fitting, four for testing), and all nine
rescue-free controls came from Beach. No direction supplied both outcomes.
Even the negative training frames came from runs that later needed rescue.

For a first alert before command `i`, count a hit if the first rescue tick
falls in `[2i, 2i + 32)`, including command `i`. Both indices start at zero.
Adding 96 to each China oracle center puts the first rescue **4,161, 3,502,
7,257 and 7,261 decisions** after the alert in table order. First alerts
therefore caught **0/4** first rescues.

All **9/9** rescue-free Beach runs raised a false alarm. Counting a natural
finish as ruling out any later rescue gives **0/13** hits per first alert.
If a negative requires 32 observed ticks, let `m` count Beach runs with at
least `2i + 32` Live ticks. The hit fraction is then `0 / (4 + m)`. The alert
range alone cannot determine `m`; a final command can last just one tick.

Even the latest Beach alert (248) needs only 528 ticks from reset to cover
`[496, 528)`. The [same R68 Live controls](steering-retention.md#paired-finish-times)
for Students 281–283 finished in 64.416, 68.208 and 68.560 seconds (4,026,
4,263 and 4,285 ticks). All three qualify. The six PPO durations remain
unverified here, so `3 ≤ m ≤ 9` and the full-window denominator is 7–13.

### What can a rescue-free prefix tell us?

Outside R83, the [width-256 Student 282](width-transfer.md) finished
`mine_R02` with one rescue. Its [unmodified donor](feedback-replication.md)
in [R38](recovery-settling.md) confirmed 16 consecutive progress steps
starting no earlier than decision 416, before that rescue. The first rescue
tick was therefore at least `2 × (416 + 16) = 864`. Starts `i = 0` through
`416` give 417 overlapping negative windows in one race. This bound gives
neither the exact rescue tick nor an R83 prediction for that road.

## Reproduce offline

The six source controls and 13 evaluation pairs matched stock replay over
134,840 decisions. Cost: 125.36 CPU seconds including children (420 s limit),
94.56 s elapsed. Use the private R81/R82 inputs and a prepared workspace.
Summary SHA256: `e2c6d85299bd4126ef15ec63aba3acfa528bbeed412827465c24c3c5fd74897c`.

```bash
just rescue-warning --out runs/rescue-warning-local
just test tests/test_rescue_warning.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
