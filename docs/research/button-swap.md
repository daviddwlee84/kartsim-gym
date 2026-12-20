# What changes when only one resource button comes from another driver?

[Teacher disagreement](teacher-disagreement.md) · [Source controls](teacher-gaps.md) · [Imitation](../learn/imitation.md)

## Live comparison

A mismatch on a saved state is not proof that the button matters to the race.
Use the six successful donor histories from the [same-state audit](teacher-disagreement.md).
Eight 141 drives the five original sources and Sixteen 151 drives `village_R03`.
For each road use three official JS starts (practice kart, reset 999, KartSim
`6c631c8`): unchanged, substitute only booster, substitute only exceed.

At every decision the original policy chooses all five heads from the **current**
observation. The second policy sees that same observation and provides only the
named head. This is a two-model diagnostic with the donor assigned by source,
not a single generalist, a student, or a replay-based controller. The remaining
heads still react to the resulting state; their later values need not equal the
original tape at the same clock index.

Require the unchanged run to reproduce the full archived command sequence,
terminal progress, time, outcome, decisions and rescues. Verify the shared
prefix up to the first actual change and require only the named head to differ
there. Count later substitutions against the original policy's live proposals,
not its archived tape. A complete no-op must reproduce the original run.
Measure rescue increments on each trial. Independently replay every finish on
stock JS with matching actions, progress, outcome and time.

Each head is assessed separately. To preserve coverage it must change at least
one command on **each** of six roads and retain all six strict finishes. Time
is a secondary outcome, not part of that rule. No unseen roads or training.

## Results

**Neither substitution preserved all six finishes.** Every intervention changed
at least one proposal. Both swaps failed only on `village_R03`, the one road
where Sixteen 151 supplied the original driving policy rather than the substitute.
The direction of substitution is therefore confounded with the road.

| Source | Original s | Booster swap s | Exceed swap s | Changed booster / exceed commands |
|---|---:|---:|---:|---:|
| `village_R01` | 137.776 | 138.992 | 139.872 | 2,067 / 1,982 |
| `forest_R02` | 188.464 | 191.264 | 189.520 | 2,588 / 2,898 |
| `village_R04` | 159.264 | 159.760 | 158.240 | 2,203 / 2,487 |
| `desert_R02` | 170.416 | 167.312 | 169.248 | 2,259 / 2,631 |
| `forest_R05` | 191.808 | 195.856 | 197.152 | 2,931 / 2,306 |
| `village_R03` | 122.832 | noProgress | noProgress | 1,650 / 2,111 |

The original controls reproduced 30,332 commands. Booster changed 13,698 of
29,927 live decisions; exceed changed 14,415 of 30,114. All 18 runs recorded
zero rescues, and all 16 finishes replayed. On the sixth road the first changes
were at decisions 4 and 0 respectively. Replacing a head throughout the race
can change the outcome; this does not isolate a single critical button press
or prove the same mechanism explains the [student failures](gap-student.md).

The local run took 108.62 CPU seconds including children. Summary SHA256:
`eaf84cdbdaa6b64e7f815066c9606edf243cb6b96df350b5a0c60dbf2e4f2335`.

## Reproduce offline

Use the input archives from the common-state audit, its exact R27 summary and
plan, and a prepared JS workspace. One Torch thread, one worker, 220 CPU-second
allowance. Choose a fresh directory under `runs/`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_button_swap.py tests/test_teacher_disagreement.py
just button-swap --out runs/button-swap-local
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
