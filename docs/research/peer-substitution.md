# Does seeing the rival help after an Expert approach?

[Training the adapters](challenge-training.md) · [Frozen opportunities](pass-geometry.md) · [Pass definition](racecraft-probe.md)

**No clean conversion advantage.** Both observation modes scored 0/66, and
visible incurred more contact ticks in both slots. The Expert reproduced 9/22
clean passes on these same approaches. Stop before testing independent rivals.

## Matched substitution

Use **all 22** qualifying prefixes from the frozen R22 geometry panel, not just
its nine successes. They are training-only histories on Village R01 against
Single 141. Keep the two practice karts, JS `PackEnv`, collisions and slipstream
on, reset 999 and KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`.
No evaluation opponents, new searches, training updates or tuning.

1. Check the panel, original summary, track, checkpoints and training lineage
   by hash. Freeze the cases, adapters and gate in `plan.json` before driving.
2. Regenerate each delayed Expert race live through `cut + 96`. Check the full
   two-seat action tape and both packet digests. Reproduce the original natural
   score and the matched neutral Expert yield, including contacts and status.
   Write `controls.json` before running substitutions. A mismatch aborts.
3. Keep only commands before the cut and packets through the cut. For each
   R17 challenge-trained **visible** adapter (Eight 142 base, seeds 161–163),
   reset separately for each arm and replay both seats, checking every packet.
   Starting at the cut, use the same greedy model twice: normal input versus
   a zero peer mask, which hides both peer features and presence. Single 141
   reacts live. No separately trained blind model or Expert tail is used.
4. Keep `pass_forks.score`: 96 moving post-action frames, proximity within 2
   route and 8 physical metres at least once, a lead of at least 5 route metres
   throughout the final 16 frames and no new contact ticks. Count all new pair
   contact ticks, including on interrupted branches. An interruption means a
   rescue or less than 0.32 route metres of progress by either kart on a step.
   Keep interrupted negatives in the denominator; reject incomplete horizons.

**Gate:** pool the three paired seeds within each slot. Visible must produce
strictly more clean passes than masked with no more contact ticks in **each**
slot. Fewer interruptions cannot substitute for a clean pass.

## Results

All 22 controls matched: Expert 5/12 and 4/10 in slots 0 and 1, respectively;
yield 0/12 and 0/10. All 132 adapter branches ran 96 steps. Each pair of
numbers below is **visible / masked**.

| Slot | Seed | Pairs | Clean passes | Contact ticks | Interrupted |
|---|---|---:|---:|---:|---:|
| 0 | 161 | 12 | 0 / 0 | 43 / 30 | 10 / 11 |
| 0 | 162 | 12 | 0 / 0 | 21 / 4 | 10 / 9 |
| 0 | 163 | 12 | 0 / 0 | 31 / 31 | 9 / 9 |
| 0 | All | 36 | 0 / 0 | 95 / 65 | 29 / 29 |
| 1 | 161 | 10 | 0 / 0 | 2 / 3 | 6 / 10 |
| 1 | 162 | 10 | 0 / 0 | 7 / 3 | 10 / 10 |
| 1 | 163 | 10 | 0 / 0 | 3 / 2 | 10 / 10 |
| 1 | All | 30 | 0 / 0 | 12 / 8 | 26 / 30 |

Slot 1 seed 161 accounts for the four fewer visible interruptions there, but
none of those four uninterrupted branches converted. Across both slots visible
incurred 107 contact ticks versus 73 masked. Ticks are not distinct collisions.

These are 22 deterministic histories reused across three checkpoints, not 66
independent approaches. Expert proves some cuts are convertible, not that an
Eight 142 adapter would naturally reach those states. The takeover changes
the driver as well as its training distribution. This comparison isolates
masking **within** a checkpoint, not the effect of training with peers or the
cause of the interruptions. It says nothing about full-race wins or transfer.

## Reproduce and verify

Use the original local R22 artifacts (including the timed summary), R17
`runs/r17-challenge-a/out/study` visible checkpoints, `runs/r17-challenge-a-send`
exports and the [R22 Expert and prepared workspace](pass-geometry.md#reproduce).
The script pins the R17 training plan and three checkpoint digests. A new
R22 run may have a different summary digest even if its panel is identical.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export KARTSIM_GYM_MLFLOW=0 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
just test -p no:cacheprovider tests/test_peer_substitution.py tests/test_pass_geometry.py
/usr/bin/time -p just peer-substitution --out runs/peer-substitution
```

Use a fresh output directory. Verify the plan hash in `controls.json`, its
hash in `summary.json` and all 22 prefix IDs crossed with the three seeds.
The measured controls SHA256 was
`8c0975c51d2600492569036a81ab2107fdb020acfea1c8699f85a14a642fbe85`.
Six targeted tests passed. One JS worker and one inference thread used **28.60
CPU seconds** including launch (25.99 user + 2.61 system), 101.47 seconds
elapsed, for 95,472 simulator decisions including prefix replays. Budget:
170 CPU seconds, capped at 75 per process with setup and launcher headroom.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
