# Does paying for team points improve a pair of drivers?

[PPO](../learn/ppo.md) · [Shared blue boost](team-learning.md) · [Teammate gap](team-gap-control.md)

## Change the training reward, not the observation

The [short central-critic pilot](team-mappo.md) never reached a training
finish. A finish reward cannot affect a learner that never receives it.
Here two teammates share an adapter on a frozen Home Expert. Both see the
same peer features, teammate flags, route gap and shared boost state. Both
opponents are frozen copies of that same Expert.

- **Progress** pays each active learner the team mean of the two individual
  progress rewards. Retired slots receive nothing.
- **Points** adds the change in the team's rank score, not its cumulative
  score. The four finish positions earn 10, 8, 6 and 4 points; DNFs earn zero.
  Divide both rewards by the same parent return scale.

Use the R4 setup: `village_R01`, JS `6c631c8`, practice karts, shared gauge,
collisions and slipstream enabled, catchup off. For each seed (11, 21, 31),
start both arms with the same initialization and train for 32 rounds × 128
world decisions, four full-batch PPO updates per round, Adam at 0.0003.
Grid A puts the learners in slots 0 and 2, B in 1 and 3. Alternate on reset.
The decision budget is fixed, not the number of active samples after retirement.

Require actual rank events in both arms and identical commands and observation
packets through the first such event. Check the reset grid sequence. The
Points arm must reproduce the original R4 adapter tensors. Freeze all six
adapters before evaluation, check the historical Points scores and replay all
four-seat command grids with a fresh worker. Use greedy decisions, reset 999.

Within **each** grid, Points must beat Progress in aggregate learner points
without adding field contact ticks or DNFs or reducing strict finishes for
either side. A strict finish needs zero rescue. Keep ties as draws. This is
a local pilot against the training rival, not the cross-opponent test. No
result here identifies following, passing or cooperation by itself.

## Training exposure

All six fits reached two rank events on grid A and reset onto B. Both arms
matched through the first event in every seed. The subsequent event counts,
steps and active sample totals also agreed. The Progress arm records the
same events but excludes them from its reward. The first event arrived in
round 26 or 27 of 32, leaving just six or seven update rounds **including**
the first affected round. There were 128 optimizer updates per fit.

| Seed | First event: step, points | Second event: step, points | Active samples per arm |
|---|---|---|---:|
| 11 | 3,357, +6 | 3,919, +4 | 7,630 |
| 21 | 3,218, +10 | 3,247, +4 | 8,163 |
| 31 | 3,265, +8 | 3,316, +6 | 8,141 |

## Results

**Neither grid passed.** Points raised the combined learner score from 82
to 86 but cost 293 additional pair-contact ticks. Each mode finished all
24 starts without rescue. Contact ticks cover all four drivers and are not
a count of distinct incidents or an attribution of fault.

| Seed | Grid | Learner score, Progress → Points | Contact ticks, Progress → Points |
|---|---|---:|---:|
| 11 | A | 18 → 14 | 107 → 188 |
| 21 | A | 14 → 18 | 85 → 123 |
| 31 | A | 12 → 10 | 143 → 186 |
| 11 | B | 10 → 12 | 120 → 200 |
| 21 | B | 12 → 16 | 150 → 121 |
| 31 | B | 16 → 16 | 130 → 210 |

On A, the learner score fell 44 → 42 and contacts rose 335 → 497. On B,
the score rose 38 → 44 but contacts also increased 400 → 531. Only seed 21
on B scored more with fewer contacts. On that grid one learner tied its
own time at 104.128 s and the other slowed from 104.720 to 104.832 s:
their higher score depended on how the other cars finished.

The Points adapters reproduced the original tensors and all six historical
scores. All 12 evaluation command grids replayed exactly. Do not promote
this reward based on the pooled score. The two training finishes per fit
leave the effect of repeated credit on both starting grids unresolved.
This pilot used 78.70 CPU seconds including children. Local summary SHA256:
`c8fd70a5f45cc2895a4542d82ea22bb27f2ddd9f2ea9448919f19af6551b39a2`.

## Reproduce offline

Requires the prepared Home workspace, original Expert, the R4 radio adapters
and the R43 team-gap reference. One Torch thread, one JS worker at a time,
360 CPU seconds including children. Use a new output directory.

```bash
just team-reward-pilot --out runs/team-reward-pilot-local
just test tests/test_team_reward_pilot.py tests/test_team_learning.py
```

<!-- related-lessons:begin -->
## Related lessons

- [02 · PPO and GAE](../learn/ppo.md)
<!-- related-lessons:end -->
