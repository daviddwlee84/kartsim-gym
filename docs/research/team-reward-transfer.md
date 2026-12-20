# Do team rank rewards transfer to different opponents?

[Short reward pilot](team-reward-pilot.md) · [Original rival panel](team-transfer.md) · [PPO](../learn/ppo.md)

## Change only the opposition

Keep all six frozen R46 adapters, trained against the Home Expert with
seeds 11, 21 and 31. Both teammates share one adapter and keep their
teammate and shared boost inputs. **Progress** used mean team progress in
training. **Points** also received the team's rank point increments. Each
fit saw only two rank events, both on grid A. No training or model selection
occurs in this study.

Replace the two opposing Experts with two copies of the Single continuation
or two copies of the Eight continuation. These are the existing R2 rivals,
not the later scratch drivers. Neither participated in R46 training, but
both were evaluated previously. They are related policies on a familiar
road, not independent unseen layouts.

Use JS `6c631c8`, `village_R01`, kart 0, seed 999, shared gauge, collisions
and slipstream on, catchup off. Grid A puts the learners in slots 0 and 2;
B uses 1 and 3. Each rival and grid gets three paired seeds. Check the R46
training and actor hashes, first rank-credit histories and the 12 earlier
shared-partner Points scores. Replay all 24 races in a fresh worker and
compare commands, packet digests, final times, scores and counters.

## Decision rule

Use the same rank score and guardrails as the pilot. In each of the four
rival–grid combinations separately, require more learner points, no extra
field contact ticks or DNFs and no decline in strict finishes for either
side. Strict means finishing without rescue. Pooled gains do not replace a
failed comparison. A higher score alone does not identify cooperation.

## Results

**Only one of four combinations passed.** Against Single, adding rank
credit lost six learner points on each grid and increased field contact
on both. Against Eight the learners already occupied the top two places
in every Progress race on A. There was no room to beat the maximum of 18
points per race. On B the four-point improvement came entirely from seed 31.

Each row covers three paired training seeds. Contact counts are pair-contact
ticks across the field, not separate crashes or an attribution of blame.

| Rival | Grid | Learner points, Progress → Points | Field contacts, Progress → Points | Higher / tied / lower score | Passed |
|---|---|---:|---:|---:|---|
| Single | A | 44 → 38 | 340 → 591 | 1 / 0 / 2 | No |
| Single | B | 44 → 38 | 537 → 656 | 1 / 0 / 2 | No |
| Eight | A | 54 → 54 | 441 → 395 | 0 / 3 / 0 | No |
| Eight | B | 44 → 48 | 636 → 599 | 1 / 2 / 0 | Yes |

All 96 starts in 24 shared races finished without rescue, so neither side
benefited from a rival DNF. The passing B result still hides an important
trade-off: seed 31 earned 14 → 18 points but contact ticks rose 178 → 203.
Seed 21 supplied the largest contact reduction (212 → 145) without a score
gain. **No individual pair gained points without adding contact ticks.**
The same held for the two Single score gains. Keep the original grid-level
decision rule; the seed-level check is descriptive.

This short training recipe did not reliably improve team scoring across
opponents. It does not isolate the effect of a longer training budget or
show that the drivers learned to cooperate. A future test should require
rank events on both training grids and report how often the same pair
improves both outcomes.

All 12 historical Points controls matched. All 24 command grids replayed
exactly, covering 80,270 world decisions. The run used 93.08 CPU seconds
including children. Local summary SHA256:
`3e98f7e10feb61ac3c69238bd20e39678634df724be60f54bbc2bd8749c97cea`.

## Reproduce offline

Requires the prepared Home workspace and local archives from the pilot,
R43 gap control and the original rival panel, including trusted actor files.
Use a new directory, one Torch thread and one JS worker at a time. Limit:
320 CPU seconds including children.

```bash
just team-reward-transfer --out runs/team-reward-transfer-local
just test tests/test_team_reward_transfer.py tests/test_team_reward_pilot.py
```

<!-- related-lessons:begin -->
## Related lessons

- [02 · PPO and GAE](../learn/ppo.md)
<!-- related-lessons:end -->
