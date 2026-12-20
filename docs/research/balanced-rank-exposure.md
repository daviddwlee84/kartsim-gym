# What happens when both grids reach rank events?

[Short training pilot](team-reward-pilot.md) · [Frozen opponent panel](team-reward-transfer.md) · [PPO](../learn/ppo.md)

The short pilot reached rank events on grid A only. Reaching the start of
B did not mean that either learner finished there. The longer comparison
checks that distinction explicitly. Doubling the training budget also
changes the number of updates and states visited, so this is not an isolated
estimate of the effect of grid B.

## Matched training

Keep the same Home Expert base and training rivals, actor inputs, shared
blue gauge, collisions, slipstream and reset rule. Use JS `6c631c8`,
`village_R01`, kart 0, catchup off, seeds 11, 21 and 31. The two teammates
share one adapter. **Progress** uses mean team progress; **Points** also
adds the team's rank point increments. Both arms log actual rank changes,
including those omitted from the Progress reward.

Train continuously for 64 rounds of 128 world decisions with four updates
per round (8,192 decisions and 256 updates per fit). At round 32 compare
all adapter tensors with the corresponding frozen R46 model. Continue with
the same Adam optimizer and environment. Check the paired command and packet
history through the first rank event and the order of training grids. A
positive score increment must reach an active learner on **each** grid in
every fit. Missing exposure or unmatched reset order blocks evaluation;
it is not a loss on the racing task.

## Decision rule

Freeze the six models before evaluating. Repeat the R47 panel with Single
and Eight as separate rival teams, learner slots A (0, 2) and B (1, 3),
reset 999. Check every command grid and packet digest on replay. Require
more learner points, no extra field contact ticks or DNFs, and no decrease
in either team's zero-rescue finishes for each of the four combinations.

Also require **one seed in that same combination** to gain points without
adding contact ticks or losing a finish or strict finish on either side.
Otherwise one seed could provide the extra score and another the contact
reduction. This adds a check beyond R47; apply it retrospectively to the
short run too. A score gain alone is not evidence of intentional cooperation.

## Training: all six fits reached both grids

Each adapter reproduced its R46 tensors at round 32. Every run followed
A → B → A and recorded two positive point increments on A and two on B.
The Progress arm observed but did not receive the point bonus. Each pair
matched commands and packets through the first event. The reset sequence
matched, not necessarily the timing of each reset.

| Seed | A event steps, both arms | B steps, Progress | B steps, Points | Active samples, Progress / Points |
|---|---|---|---|---:|
| 11 | 3,357; 3,919 | 7,181; 7,238 | 7,135; 7,145 | 15,765 / 15,812 |
| 21 | 3,218; 3,247 | 6,475; 6,605 | 6,472; 6,517 | 16,225 / 16,310 |
| 31 | 3,265; 3,316 | 6,526; 6,544 | 6,657; 6,918 | 16,315 / 16,072 |

## Evaluation: no grid passed

**The extra training exposed both grids to rank events but did not make
rank credit a reliable improvement.** Compared with Progress, Points scored
higher in two seed pairs, lower in seven and the same in three. Learner
points summed to 190 → 180. Field contact ticks increased 2,055 → 2,348.
They count touching pairs over time, not distinct crashes or driver fault.

| Rival | Grid | Learner points, Progress → Points | Contact ticks, Progress → Points | Qualifying individual seeds |
|---|---|---:|---:|---|
| Single | A | 48 → 44 | 519 → 621 | None |
| Single | B | 36 → 36 | 582 → 475 | 21 |
| Eight | A | 52 → 48 | 506 → 644 | None |
| Eight | B | 54 → 52 | 448 → 608 | None |

Only Single B, seed 21, improved learner points (10 → 14) without more
contact (231 → 142) or lost finishes. The other two seeds each lost two
points, leaving that grid tied. On Single A, seed 11 gained four points but
added 48 contact ticks. A rival timed out in the **Progress** race on Single
A, seed 31. All 48 learner starts and 47/48 rival starts finished without
rescue. The timeout remains in the score and denominator.

The short R47 panel passed one of four aggregate comparisons, but none
when the same-seed condition is also applied. The longer run passed zero
under either rule. This tests one weight and four point events per fit,
not all possible team rewards. Do not promote the bonus or infer deliberate
cooperation from one favourable seed.

All 24 evaluation races replayed exactly, covering 86,690 world decisions.
Training and evaluation used 149.12 CPU seconds including child processes.
Local summary SHA256:
`6f29280c9df28f4cd364c24a0aa50483ede36a24e62698bfc274557bc96b1144`.

## Reproduce offline

Use the private R46 checkpoints, R47 summary and original team archives,
prepared Home workspace and trusted rival checkpoints. One Torch thread,
one JS worker at a time. The CPU cap is 420 seconds including children.
Use a fresh output directory.

```bash
just balanced-rank-exposure --out runs/balanced-rank-exposure-local
just test tests/test_balanced_rank_exposure.py tests/test_team_reward_transfer.py
```

<!-- related-lessons:begin -->
## Related lessons

- [02 · PPO and GAE](../learn/ppo.md)
<!-- related-lessons:end -->
