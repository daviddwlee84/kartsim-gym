# Does a central critic help a pair of drivers?

[Research log](../index.md) · [Shared blue boost](team-learning.md) · [PPO](../learn/ppo.md)

**No win advantage in this short pilot.** The central critic produced two
draws against a frozen expert pair. The local critic produced one win and one
loss. Both arms finished all eight seat starts, counting rivals. These are
two grids per arm and one training seed, not eight independent trials.

## What the critic knows

This is a [MAPPO](https://arxiv.org/abs/2103.01955)-style centralised training,
decentralised execution comparison. Both learners share a residual actor on
top of the frozen 82-feature home expert. Each chooses from its own observation:
local state, relative peers, masks, teammate gap, sorted teammate flags, team
gauge, converted slots and lock state. Both arms have a separate residual value
network with the same initialization and parameter count. The central critic
also gets all four cars' normalized state, activity and membership in the
learner team. Retired state rows are zeroed. The local critic sees zeros in
those 336 columns. No future information is included.

Only the actor adapter is exported and reloaded for evaluation. The global
columns are absent from the actor forward pass. Tests vary an unobserved
rival feature and check that it can change the central value without changing
action logits. They also check zero actor gradient with respect to global
columns and no critic-only loss gradient into actor parameters. The critic
still influences learning through the estimated advantages, as intended.

## Matched experiment

`village_R01`, two laps, practice kart, offline JS `TeamRaceEnv`, shared boost,
collisions and slipstream enabled. Simulator `6c631c8`. Parent and both frozen
greedy rivals: [compact home expert](driving-panel.md#reproduce-the-state-panel),
SHA256 `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`.
No holdout claim. Training seed 11, Adam at 0.0003, 16 × 128 world decisions,
four full-batch updates per round, per-seat GAE. Each arm received exactly
4,096 active learner samples and 64 optimizer updates. Reward is the team mean
of both cars' progress rewards plus one unit per newly earned learner rank
point, divided by the parent return scale. **Neither learner finished during
training**: zero rank points were awarded, and the training budget covered only
the first grid's opening 65.536 simulated seconds. Only the shared progress
term was exercised. This does not test full-race credit assignment.

Evaluate both frozen adapters from fresh starts with seed 999. Grid A learns
from slots 0/2, grid B swaps them to 1/3. Times are seconds in learner slot
order. Pair contacts count ticks, not distinct collisions.

| Critic | Grid | Learner–rival score | Learner times | Pair-contact ticks |
|---|---|---|---|---:|
| Local | A | 12–16 | 104.784, 105.824 | 97 |
| Local | B | 18–10 | 103.408, 103.360 | 152 |
| Central | A | 14–14 | 102.976, 103.536 | 132 |
| Central | B | 14–14 | 103.456, 105.888 | 136 |

Contact totals were 249 local and 268 central. Both central ties are draws,
not snapshot wins. The controller still faced the same rivals as during
training. These results do not establish learned cooperation, superior defense
or adaptation to unfamiliar teammates.

```bash
just team-mappo --init "$EXPERT" --out runs/team-mappo/seed-11 --seed 11 --rounds 16
just test tests/test_team_mappo.py
```

Use a prepared home workspace and trusted checkpoint. The output folder must
be new. `summary.json` records actor hashes, active samples, training finishes,
losses, grid positions, full finish times, contact ticks and blue boost counts.


## Follow-up with actual finishes during training

Repeat the same seed-11 comparison with `--rounds 32` and a fresh directory:
4,096 world decisions and 128 updates per arm. Both arms now saw two learner
finishes and thus rank credit. Active samples were 8,150 local vs 8,147 central.

| Critic | Grid A | Grid B | Finishers across both grids | Contact ticks A/B |
|---|---|---|---:|---|
| Local | 18–10 | 16–8 | 7/8 | 177 / 138 |
| Central | 18–10 | 14–14 | 8/8 | 159 / 191 |

The local arm's grid-B victory includes a rival DNF. The longer pilot still
does not show a win advantage from centralisation. One training seed and two
grids do not distinguish intentional cooperation from incidental interaction.

<!-- related-lessons:begin -->
## Related lessons

- [02 · PPO and GAE](../learn/ppo.md)
<!-- related-lessons:end -->
