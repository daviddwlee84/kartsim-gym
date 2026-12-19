# Does a teammate's position help a pair of drivers?

[Research log](../index.md) · [Shared policy](pack.md) · [Scoring and ties](duel.md#before-2v2-a-tie-is-a-test-case)

**Pilot, not proof of cooperation.** Two karts sharing a trained policy beat
two frozen expert karts 18–10 from both grids when given a teammate distance
signal. Masking that signal at test time produced a loss and a draw. The
signal was not free of trade-offs: one winning grid had 262 pair-contact ticks.

## What a learner knows

The original nearest-first peer rows have no stable peer IDs. Do not assume
that row 0 is the teammate. Instead the known roster supplies one extra
privileged channel: `(teammate route metres − my route metres) / 30` before
the current action, plus a validity bit. Neither is shown after either learner
retires. This is a simulated radio, not a learned message or an image feature.
Both policies see ordinary peer geometry and use the same adapter shape.
The blind arm always receives zeros in the extra row. Neither arm observes a
future finish, score, opponent policy or teammate action.

Both learners receive the mean of their two signed route rewards (0.05 per
metre) plus one raw unit per newly earned **team** finish point, all divided by
the parent's return standard deviation. Finishing positions earn 10, 8, 6, 4;
DNFs earn zero. Rank points are credited only as finishes occur. A retired
learner contributes no further training rows or progress. The first finisher
therefore cannot directly learn from subsequent rewards earned by its partner.
There is no shared boost gauge, team collision rule, server finish deadline,
centralised critic or bonus for beating a specific rival.

## Paired run

```bash
just team-learning --init "$EXPERT" --out runs/team-learning --seed 11 --rounds 32
```

Use the compact [home expert](driving-panel.md#reproduce-the-state-panel)
(SHA256 `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`)
as the initial frozen network and the deterministic rival for both arms. A
shared residual adapter trains on the two learner slots only. Same initial
seed, 32 rounds × 128 world decisions × 4 optimizer epochs (128 updates),
Adam learning rate 0.0003. Each arm ran 4,096 world steps, **not** 4,096
independent races. The blind arm had 8,179 active learner samples; radio had
8,167. Start with learner seats 0 and 2; after both retire, reset and swap to
1 and 3. Each arm completed one learner pair before resetting into a partial
second race. No checkpoint selection.

Evaluate the final adapters greedily on KartSim `6c631c8`, `village_R01`,
stock kart 0, JS, two laps, contact and slipstream on, catchup off. Grid A
assigns the candidate to slots 0 and 2; grid B uses 1 and 3. The opponent
occupies the remaining seats. Equal points count as a draw, regardless of
which team the server snapshot would label the winner.

| Candidate | Grid | Points, candidate–rival | Candidate finishes (s) | Rival finishes (s) | Pair-contact ticks |
|---|---|---:|---|---|---:|
| Original expert | A | 14–14 | 106.160, 103.104 | 105.216, 103.968 | 130 |
| Original expert | B | 14–14 | 105.216, 103.968 | 106.160, 103.104 | 130 |
| Blind training | A | 18–10 | 103.536, 103.392 | 106.880, 104.464 | 99 |
| Blind training | B | 10–18 | 104.704, 104.992 | 103.744, 103.280 | 134 |
| Radio training, masked test | A | 12–16 | 104.400, 122.864 | 106.880, 104.144 | 283 |
| Radio training, masked test | B | 14–14 | 103.264, 104.896 | 103.824, 104.144 | 147 |
| Radio training, radio test | A | 18–10 | 103.360, 103.200 | 106.880, 104.464 | 98 |
| Radio training, radio test | B | 18–10 | 103.360, 103.328 | 103.600, 103.632 | 262 |

Everyone finished. The two parent rows are the same deterministic four-expert
race with opposite team labels. Contact counts are grid-wide ticks, not distinct
crashes or attribution of blame. At identical states along the radio runs,
masking the signal changed 47/6,450 and 54/6,458 live learner decisions.
This establishes sensitivity to teammate information. It does **not** show that
a kart sacrificed individual pace, helped its partner intentionally, or learned
coordination that survives new opponents or grids. Both grids and the only
rival were seen during training. A single training seed and the combination
of progress and rank rewards do not identify a causal benefit of team reward
alone. The local report and adapter digests are in `summary.json`.

## Paired replications

Repeat the same experiment with `--seed 21` and `--seed 31` and fresh output
directories. All 24 grid evaluations across the three seeds had four finishers;
the original expert matchups are repeated controls, not new independent samples.

| Seed | Blind team points A/B | Radio masked A/B | Radio visible A/B | Visible contact ticks A/B |
|---|---|---|---|---|
| 11 | 18 / 10 | 12 / 14 | 18 / 18 | 98 / 262 |
| 21 | 12 / 10 | 12 / 12 | 14 / 18 | 242 / 189 |
| 31 | 12 / 12 | 14 / 14 | 10 / 14 | 300 / 104 |

The radio policy won three, tied two and lost one. Blind training won one
and lost five. Masking the trained radio policy gave zero wins, three ties and
three losses. But seed 31 lost points with the radio on; contact did not
consistently decrease. One track and a single fixed opposing policy do not
establish complementary roles or strategic cooperation. This proxy shares a
reward and a live gap signal, **not** the upstream team's boost gauge.

## What if the radio carries the wrong value?

`just team-placebo --init "$EXPERT" --studies runs/team-learning runs/team-rep-21 runs/team-rep-31 --out runs/placebo`
reloads each verified gap-only adapter and requires the original times, scores,
contact counts and mask changes to reproduce. Keep the presence bit, but set
the gap to zero or negate it. Across the same six seed–grid combinations,
real gaps gave 3 wins, 2 draws, 1 loss; zero gave 1 win, 2 draws, 3 losses;
inverted gave 2 wins, 2 draws, 2 losses. Even the wrong sign won both grids at
seed 11. This does not demonstrate a stable complementary strategy.

## Shared blue boost: separate environment and new pilot

`kartsim_gym.pack_env.TeamRaceEnv` uses a fixed roster of two teams, one to
four karts each. `teammates` labels the *same sorted rows* as the peer tensor.
Padding and retired peers are never teammates. `team_gauge` is the current
vehicle gauge; `blue_slots` counts converted nitro slots; `blue_locked` is a
slot-lock indicator. The per-team target, fill events and per-car blue-use
counts are diagnostics, not future information supplied to the actor.

The offline JS transport consumes the pinned vehicle's multiplayer charge,
accumulates positive contributions per driver, sends at most once per 100 ms
on the 16 ms tick grid, and distributes targets only to active teammates in
slot order. The accumulator resets at 8,000 units; the upstream vehicle handles
gauge travel, temporary slot locks and blue boost consumption. No network
latency, lobby finish deadline or online server parity is asserted. Individual
step rewards remain progress; the training script adds team credit.

With the home expert driving every seat, both grids finished 4/4. Gauge on:
33 and 31 full team meters, 20/18/22/22 blue activations by seat. Gauge off:
zero fills and activations. In a 2,500-step isolation test, only seat 0 drove.
Seats 0 and 2 shared 12 fills; the other team had none. Reset cleared the
meter. These counts are not the number of distinct real-world races.

```bash
just team-learning --shared-gauge --init "$EXPERT" --out runs/team-gauge-r4-11 --seed 11 --rounds 32
```

The two arms share identical gauge physics and team rewards. The visible arm
adds gap, aligned teammate flags and own gauge, slot count and lock state;
we cannot attribute any effect to one field. Same 4,096 world steps per arm
as the proxy, same opponent. The visible policy **drew 14–14 and lost 12–16**;
the blind arm drew 14–14 and lost 10–18. Masking the visible policy at test
won 18–10 and lost 10–18. All cars finished. The two proxy wins at seed 11
did not transfer to this setting. Do not claim that geometric awareness or
team boost alone taught the agents to cooperate.

### Replication with the gauge enabled

Repeat the shared-gauge command at seeds 21 and 31 with separate output paths.
The same seed–grid combinations are paired, not six independent training runs.

| Evaluation | 11 A/B points | 21 A/B | 31 A/B | W–D–L | Finishers | Contact ticks |
|---|---|---|---|---|---|---|
| Blind training | 14 / 10 | 16 / 14 | 10 / 12 | 1–2–3 | 24/24 | 785 |
| Visible, tested masked | 18 / 10 | 16 / 10 | 14 / 16 | 4–0–2 | 23/24 | 1,161 |
| Visible, tested normally | 14 / 12 | 18 / 16 | 10 / 16 | 3–1–2 | 24/24 | 1,028 |

Scores are for the learner team; finishers include both teams. In masked
seed 31 grid A, one car failed to finish and the score was 14–10. The visible
arm beat blind training on wins, but removing team features after training
produced still more wins and contacts. These grids do not demonstrate that
sharing team information improves cooperation. Next, vary teammates and
opponents separately and isolate the team flags from the gauge channel.

<!-- related-lessons:begin -->
## Related lessons

- [03 · Reward shaping](../learn/rewards.md)
<!-- related-lessons:end -->
