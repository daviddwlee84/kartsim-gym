# Can eight karts learn from one race?

[Research log](../index.md) · [Milestones](../roadmap.md#next) · [Frozen duels](duel.md)

**One network can control eight karts and learn from all active seats.** That
is not eight independent experiments. A collision changes both drivers' data.
We tested a shared policy in one simulated world, not eight solo vector slots.

## What the driver sees

The original 82 numbers are 33 car features (including prior actions and
wall contact), 25 gate features, 22 ray and drop features, and two finish
features. They include neither a kart ID, a track ID nor rival states. Motion
can give clues to the kart, but it is not an explicit vehicle specification.

`PackEnv` keeps these 82 values separate. For each active driver it exposes
seven nearest-first rows of eight values: 3D relative position and velocity
in the ego frame plus two heading components. Seven mask bits distinguish
valid rows from padding. This is privileged geometry, **not** camera sensing.
The adapter sees 145 inputs; the activity flag controls sampling, not steering.
A blind control hides the rows and their masks. The same five action heads
are used everywhere.

## Shared learning

Every decision, batch the live seats, sample one command per seat, then step
the world once. The original PPO stays frozen. A small shared network adds
corrections to its action logits and value estimate, starting with a zero
output layer. Compute advantages separately along each seat's time axis;
retired seats stop contributing and timeouts bootstrap once. Only then pool
valid rows for PPO updates. This is parameter-sharing independent PPO, not a
centralised team critic. Each driver gets 0.05 times its own signed route
delta. No rank reward, team reward or solo wall penalties are implied.

The local JS probe uses KartSim `6c631c8`, `village_R01`, kart 0, two laps,
32 ms per decision, catchup off and neutral contact balance. Distances are
world-route deltas (~6,910 m here), not the solo RL progress clock (~7,421 m).
A frozen [home expert](driving-panel.md#reproduce-the-state-panel) in all
seats finished 8/8 without contact or slipstream (102.640–104.448 s), then
8/8 with both on (102.528–106.992 s; 261 pair-contact ticks, 67 draft bursts,
zero rescues). These are two grids, not sixteen independent seeds.

## Can I watch all eight drivers together?

The [eight-seat grid](grid-sweep.md) is a real shared simulation on Village
Highway (`village_R01`). Cars start in different positions, react to their
own observations and can affect one another through contact and slipstream.
They can share weights without sharing actions. This is distinct from overlaying
independent time trials with `render --versus`.

KartSim's local training panel has an eight-kart viewer and can combine KSV
files. Combining solo KSVs does not reconstruct a policy's reactions to other
cars. The gym's grid evaluation records results, not a ready-to-watch 3D
recording of that shared world. A future local replay bridge should capture
all eight drivers on one clock and check their finish order, times, contact and
draft counters against the source race before adding camera switching or an
input HUD. This is a proposal, not an available export command.

## Does a rival observation change the action?

The first smoke used seed 1 and two 128-decision rounds: 2,048 active samples,
eight optimizer steps, 85 pair-contact ticks. Against the frozen eight-track
driver, the trained model won from both grid positions, but so did the
unchanged expert. During the two visible runs, masking peers on exactly the
same states changed 27/6,497 greedy choices. That shows sensitivity, not skill.

For a harder development comparison we switched to the **home expert as the
frozen rival**. Both training arms used seed 11, eight seats, 32 rounds × 128
world steps and four epochs per round. Before evaluation freeze the final
checkpoint, swap starting positions and run with and without peer observations.
No timing or outcome below is a leaderboard result.

| Driver against frozen expert | Driver time, slot 0 | Driver time, slot 1 | Wins | Pair-contact ticks by grid |
|---|---:|---:|---:|---:|
| Original expert | 103.456 s | 103.632 s | 1/2 | 106, 106 |
| Blind throughout training and evaluation | 103.232 s | 108.272 s | 0/2 | 41, 101 |
| Trained with peers, masked at evaluation | 104.768 s | 103.952 s | 0/2 | 43, 97 |
| Trained with peers, visible at evaluation | 102.672 s | 103.056 s | 1/2 | 78, 89 |

The visible and blind arms had 32,417 and 32,264 active decisions respectively
because seat retirements differed. Both had eight training finishes and 128
updates. In visible evaluation, masking changed 56/6,425 choices. The blind
control was identical under both mask settings. Both drivers finished every
pair. Rival times also change: slot 0 lost despite a 102.672 s finish because
the rival finished in 102.512 s. Visibility did not beat the original expert
on wins. One seed, two grids and a familiar opponent cannot establish learned
passing, blocking, following or coordination.

```bash
just pack-ppo --init "$EXPERT" --out runs/pack-visible --racers 8 --rounds 32 --rollout 128 --seed 11
just pack-ppo --init "$EXPERT" --out runs/pack-blind --racers 8 --rounds 32 --rollout 128 --seed 11 --blind
just pack-eval --init "$EXPERT" --checkpoint runs/pack-visible/last.pt --rival "$EXPERT" --out runs/grid-visible
just pack-eval --init "$EXPERT" --checkpoint runs/pack-blind/last.pt --rival "$EXPERT" --out runs/grid-blind
```

**Post-hoc racecraft diagnostics.** On a second pass all six parent/masked/visible
outcomes, contact counts and mask comparisons reproduced. Track order using the
same world-route coordinate for both active cars, not each car's progress from
its own grid position. Require a 5 m advantage for 16 consecutive decisions
(512 ms) to establish a lead. Count a reversal only when the other driver meets
the same threshold. Across the two grids the visible driver gained/lost the
lead 3/4 times and triggered 17 draft bursts, masked 2/4 and 7, parent 4/4 and
14. A burst is a physical event, not proof the driver intended to draft. Gains
can also come from a rival slowing or crashing.

## Counterexample: two more opponents

Repeat `just pack-eval` with each of the [seed-1 final policies](round-two.md#seed-1-final-checkpoints)
as `--rival` and the same seed-11 visible adapter. Neither rival was used to
train the adapter. These are still familiar roads and related PPO lineages.

| Rival | Original wins | Masked wins | Visible wins |
|---|---:|---:|---:|
| One-track continuation | 1/2 | 2/2 | 1/2 |
| Eight-track continuation | 2/2 | 2/2 | 2/2 |

Both cars finished all 12 races. The mask improved the win count against the
one-track continuation, reversing the comparison against the original expert.
Thus there is no consistent advantage across opponents. Next, train against
an explicit opponent pool, hold out other rivals and score trailing time and
contact separately. The
[team rules](duel.md#before-2v2-a-tie-is-a-test-case) need their own checks.

## Team scoring without cooperation

`just team-probe --expert "$EXPERT" --generalist "$GENERALIST" --out runs/team-r3`
runs two four-car grids with the frozen original solo policies, then scores all
six assignments of two first-team slots. These are **two physical races**, not
12. With experts in slots 0 and 2 the four slot times were 103.040, 110.464,
102.880 and 121.984 s (162 contact ticks). With experts in slots 1 and 3 they
were 112.192, 103.440, 111.072 and 103.504 s (221). All finished. The experts
took first and second for 18–10 in both grids. Pairing first with fourth gave
14–14, including when the team labels were reversed. This offline rescoring
treats slot order as loaded order, assigns zero points to DNFs, and reports a
draw separately from the upstream snapshot winner. It has no team gauge, no
team-aware decisions and no server finish deadline. This is a control for
future cooperation, not a team-trained policy.

## Train against frozen opponents

```bash
just pack-ppo --init "$EXPERT" --racers 4 --rounds 32 --rollout 128 --seed 21 --opponents "$SINGLE" "$EIGHT" --out runs/frozen-visible
```

Repeat with `--blind` in a different directory. Use the two seed-1 continuations
above as the frozen pair. Their seats move from 0/1 to 1/2 on the next grid.
Only the two learners contribute to the loss. Reset training when both learners
retire. Visible and blind arms saw 8,162 and 8,185 active learner decisions;
each trained for 128 updates. Evaluate with `just pack-eval` against the
original expert and historical generalist separately in both positions.
These were not the two training rivals, but were used in earlier diagnostics.

| Driver | vs expert | vs generalist | Rival DNFs | Total contact ticks |
|---|---:|---:|---:|---:|
| Parent | 1/2 | 2/2 | 0 | 254 |
| Blind training | 1/2 | 2/2 | 0 | 239 |
| Visible training, masked | 2/2 | 2/2 | 1 | 237 |
| Visible training, visible | 2/2 | 2/2 | 0 | 189 |

All learner runs finished. The visible policy won all four without a rival
DNF, but masking tied the win count. These four grid conditions do not
isolate an advantage in wins from actually seeing opponents. A win due to a
rival DNF must stay visible in the report. Do not pool this seed with the
eight-seat experiment; grid size and opponents changed together.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
