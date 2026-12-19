# From time trials to racing

[Research log](../index.md) · [Milestone tests](../roadmap.md#next) · [Available models](records.md)

Suppose a driver beats the home expert in a two-car race. Did it learn to pass,
or did the starting slot put it into a slipstream? We first change one condition
at a time. Only then do we ask whether training made a difference.

**First observations.** Across five familiar test layouts and three stock karts,
the eight-track checkpoint finished 9/15 clean starts and 17/30 steering trials;
the specialist finished 5/15 and 9/30. But the local +100 m result was nearly
tied (25 vs 24 among 29 jointly effective trials). On the specialist's home
track both finished all eight two-car settings, and the specialist won all eight.
A driver can cover more roads without being faster at home or better at every
recovery. These are frozen historical models, not the equal-budget arms below.

## Which comparisons answer which questions?

| Question | Hold fixed | Change | Evidence needed |
|---|---|---|---|
| Can it handle a different kart? | Frozen weights, layout and start | Stock kart | [Paired finishes and failures](driving-panel.md), not just the quickest kart |
| Can it recover? | Policy, kart and prefix | A specified input window | Changed inputs, local progress **and** whole-race outcome |
| Does training diversity help? | Starting weights, optimizer recipe and decisions | One vs eight tracks | Paired development scores and home pace |
| Does the camera suffice? | Teacher, examples, order and updates | Student input and encoder | Closed-loop official finishes, not agreement on recorded frames |
| Can it race in traffic? | Same two policies and grid | Contact and slipstream | [Shared-world counterfactuals](duel.md) and slot swaps |
| Does it know when to pass? | Opponent pool and rules | Visible vs masked rival features | Better held-out outcomes without relying on crashes |

## A development comparison, not a transfer test

The initial policy is the [home PPO expert](records.md). The one-track arm
keeps practising `village_R01`. The other divides its updates equally among
that track, `village_R03`, `forest_R02`, `desert_R01`, `village_R04`,
`forest_R04`, `desert_R02` and `forest_R05`. Both use the native engine,
`race` stages, learning rate 0.0001, 8 workers × 20 environments × 256 steps ×
64 rounds = **2,621,440 decisions per arm**. Use the final weights, not the
checkpoint with the best home time. Pair seeds 1, 2 and 3, starting with 1.

```bash
just compare-tracks --study expert --init init.pt --out runs/expert-1 --rounds 64 --seed 1 --threads 2
```

For seed 1, both arms used the [compact home checkpoint](driving-panel.md#reproduce-the-state-panel),
not a home-time-selected checkpoint from another study. Each final file matched
its `lineage.json` SHA256 (prefixes `1cfdfb031049` and `5399cfbea757`). The
single arm spent 2,621,440 decisions at home; eight spent 327,680 on each
track. Neither had a scratch warm-up. The evaluation uses 17 official home
races (one deterministic, 16 sampled) and nine races on each of the four
benchmark development layouts (one deterministic, eight sampled).

### Seed 1: final checkpoints

| Arm | Home finishes | Home deterministic | R01 reverse | R12 | China R07 | WKC R04 | Development finishes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial expert | 17/17 | 102.640 s | 0/9 | 0/9 | 1/9 | 4/9 | 5/36 |
| One track | 17/17 | 104.448 s | 0/9 | 0/9 | 0/9 | 7/9 | 7/36 |
| Eight tracks | 17/17 | 107.648 s | 0/9 | 0/9 | 3/9 | 9/9 | 12/36 |

The eight-track arm added five development finishes relative to one track,
all on two layouts, at a 3.200 s home cost. Neither continuation beat the
initial home time. These 159 evaluations share **one** training seed. This is
not evidence on sealed families or a reason to replace the home expert.
The Colab CPU job took 1,272 s including setup, training, evaluation and transfer.

A secondary `just cross-kart --checkpoint last.pt --out runs/kart-check`
per arm (use distinct output folders) reproduced the native home time on JS
and verified each practice-kart replay. On karts 0 / 1398 / 83 the single arm
finished in 104.448 / 102.704 / 139.520 s and eight in 107.648 / 102.176 /
142.000 s. The ranking reverses on 1398. These are single deterministic races,
not an effect of training on multiple karts: both arms trained on kart 0 only.

This changes how much of a fixed budget goes to the home track. It does not
estimate how long a new specialist takes to learn. For that we need independent
[layout families](families.md), fresh parents and the [transfer protocol](transfer.md).
Do not spend a sealed layout on a debugging run.

### Paired replications on the same four development layouts

Repeat the same budget with seeds 2 and 3. The single and eight-track home
finish counts stayed at 17/17 per checkpoint. Across the three seeds the
single arm finished 7, 8 and 7 development races out of 36; eight finished
12, 10 and 10. That is 22/108 vs 32/108, with paired home-time costs of
3.200, 1.264 and 1.344 s. Neither arm ever finished R01 reverse or R12.
The two extra pairs took 1,959.5 s together on Colab including evaluation.
These are three paired training seeds, not 108 independent replications.

## Matched students

Use the [same pre-action data](distillation.md) for state, sensor RGB and
camera RGB. Train on demonstrations 71–73, reserve 74, use four observations,
eight epochs and batches of 64. Pair training seeds 2–4. Run on JS, kart 0,
from the official start. Camera plus speed is a **hybrid**, not a camera-only
entry. The state PPO is the teacher reference, not a matched student.

```bash
just collect-teacher --teacher init.pt --out runs/demos
just distill --data runs/demos --teacher init.pt --out runs/paired-2 --seed 2
```

### Seed 2: matched observations

On a high-memory Colab CPU, all six fits used 9,749 training rows, 3,244
validation rows and 1,224 updates each. JS seed 999, two laps, 48 × 27 camera,
steering forced on decisions `[100,108)` only in the last two columns.
Entries are terminal metres unless marked as a finish. Every non-finish was
`noProgress`. The teacher is shown for reference, not as another student.

| Input | Clean | Left | Right |
|---|---:|---:|---:|
| PPO teacher | 102.640 s finish | 103.408 s finish | 103.744 s finish |
| State | 4,082.255 | 2,321.327 | 163.920 s finish |
| Sensor RGB | 176.783 | 176.783 (no-op) | 183.489 |
| Camera RGB | 100.821 | 247.415 | 100.821 |
| Camera + speed | 909.149 | 535.461 | 963.344 |
| Camera + window GRU | 71.768 | 71.884 | 72.040 |

The separate `just vision-ablation --data runs/demos --out runs/variants-2 --seed 2`
camera control reproduced all three camera outcomes. It is the sixth fit, not
an independent replication. Speed helped on these three trajectories but did
not produce a finish. The state student's right intervention changed all eight
commands. Neither that finish nor a no-op establishes autonomous recovery.

Both scripts read the same `dataset.json` (SHA256
`3714d0b74a110de1649230fc4a092e5ae643a0edf42f9ce018480e8b18f63231`),
using the compact [teacher](driving-panel.md#reproduce-the-state-panel) on
KartSim `6c631c8`. All four episode lengths, seeds and times matched the prior
pilot but all four archive digests differed. Archive equality is not established;
do not attribute between-study differences solely to the training seed. The
remote job took 458.6 seconds including transfer. Seeds 3–4 remain separate
replications, not results in this table.

A separate Colab recollection with `just collect-teacher` compared SHA256 of
array dtype, shape and C-order bytes with the original local pilot. All four
states, camera streams and action sequences matched their counterparts; none
of the four logits arrays matched bit for bit. We did not measure the size or
cause of the differences. None of the recollected archives matched the seed-2
archives either, so these array comparisons do **not** identify what differed
inside the seed-2 files. Future collections log `array_sha256` for each field.

### Seeds 3 and 4: same data, different outcomes

Both training seeds used the same four freshly collected episodes. All four
per-array digests (state, RGB, logits and actions) matched the fingerprint
recollection on every race. Both scripts read the same dataset manifest
`e4adcf10c2bf5e9e1edfde1602584c475e02c86f2d3915ac2917cfa492b42127`.
Repeat the seed-2 commands with `--seed 3` or `--seed 4` and distinct output
folders. The combined Colab CPU job took 1,143.2 s including collection and
transfer. All final files matched the logged digests; each fit took 1,224
updates. Entries below are terminal metres unless marked as finishes.

| Seed / input | Clean | Left | Right |
|---|---:|---:|---:|
| 3 state | 401.582 | 4,112.148 | 195.120 s finish |
| 3 sensor RGB | 477.321 | 981.998 | 1,751.601 |
| 3 camera | 139.186 | 181.275 | 139.186 (no-op) |
| 3 camera + speed | 107.544 | 99.732 | 107.544 (no-op) |
| 3 window GRU | 104.741 | 105.251 | 104.674 |
| 4 state | 6,037.432 | 3,487.903 | 197.584 s finish |
| 4 sensor RGB | 849.591 | 320.789 | 817.955 |
| 4 camera | 80.767 | 80.767 (no-op) | 83.411 |
| 4 camera + speed | 371.785 | 238.291 | 277.868 |
| 4 window GRU | 274.250 | 328.753 | 275.125 |

The duplicate camera control reproduced all outcomes. Speed helped seed 4 but
hurt seed 3 on clean starts. Both right-turn state finishes changed all eight
commands. Neither is a clean finish; the later [block-mixed study](camera-finish.md#independent-finish-verification) reached M1 separately.

### Steering-weight experiment design

A second question is whether weighting steering more heavily helps the
[block-mixed camera policy](camera-finish.md). Compare weights 1 and 3 from
the same study-101 parent with starting seeds 1001, 1101 and 1201. Each seed
starts three consecutive rounds: 64, 96 and 128 student decisions between
teacher blocks, 24,576 additional labels and 1,152 updates per arm. Teacher
control is for collection only. Score the final network. Rerun any independent
finish before crediting M1. Replication from one parent says nothing about
variation between parents.

## What changes next?

Choose a disturbance for training on development results only. Freeze new
windows and evaluation seeds before fitting. A robustness improvement must
raise disturbed completion without lowering clean completion. Report the
pace cost on common finishes. Treat a failure to reach a window as a race
outcome, not as a successful recovery.

A fixed driver has no opponent input. To test tactics we need synchronous
observations of relative position and velocity, a visibility mask and a
frozen opponent pool. To test cooperation we also need validated team rules
for ranks, non-finishes, ties and shared boost. Compare teammate-aware vs
teammate-blind drivers with swapped partners and slots. These are proposed
tests, not results from the time-trial policies.

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
