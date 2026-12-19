# Which driver should I use?

**There is no single model that covers every road, kart, observation and race mode.**
One frozen network can already handle one to eight cars on the home track.
That is a different result from finishing an unfamiliar road, driving from
pixels, or cooperating with a teammate.

[Research log](index.md) · [Roadmap](roadmap.md) · [Checkpoints and recordings](research/records.md) · [Learning map](learn/index.md)

**Reading the IDs:** [Track and kart names by region](names.md) · IDs, not translated labels, identify each experiment.

## Start with a task

| I want to… | Start here | What the evidence actually covers |
|---|---|---|
| Run a fast driver now | [Public state PPO expert](research/records.md) | 102.640 s on `village_R01`. The only public model in this guide. |
| Drive a new road without practice | [Eight-track state PPO](research/novel-roads.md) | First visits: [0/3](research/road-scout.md), then 2/6 on other runnable roads. Not a sealed test. |
| Drive with pixels alone | [Four-frame camera CNN](research/camera-finish.md#independent-finish-verification) | 198.432 s on the home track, 0/4 development roads, 0/9 effective steering disturbances. |
| Race with a variable grid | [Shared PPO adapter](research/grid-sweep.md) | The same weights finished 36 seat starts in eight races. Solo 103.696 s. More contact than the original expert on the eight-car grid. |
| Coordinate a pair | [Team PPO](research/team-learning.md) and [central critic](research/team-mappo.md) | Shared blue boost works offline. Masking team features sometimes wins more. Cooperation remains an open question. |
| Compare record inputs | [TAS search](learn/search.md) | A 101.968 s practice-kart tape, **not a policy**. It cannot react to a new obstacle. |

## How the models are related

| Training lineage | Input at decision time | How weights change |
|---|---|---|
| State expert → eight-track generalist | 82 numbers including car dynamics, future gates, road sensors and finish context | [PPO](learn/ppo.md) optimises reward. SB3 and our single-file trainer are implementations of PPO, not two different algorithms. |
| State teacher → student → block-mixed student | State, sensor diagram or camera; only the last branch qualifies as camera-only | [Distillation](learn/imitation.md) matches teacher probabilities. [DAgger](learn/dagger.md) changes where labels are collected. It is not reward-driven PPO for the student. |
| Frozen solo backbone → traffic adapter | 82 numbers + seven relative peer rows + seven validity bits | [Shared independent PPO](research/pack.md) batches live seats; a [set encoder](research/set-opponents.md) changes how peers are represented, not the objective. |
| Frozen backbone → team adapters | Local car, peers, team signals and gauge; the exact fields depend on the experiment | Local critic vs [MAPPO-style training](research/team-mappo.md). The central critic sees extra state only while training. |

The arrows describe separate training runs, not a chain of components all
executing together. A checkpoint, an observation interface, an optimizer and
a competition rule are four different choices. [Reward changes](research/robust-training.md),
[model width](research/ppo-scaling.md), [memory probes](research/vehicle-memory.md)
and [delay compensation](learn/delay.md) are controlled comparisons, not four
additional general-purpose drivers.

## Would one image-based driver be easier to generalise?

A fixed image size can show a busy grid or an empty road without changing the
input shape. It does **not** guarantee the same information or the same goal.

| Signal | Structured input today | Synthetic camera today | A future gameplay capture |
|---|---|---|---|
| Road and forks | Local rays and upcoming gates | Visible collision surfaces | Visible road, possible signs or minimap |
| Rival behind the camera | Up to seven relative peer rows in `PackEnv` | No rival rendering | Only if visible in a mirror, minimap or other indicator |
| Team identity and blue boost | Explicit `TeamRaceEnv` fields | No HUD or teams | Potentially visible through colours, tags and gauges |
| Hidden motion or delayed input | Speeds and previous applied command; no queue by default | Infer from short visual history | Still needs temporal evidence; a gauge cannot expose every pending input |
| Objective | Selected by the experiment | Solo only | The same scene could call for winning individually or helping a teammate |

The current [synthetic camera](vision.md) is not gameplay footage. A [video overlay](research/records.md#overlay-the-same-run-on-your-own-gameplay-capture)
is added **after** driving. Feeding its action labels back to a student would leak
the answer. Sensor RGB is a drawing of privileged rays, not a camera.

**Recommended next comparison, not a result:** hold the simulator, starts,
training budget and held-out roads fixed. Compare road-only pixels, pixels
with rendered peers and an authentic pre-action HUD, and a hybrid with an
explicit mode flag. Test HUD scale, palette and occlusion changes separately.
Use masked structured observations as a control. Start with one shared driver
and an explicit objective, not a separate checkpoint for every grid size.

## What would convince us?

- **Coverage:** [difficulty-aware grouped validation](research/difficulty.md) for model selection, then a [sealed road inventory](research/coverage-registry.md). No driver changes between test roads.
- **Robustness:** report clean and [disturbed finishes](research/driving-panel.md) separately, including every failure and no-op.
- **Racecraft:** swap starting slots, opponents and partners. Compare masks, contact and both teams' finishes, not a single win.
- **Cost:** compare [training wall time and simulated driving time](research/training-clock.md) before scaling a recipe to many folds.

<!-- related-lessons:begin -->
## Related lessons

- [07 · Camera observations](learn/vision.md)
<!-- related-lessons:end -->
