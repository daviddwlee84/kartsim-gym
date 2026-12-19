# How long did the driver practise?

[Research log](../index.md) · [PPO](../learn/ppo.md) · [Scaling](ppo-scaling.md) · [Shared racing](pack.md)

**A five-minute job can contain a day of driving.** In the eight-track
seed-1 run, PPO spent 304.233 wall seconds collecting and learning from
2,621,440 decisions. That is 23.30 nominal hours summed across 160 independent
slots, but only 524.288 seconds per slot. No one car drove for 23 hours.

## Read a completed PPO run

```bash
just training-clock --report runs/expert-1/eight/summary.json --target-decisions 10000000
# Same answer from the full run record:
just training-clock --report runs/expert-1/eight/manifest.json
```

The tool reads the single-driver PPO trainer's existing counters, without a
checkpoint or Torch. It neither trains nor reads a remote account. Use a
constant action repeat; a summary alone cannot reveal mixed repeats that
happen to have an integer average. For a manifest the tool also checks the
recorded training repeats. Do not feed a benchmark, camera or pack report
to this reader.

## Four clocks, one example

- **Trainer wall time** is `totals.wall_clock_s`. It includes local trainer
  setup, rollout, learning, periodic timed evaluations and checkpoint work.
  `minutes` starts later; it is not the same timer. Neither isolates the time
  spent on gradient updates. The enclosing job can take substantially longer.
- **Nominal driving time** is `totals.physics_ticks × 0.016 s`, stored as
  `totals.simulated_s`. One decision normally requests two physics ticks,
  or 32 ms. A terminal decision can end after just one tick. Throughput counts
  requested ticks, not exact elapsed race clocks. Use the simulator clock for
  a finish time, not the number of decisions multiplied by 32 ms.
- **Training exposure** uses `decisions` in the summary, excluding warm-up.
  `totals.decisions` includes it. Their difference is warm-up, not evaluation.
  In the scaling runs: 131,072 learning decisions (4,194.304 s) plus 9,600
  warm-up decisions (307.200 s) give 4,501.504 s, about 1.25 h. Periodic
  evaluations are counted separately in `totals.eval_decisions`; do not add
  them to the learning budget. Updating for four epochs reuses samples; it does
  not quadruple driving time.
- **Parallelism**: divide nominal time by the fixed number of independent
  PPO environments for the mean per-slot clock. A shared multi-car world is
  different: 4,096 world steps at repeat 2 represent 131.072 nominal seconds
  of one race stream, regardless of whether two or eight seats are occupied.
  Report active seat decisions separately, excluding retired cars.

Episode count alone is insufficient: short stalls, full races and mid-track
starts have unequal lengths. Exact episode-clock exposure needs all actual tick
counts, including partial final decisions and unfinished rollouts. Do not
multiply episode count by a reference lap time.

## Measured on Colab CPU

All rows use native physics at pin `6c631c8` and repeat 2. The first three
are the [width study](ppo-scaling.md), seed 41, 64 slots. The others are the
[one- vs eight-track study](round-two.md), 160 slots and no warm-up. These are
individual trainer calls, not the cost of obtaining the parent. The speedup
column includes warm-up in the simulated numerator; the training rate does not.

| Run | Wall s | Nominal total h | Aggregate × real time | Training decisions / wall s |
|---|---:|---:|---:|---:|
| Width 256, baseline | 38.781 | 1.250 | 116.07 | 3,380 |
| Width 512 | 39.914 | 1.250 | 112.78 | 3,284 |
| Width 1024 | 92.377 | 1.250 | 48.73 | 1,419 |
| Single, seed 1 | 317.359 | 23.302 | 264.33 | 8,260 |
| Eight, seed 1 | 304.233 | 23.302 | 275.73 | 8,617 |
| Single, seed 2 | 295.259 | 23.302 | 284.11 | 8,878 |
| Eight, seed 2 | 300.327 | 23.302 | 279.32 | 8,729 |
| Single, seed 3 | 275.070 | 23.302 | 304.96 | 9,530 |
| Eight, seed 3 | 291.372 | 23.302 | 287.90 | 8,997 |

Each pair of summary and manifest files gave identical clock reports. Cold
starts and different worker layouts matter: do not attribute every wall-time
difference to width or track diversity.

## Estimate a budget without promising a finish

The optional target is a **total number of learning decisions**, not additional
steps after resume. Round up to whole PPO rounds and scale measured wall time
by `target_rounds / measured_rounds`. At 40,960 decisions per round, a request
for 10 million becomes 245 rounds (10,035,200 decisions). Using the three
eight-track measurements gives **18.59–19.41 minutes** of trainer time, not a
confidence interval. This assumes unchanged hardware, policy size, engine,
worker layout, curriculum and evaluation frequency. One-time costs such as
warm-up are amortised at the observed rate; short pilots can mislead. A time
budget predicts neither convergence nor the number of finishes.

For the seed-1 pair the trainers totalled 621.592 s; the measured job including
transfer, setup and separate benchmark evaluation took 1,272.0 s. At a rate of
0.26 compute units/hour that job window costs about 0.092 units, excluding VM
creation, idle and teardown outside the timer. Use the actual per-VM rate and
assigned duration for a budget; a concurrent account-wide rate is not the rate
of each job. The six-arm scaling job took 593.3 s end to end inside its wrapper.

<!-- related-lessons:begin -->
## Related lessons

- [02 · PPO and GAE](../learn/ppo.md)
<!-- related-lessons:end -->
