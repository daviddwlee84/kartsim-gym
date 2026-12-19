# Can going backwards be the faster way forward?

[Research log](../index.md) · [Feedback or replay?](../learn/search.md) · [Reward design](../learn/rewards.md)

A kart can move backwards relative to its nose while advancing along the course.
This is not the same as selecting a reversed layout such as `village_R01_rvs`.
A third case, backing up against the route, can trigger the simulator's reverse guard.

## Two prompts, not two ground truths

- The explainer [How does AI learn moves that humans cannot do?](https://www.youtube.com/watch?v=cnv8AXkaDlU)
  discusses execution precision (04:45), scoring (06:45) and practice volume
  (09:35). Test these separately: perturb the same action trace, alter one reward
  term, or scale the decision budget. A highlight alone identifies none of them.
- The [Forest Zigzag run](https://www.youtube.com/watch?v=0pcIyb45VTU) has a
  paper-box question in its opening Chinese subtitles and the down key lights
  up during high-speed sections. A key overlay is an input, not a measurement
  of signed velocity. The exact item, build and game physics were not verified.
  The title's time is not a reference time for the different course below.

## Matched launch probe

On the pinned JS simulator (`6c631c8ca1c8`), use `village_R01`, section 0,
seed 1, a standing practice start, no steering, no drift and no boost. Pair
normal heading plus forward throttle with a 180-degree practice heading plus
reverse. The heading changes, not the route or scoring. These are fixed inputs,
not an AI demonstration. Report route progress and signed body-forward speed.

| Catalog ID | Stock kart | Forward: m / km/h | Tail first: m / km/h |
|---|---|---:|---:|
| 0 | Practice | 57.28 / +151.29 | 39.74 / −118.26 |
| 795 | Mystery vehicle | 57.08 / +150.50 | 163.33 / −400.17 |
| 55795 | Mystery vehicle (TW) | 57.08 / +150.50 | 163.33 / −400.17 |
| 51167 | 紙箱 X (TW) | 57.08 / +150.50 | 163.33 / −400.17 |
| 51458 | 反轉紙箱 X (TW) | 191.45 / +416.53 | 40.67 / −120.65 |

The table uses decision 75 (2.4 s), a common **post-hoc** window before any
wall contact in the paired drives. At 3.2 s, `51167` advanced 254.06 m tail first
versus 93.23 m nose first. `51458` had already hit a wall going forward by then.
The third control (normal orientation, reverse throttle) sent `51167` against
the route and stopped with `stuck` after 1.216 s. A negative longitudinal speed
is neither necessary nor sufficient for a wrong-way penalty. These are short
acceleration measurements, not maximum speeds, race times or a replication of
the video. The two region entries for one vehicle are not independent samples.

## Training is not evaluation

```bash
just reverse-probe --prepare --out runs/direction.json
uv run --extra torch kartsim-gym train-ppo --kart 51167 --reverse-start \
    --track village_R01 --config-overrides official 0 --chain base --engine js \
    --num-workers 1 --envs-per-worker 16 --rollout 128 --epochs 2 --threads 1 \
    --rounds 16 --minibatch 1024 --eval-every 16 --seed 7 --out runs/reverse-practice
uv run --extra torch kartsim-gym evaluate --kart 51167 \
    --checkpoint runs/reverse-practice/last.pt --sampled 0
```

`--prepare` may fetch additional packs; otherwise the probe requires local
profiles and refuses substitutes. Use catalog IDs, not regional raw IDs. Use a
fresh output path. `--reverse-start` changes practice orientation; it favours
reverse in the initial throttle logits and warm-up only for a fresh policy. It
does not rewrite loaded weights. Start with `base`: a flying launch follows
the reversed heading, which can initially move the kart against the course.
Official starts and evaluation never grant a free turn. `evaluate` still uses
the practice kart if `--kart` is omitted.

**Negative control:** the 32,768-decision pilot above ended its official test at
−41.95 m (`stuck`). The driver did not learn a successful launch. A future
curriculum should compare learning to turn around from the grid, entering a
corner tail first, and returning to forward driving. Measure turnaround cost,
time to 100 m, wall contact and complete races from the original grid. The
40 m reverse guard tracks course distance, not the sign of vehicle speed.

## Does the driver adapt to a change of kart?

Using the published single-track state PPO, first record a practice-kart race.
Replay the exact decisions on two different stock karts and compare with a
fresh closed-loop run of the same policy. JS, `village_R01`, official start,
seed 999, one deterministic case per condition. No fine-tuning.

| Kart | Feedback time | Fixed tape | First changed policy input | First tape progress gap > 1 m |
|---|---:|---|---:|---:|
| 0 | 102.640 s | Exact finish, 3,208 decisions | — | — |
| 1398 | 101.328 s | `noProgress` after 14.432 s | 1.184 s | 5.216 s |
| 83 | 139.824 s | `noProgress` after 15.104 s | 0.288 s | 0.320 s |

Input time is the start of a decision. The route gap uses post-step progress;
failed tape durations are elapsed decisions, **not** finish times. Vehicle
changes affect more than launch acceleration. This is a feedback control, not
an isolated engine-upgrade experiment or evidence of universal transfer.

```bash
just reverse-probe --prepare --karts 0 1398 83 --out runs/profile-check.json
just cross-kart --checkpoint best.pt --out runs/cross-kart
```

**Next experiment.** Keep track, speed grade, tick duration, physics revision,
kart and build in the task identity. Vary launch timing, then a single build
parameter, before mixing conditions. Compare the open-loop divergence time,
closed-loop finish rate, and adaptation cost. Upstream supports builds but this
pilot uses **stock karts only**. Its [AI leaderboard rules](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/FINGERING_STANDARD.md)
ignore custom builds. Do not transfer a modified-kart time to the stock board.

<!-- related-lessons:begin -->
## Related lessons

- [03 · Reward shaping](../learn/rewards.md)
- [11 · Transfer](../learn/transfer.md)
- [12 · TAS and search](../learn/search.md)
<!-- related-lessons:end -->
