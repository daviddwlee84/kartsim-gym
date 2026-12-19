# From teacher demonstrations to independent driving

[Research log](../index.md) · [Observation modes](../vision.md)

Can a student imitate a PPO driver's five decisions from recent observations,
then drive on its own? This is supervised policy distillation on `village_R01`,
not three independent PPO runs and not a test of unseen tracks.

## Reproduce the pilot

Use a local, trusted copy of the published `village_R01` PPO `best.pt`. Run
`kartsim-gym setup --tracks village_R01` first and use fresh output directories.

```bash
just collect-teacher --teacher best.pt --out runs/demos-v1 --train-races 3 --seed 71
just distill --data runs/demos-v1 --teacher best.pt --out runs/distill-v1 \
    --history 4 --epochs 8 --batch-size 64 --seed 1
```

Keep recordings and model files local. The collection directory contains one
`.npz` per episode and `dataset.json` with hashes and split assignments. The
training directory contains three `.pt` files and `summary.json`.

## Protocol

- The JS physics process produces the current camera frame and the corresponding
  82 floats **before** applying the next action. `TeacherCameraEnv` exposes the
  state only through an explicit collector method; it is not in pixel inputs or
  `info`. Each decision is 32 ms. A terminal observation has no next action label.
- Collect one greedy run and two sampled runs for training. Hold out the entire
  fourth, sampled run. Sampling changes the path, not the target: all labels are
  teacher logits at the states actually visited. Separate episodes can share
  identical states at the official start.
- Use the latest four observations, repeating the first at each episode boundary.
  State uses a small MLP with training-only normalisation. Both image models use
  the same CNN architecture on 48 × 48 sensor diagrams or 48 × 27 synthetic
  perspective images. The sensor image is reconstructed from current rays only.
- Match the five categorical heads by minimising mean KL(teacher || student).
  All three models see the same shuffled examples and number of updates; model
  sizes and computation costs differ. Use the final checkpoint, not a best epoch.
- Offline agreement compares greedy choices to greedy teacher choices, **not**
  to the sampled demonstration actions. All five must agree for an exact match.
- Reload each student separately for each official JS race. Drive greedily from
  the student's own observations without the teacher channel. Compare an
  uninterrupted race with steering forced left or right on decisions 100–107
  (zero-based, 3.2 s after reset, lasting 256 ms). All other heads remain live.
  `forced` and `changed` distinguish scheduled overrides from effective input
  changes. These three scenarios are diagnostics, not independent trials.

## Results: one training seed, one track

Teacher: published `village_R01` PPO weights (local minimal checkpoint SHA256
`222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`).
Simulator pin `6c631c8ca1c8ad5986823602b1b5da181052a9e4`. The three training
races (seeds 71–73) contained 9,749 decisions; validation (seed 74) had 3,244.
The training runs finished in 102.640, 104.688 and 104.592 s; validation in
103.792 s. Repeat the second command with `--history 1` and a new `--out`
for the single-frame comparison. Each student had 1,224 Adam updates at 0.001.
Evaluation used seed 999. No additional PPO updates or manual rescues.

Times below are finishes. Metres are progress at termination, **not** elapsed
time or peak progress. Agreement is on the held-out demonstration only.

| Model | History | All heads agree | Steering agrees | Clean | Left | Right |
|---|---:|---:|---:|---:|---:|---:|
| PPO teacher | 1 | — | — | 102.640 s | 103.408 s | 103.744 s |
| State | 1 | 34.9% | 70.5% | 2,327 m | 4,112 m | 2,327 m |
| State | 4 | 33.7% | 69.1% | **187.472 s** | 2,995 m | 2,892 m |
| Sensor RGB | 1 | 11.5% | 51.8% | 774 m | 1,245 m | 817 m |
| Sensor RGB | 4 | 12.4% | 53.9% | 972 m | 320 m | 335 m |
| Camera RGB | 1 | 15.8% | 56.5% | 266 m | 398 m | 274 m |
| Camera RGB | 4 | 15.9% | 54.9% | 151 m | 179 m | No change¹ |

¹ The model already chose right throughout the intervention window. Its
trajectory was identical to the clean run, so this is not a recovery trial.

Choosing the training majority for each head yields 98.4% accelerator agreement
but only 6.8% exact agreement and 37.1% steering agreement. Even the ranking
by exact agreement is misleading: the four-frame camera model matched more
teacher choices than the four-frame sensor model, yet drove less far. In the
state pair, the model with *lower* offline agreement was the only student to
finish a clean race.

This is not evidence that temporal context is generally good or bad. Increasing
history also changes input width and parameter count. One layout, one validation
race and one training seed do not estimate reliability.

## Matched data expansion: DAgger vs more teacher driving

Starting from the same four-frame camera student, compare adding teacher-driven
states to adding states that the student actually visits. The privileged PPO
teacher labels **every** pre-action frame in both arms. The difference is who
chooses the action that leads to the next frame. Use the same base collection
as above; the experiment never trains on the held-out fourth race.

```bash
just dagger-study --data runs/demos-v1 --teacher best.pt \
    --work runs/dagger-data --out runs/dagger --device cuda \
    --budget 32768 --epochs 3 --seed 101
```

Use separate, fresh paths. `--work` holds private camera data; `--out` contains
checkpoints and `summary.json`. `--device cuda` requires a GPU, with no fallback;
the default CPU mode is useful for smoke tests. By default the initial student is
trained once with eight epochs and seed 1. `--initial` can instead supply a known
four-frame camera checkpoint trained on the same base split.

| Round | New labels per arm | Teacher-only control | DAgger teacher control probability |
|---|---:|---:|---:|
| 1 | 32,768 | 100% | 75% |
| 2 | 32,768 | 100% | 50% |
| 3 | 32,768 | 100% | 25% |

The teacher samples its actions; the student uses greedy actions. In DAgger,
independently select the driver at each decision. Keep the student's frame
history current even while the teacher drives; reset history at episode
boundaries. Stop collection at the exact label count. A partial episode is a
`budget_cut`, not a failure or a finish. Neither the number of races nor the
visited state distribution is fixed. A teacher label is not a guarantee that a
state is recoverable.

Each round starts from that arm's previous weights, resets Adam (0.0003) and
trains for three passes over all data accumulated in that arm, with matched
shuffle seeds and batch size 64. Use the **last round** for the primary comparison,
not whichever checkpoint happened to drive furthest. Evaluate the clean official
start and the two steering interventions above with teacher access disabled.
Record actual control counts, update counts, terminal progress, outcome and
validation metrics. Disregard overrides that did not change the student's actions.

A 256-label-per-round local smoke test verified equal counts and 157, 161 and
165 updates per arm at one epoch. Student-controlled steps were 61, 124 and 201.
These are pipeline checks, not evidence of a driving improvement.

### T4 results: longer clean run, no demonstrated recovery gain

One paired run on Colab (Tesla T4, PyTorch 2.14.1+cu130) used the command above
without `--initial`. Both arms started from the same newly trained student
(`d03a6fa42b203882b1931a70e6436958fee234467947be0acbcae21a9865b1a2`). It
reached 85.417 m on the clean start, not the earlier CPU pilot's 150.604 m.
Use the shared T4 initialisation as the baseline for this comparison.

| Round | Training rows per arm | Updates per arm | Student-controlled DAgger steps | Clean progress: teacher-only / DAgger | Left override: teacher-only / DAgger |
|---|---:|---:|---:|---:|---:|
| 1 | 42,517 | 1,995 | 8,154 | 96.322 / 254.682 m | 95.975 / 380.656 m |
| 2 | 75,285 | 3,531 | 16,455 | 786.099 / 245.036 m | 240.645 / 245.110 m |
| 3 | 108,053 | 5,067 | 24,566 | 260.138 / 3,078.240 m | 281.724 / 230.430 m |

Metrics are cumulative training rows, updates within each round, and terminal
progress on independent student runs. No student finished. In the final pair,
all eight left overrides changed the selected action for both students. Neither
right override changed any action, so neither is a recovery trial. Local reruns
of the downloaded final checkpoints reproduced both clean and left results,
including episode lengths and outcomes. Replaying the same checkpoints does
not establish that retraining on another seed would give the same result.

The teacher-only student was better at matching the held-out teacher race:
25.0% vs 17.6% exact agreement and 63.0% vs 57.6% steering agreement. That
ranking did not predict clean progress. DAgger lost the clean comparison in
round 2 and lost the effective perturbation comparison in round 3. Repeating
paired training seeds and varying the intervention timing should precede any
claim of a general improvement. For future steering tests, report actual input
changes and avoid counting a no-op as successful recovery.

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
- [06 · DAgger](../learn/dagger.md)
<!-- related-lessons:end -->
