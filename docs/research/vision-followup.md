# Can a camera driver recover consistently?

[Research log](../index.md) · [Original distillation study](distillation.md)

One four-frame camera student reached 3,078 m on its clean run but only 230 m
when forced left. The same student's forced-right run changed no inputs. This
page separates reproducing the result from testing possible explanations.
All of these are development experiments on `village_R01`, not transfer tests.

## Replication protocol

Use the original [matched expansion procedure](distillation.md#matched-data-expansion-dagger-vs-more-teacher-driving)
with study seeds 101, 201 and 301. Each run has two arms from one common parent,
three aggregation rounds, 32,768 new labels per round per arm, and three passes
per round over accumulated data. The three study seeds generate non-overlapping
round seeds (102–104, 202–204, 302–304) for mixture control, teacher sampling
and minibatch order. Keep the demonstration recipe (seeds 71–74), initial training
seed (1), track and evaluation conditions fixed. This varies the expansion
stage, not the full learning pipeline. Check parent hashes within each pair;
report any differences between regenerated initial checkpoints across machines.

```bash
just summarize-dagger runs/study101 runs/study201 runs/study301
```

Each argument is a study output directory containing `summary.json` and its
checkpoints. Use the final round, not the best intermediate round. Prioritise
unassisted finishes and then terminal progress. Report overrides separately by
direction, excluding unchanged inputs from recovery comparisons. A deterministic
replay is a consistency check, not an additional training seed.

### Three paired T4 studies

The four base archive hashes matched across all three Colab runs, but the
regenerated starting students did not. Their clean terminal progress was
85.417, 378.038 and 279.056 m respectively. Both arms **within** each pair
used the same parent, 98,304 additional labels and 10,593 updates. Do not
attribute between-study variation solely to the expansion seed.

Terminal progress in metres, teacher-only student / DAgger student, final round:

| Study | Clean | Left | Right |
|---|---:|---:|---:|
| 101 | 260.138 / 3,078.240 | 281.724 / 230.430 | Excluded: both unchanged |
| 201 | 260.376 / 1,619.758 | 777.552 / 1,533.512 | Excluded: DAgger unchanged |
| 301 | 268.833 / 2,187.213 | 247.551 / 2,964.200 | 270.718 / 180.674 |

DAgger drove farther in all three clean pairs (median 2,187.213 vs 260.376 m)
and two of three left pairs. It lost the only eligible right comparison; even
there, forced steering changed 7/8 DAgger decisions but just 2/8 teacher-only
decisions. All runs ended before the finish. These are encouraging clean
results, not evidence of reliable recovery or transfer to new layouts.

## Failure analysis and bounded assistance

```bash
just diagnose-student --study runs/study101 --teacher best.pt --data runs/demos-v1 --out runs/diagnosis
just assisted-pilot --study runs/study101 --teacher best.pt --data runs/demos-v1 --out runs/assisted
```

Use the exact teacher file from the study. In a diagnostic replay the teacher can
suggest what to do at the student's state without changing the action. A different
suggestion is not proof that the teacher could have recovered. Compare clean and
left-shifted runs before attributing the stall to an input.

In the assisted pilot a separate scheduler can request the privileged teacher's
help after sustained low speed and weak forward progress. It ignores the launch,
limits each burst to 24 decisions, and caps assistance at 96 decisions per episode.
This is a diagnostic intervention, **never an autonomous driving score**. Compare
inputs up to the first effective intervention. A request that produces the same
controls cannot change the physics.

### Seed 101 diagnostic

Six student replays matched the original results. The forced-left DAgger
run contacted a wall at decision 123. During the last 468 decisions the driver
requested forward on 467, never requested drift, and gained only 20.55 m of
route progress. A forward input is not evidence of forward motion. In the
clean run, progress peaked near 3,117 m before ending at 3,078 m. These two
failure modes need not have the same remedy.

| Input | Unassisted end | Assisted end | First intervention (zero-based) | Effective actions / requested |
|---|---:|---:|---:|---:|
| Clean | 3,078.240 m | 1,117.465 m | 600 | 88 / 96 |
| Forced left | 230.430 m | 2,934.912 m | 143 | 86 / 96 |

Both assisted runs consumed four bursts (3.072 s) and neither finished. The
right override changed no inputs and duplicated clean. The entire intervention
schedule helped one trajectory and hurt another. This does not isolate the effect
of the first burst or justify automatic takeover during policy evaluation.

## Choosing recovery labels

The PPO teacher is a specialist trained on `village_R01`. The **teacher-only**
arm is a camera student trained on teacher-driven states, not the PPO teacher.
A fast input replay is not an interactive expert. Assess clean pace, recovery
from student-induced states and what a pixel-only student can infer separately.

The supervised student minimises per-head KL, not simulator reward. In the
last expansion round of seed 101, 23,670 of 32,768 DAgger labels (72.2%) came
from episodes that ultimately ended in `stuck` or `noProgress`. This is not a
count of stalled frames, bad labels or teacher errors. Upweighting entire failed
episodes would also upweight the approach and repetitive late failures.

### Full handoff audit (seed 101)

Replay the final DAgger student on JS with reset seed 999. In the left case,
force left at zero-based decisions 100–107. Verify the unassisted results and
match the pre-action state, image, student proposal and executed prefix. At
the indicated decision, switch permanently to the deterministic state teacher
without a manual reset. Times in the final column include the student prefix.

| Scenario | Decision | Student +100 m | Teacher +100 m | Full race after handoff |
|---|---:|---:|---:|---:|
| Forced left | 143 | Not reached | 2.336 s | 106.144 s |
| Forced left | 300 | Not reached | 2.208 s | 110.320 s |
| Clean | 600 | 11.648 s | 2.336 s | 111.920 s |

At decision 300 the kart was touching a wall with −9.219 km/h forward speed.
The student proposed action 41 and the teacher chose 50, adding drift. The
entire continuation differed, so this does not isolate one keypress as the
cause. These three selected handoffs from two trajectories show that recovery
was possible, not that the student finished or that every teacher label is good.

For a recovery-biased comparison, first replay the same prefix and hand control
to the expert at a fixed decision. Check whether the expert makes sustained
progress and finishes. Separate onset, recovery and failed escape examples;
keep the clean-driving pool and match the total number of labels and updates.
Only use future outcomes for offline selection, never as live model inputs.
Score the student without assistance. Changing the teacher's reward is a separate
experiment and requires training a new teacher.

## Secondary steering panel (seed 101)

```bash
just steering-panel --checkpoint runs/study101/teacher_only-3.pt --out runs/panel-teacher.json
just steering-panel --checkpoint runs/study101/dagger-3.pt --out runs/panel-dagger.json
```

At decisions 32, 64, 100, 160 and 240, force left or right for eight decisions.
Require an identical clean prefix within each policy and record how many actions
actually changed. All windows were reached and completed in this run. Count a
local success if progress gains 100 m within 12 seconds from the pre-intervention
point, or the episode finishes. This is **not** the full-race finish rate.

| Final checkpoint | No-op windows | Local success on changed inputs | Local success on common changed windows |
|---|---:|---:|---:|
| Teacher-only | 3/10 | 3/7 | 3/6 |
| DAgger | 2/10 | 7/8 | 5/6 |

The shared windows were 32 left/right, 64 right, 100 left, 160 right and
240 left. Equal time does not mean the same road position. No run finished.
At 32 left, DAgger passed the local threshold but ended 2,678 m short of
its own clean result. This panel adds context; it does not replace the original
negative result at 100 left or establish reliability across seeds.

## Matched camera ablations

```bash
just paired-camera --data runs/demos-v1 --teacher best.pt --out runs/demos-96-v1
just vision-ablation --data runs/demos-v1 --out runs/low --epochs 1 --seed 1
just vision-ablation --data runs/demos-96-v1 --out runs/high --epochs 1 --seed 1
```

The higher-resolution collector replays the original actions, rather than resizing
images or sampling a new driving trajectory. Require identical pre-action state,
step count and terminal result. Use the same three training races and one held-out
race, the same example order, 64-example batches and 153 updates for a one-epoch
pipeline check. No ranking is inferred from this small run.

- **Camera:** four RGB frames stacked as channels.
- **Camera + speed:** the same images plus only the four signed, normalised
  forward-speed measurements. This is a hybrid, not camera-only driving.
- **Window GRU:** a shared per-frame encoder and a GRU over those four frames.
  Hidden state restarts for each window; it does not have long-term memory.

Do not compare these short runs directly to the larger DAgger study. The inputs,
architecture and optimisation cost differ. Keep all weights and recordings local.

### One-epoch smoke results

All 12,993 pre-action states matched during re-rendering. Each model trained on
9,749 decisions and used the other 3,244 for validation (seed 1, JS race seed
999). The corrected speed head starts from the same projection as camera-only,
with zero extra speed weights; only one signed speed scalar per frame crosses the
hybrid side channel. The speed rows below replace the earlier unmatched pilots.

| Resolution | Model | Clean terminal progress | Left override | Right override |
|---|---|---:|---:|---:|
| 48 × 27 | Camera | 123.080 m | 130.472 m | No change |
| 48 × 27 | Camera + speed | 359.756 m | 1,300.251 m | No change |
| 48 × 27 | Window GRU | 9.955 m | No change | −6.542 m |
| 96 × 54 | Camera | 149.148 m | 154.632 m | No change |
| 96 × 54 | Camera + speed | 149.827 m | 174.712 m | No change |
| 96 × 54 | Window GRU | 9.955 m | No change | −6.542 m |

No run finished. The 1,300 m hybrid run followed an externally forced steering
input. It is neither a clean run nor evidence that the model can reliably rescue
itself. Test multiple training seeds and longer training before drawing any
conclusion about the value of speed or resolution.

<!-- related-lessons:begin -->
## Related lessons

- [01 · The RL loop](../learn/fundamentals.md)
- [04 · Evaluation](../learn/evaluation.md)
- [06 · DAgger](../learn/dagger.md)
- [07 · Camera observations](../learn/vision.md)
- [08 · Temporal memory](../learn/memory.md)
<!-- related-lessons:end -->
