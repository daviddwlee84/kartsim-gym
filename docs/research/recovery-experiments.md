# What helps a driver recover?

[Research log](../index.md) · [Camera diagnostics](vision-followup.md) · [Distillation](distillation.md)

These are small development experiments on `village_R01`. Their purpose is to
find failure modes worth testing at scale, not to rank policies across layouts.
The state teacher, the camera student trained on expert trajectories, and the
same student's assisted rollouts are different drivers. Only unassisted student
runs count toward the camera-only two-lap objective.

## P0: Is the teacher's advice useful?

1. **Teacher audit:** replay a failing camera policy to the same pre-action state.
   Compare continuing with the student to handing control to the privileged PPO
   expert. Report gains relative to the handoff point. Keep cases where the
   student could recover anyway, and count harms as well as saves. Several
   handoffs from the same race are correlated, not separate training seeds.
2. **Verified recovery:** use different steering interventions to collect training
   examples. Compare sampling the same pool uniformly with giving extra weight
   to recovery windows where the teacher actually restored progress. Verify the
   recovery using future outcomes *offline*; the deployed student cannot see them.
3. **Past controls:** keep the image and speed inputs fixed and add previous
   executed controls. At time `t` the newest admissible action is `t-1`, including
   any forced input. The model must not see the action label it is predicting.

## P1: What should the model remember or practise?

A persistent recurrent policy carries its hidden state between decisions, across
training chunks with detached gradients, and resets it between races. Evaluating
the same weights with memory cleared tests dependence on history. It does not
by itself prove an advantage over a separately tuned feedforward model.

A recovery-focused state PPO changes the practice start distribution. Compare
against both the starting teacher and an equal-budget continuation with ordinary
starts. A static mid-track start is a diagnostic, not equivalent to a crash. A
policy that improves local restarts but loses official-start reliability is not
an unconditional replacement for the teacher.

## P2: What should the driver optimise?

The first reward comparison changes the cost of contact and the cost of speed lost on impact. A separate
experiment changes the terminal penalty for `stuck` or `noProgress` and tests a
one-time bonus after a sustained stall. These are training-only interventions,
not changes to the benchmark. Check whether each event occurred before attributing
a difference to its reward. The PPO callback runs before reward normalisation;
`next_obs` may already be a new episode, so terminal data must come from the
ending transition. Simulator episode returns still describe unmodified rewards.

In multi-teacher distillation the specialist and existing multi-track policy
label the same observation. Blend probabilities **within each action head**, not
raw logits or sampled choices. Compare against a specialist-only student under
the same budget. This tests label mixing on a familiar track, not transfer or a
newly trained recovery expert.

## Pilot results

**Handoffs.** Study seeds 101 and 201, one clean and one left-perturbed final
student trajectory each, reset seed 999. All four controls matched their saved
results. Handoffs matched the preceding controls and states. The endpoint was
100 m of progress or a finish within 12 s. No manual reset was applied; simulator
auto-rescue remained enabled. Late handoffs were selected retrospectively, 32
decisions before termination. The stall clock was **not** restarted. Three of the
four late interventions had only 1.024 s before `noProgress` ended the episode.

| Handoff | Student success | Teacher success | Additional saves | Harms |
|---|---:|---:|---:|---:|
| First contact | 2/4 | 4/4 | 2 | 0 |
| 16 decisions later | 2/4 | 4/4 | 2 | 0 |
| Late stall | 0/4 | 1/4 | 1 | 0 |

These are 12 overlapping windows from four trajectories, **not** 12 independent
races. Five additional local successes do not imply five complete races. Keep
these audit interventions out of the collection set.

**First verified pilot.** One update round from the final seed-101 camera student,
seed 501, 128 Adam updates of 32 examples at 0.0001. Half the minibatch was
identical clean data. The remainder sampled from 193 student and 135 expert
targets, at uniform or fourfold expert weight. Left interventions at 80 and 120
both passed teacher verification but the student also advanced 100 m unaided;
the right interventions were no-ops. Upweighting these *already recoverable*
examples reached 2,922 m clean vs 2,856 m uniform, but only 248 m vs 3,181 m
on forced left. Neither finished. This does not test genuine saves.

**Camera pilots.** Terminal progress in metres, final weights only. A dash
means a no-op. Even when both interventions changed inputs, the number of
changes may differ. No camera student in this table finished.

| Comparison | Variant | Clean | Left | Right |
|---|---|---:|---:|---:|
| Input history | Speed | 764 | 222 | 1,510 |
| Input history | Speed + 4 past actions | 291 | — | 2,409 |
| Memory | Reset every decision | 351 | 329 | 585 |
| Memory | Carry hidden state | 163 | 135 | 909 |
| Teachers | Specialist only | 1,473 | 216 | 282 |
| Teachers | 50:50 mixture | 1,473 | 2,958 | 2,328 |

- Input history: seed 1, 306 updates per arm on 9,749 labels. The frozen
  four-frame student gained validation agreement (17.66% to 23.58%) with past
  controls, but not clean driving progress. Validation actions came from the
  demonstrations; rollout history came from the student and any overrides.
- Memory: seed 1, 416 updates, same weights for the two inference modes.
  With the last 96 frames held fixed, removing earlier context changed 12/32
  sampled greedy actions. This shows memory use, not a consistent benefit.
- Teachers: one epoch, seed 101, 153 updates at 0.0001 per arm. All four
  steering interventions changed 8/8 actions. Both clean results fell short
  of the unmodified parent (3,078 m). On 69.7% of training states at least one
  greedy action head differed between teachers. No out-of-track claim follows.

**State PPO.** All arms started from the same published specialist, native
engine, 65,536 training decisions each (evaluation steps are additional).
The first study used `polish`, seed 7. Standing practice changed the start
mix, weak-start sampling and episode length together. The last row doubled
both wall-cost coefficients relative to that same curriculum. The three
handoffs (left 143 and 300, clean 600) came from two student trajectories.

| Policy | Official seconds | Standing +100 m / 12 s | Handoff finishes |
|---|---:|---:|---:|
| Parent | 102.640 | 25/32 | 3/3 |
| Standard continuation | 104.496 | 27/32 | 3/3 |
| Standing practice | 103.360 | 25/32 | 3/3 |
| Standing + wall costs | 103.600 | 29/32 | 3/3 |

A separate seed-37 experiment used standing practice and evaluation seeds
8131 and 8132. Adding −3 to terminal stalls moved the 100 m pass count from
24/32 to 23/32 and the clean time from 104.144 to 103.376 s. No recovery
window opened in training. The bonus arm and penalty-only arm learned identical
weights, so there is no evidence about the effect of paying the bonus.
`just stall-exposure` instead re-scored six controlled official runs from the
original specialist, including deliberate braking. Three triggered +1 after
recovering 100 m within 250 steps. This checks the trigger, not learning.

## Follow-up checks

### Strict recovery sampling

Run `just verified-dagger` as below with `--strict` and a new `--out` directory.
Unlike the first pilot, a positive requires the student to fail and the teacher
to succeed from the same verified pre-action state. Administrative cuts are not
failures. Force eight steering decisions left or right at 48, 72, 88, 112, 136
or 192. These interventions are separate from the evaluation window at 100.
From decision 200, branch when signed forward speed falls below 45 km/h, or
below 90 km/h with wall contact. This includes reverse motion. The JS start is
deterministic; varying the intervention is not randomising the starting pose.

Two of 12 interventions were no-ops. On the ten eligible branches, the teacher
reached the local goal in all ten, and the student in eight. Only 48-right and
72-left qualified as saves. These yielded 226 expert targets, not 226 independent
rescues. Both arms sampled the same 9,416 clean, 2,737 ordinary and 226 verified
targets, using the same 128 updates, 32 examples per update and seed 501. The
uniform arm drew 146 verified targets and the 4× arm drew 502.

| Final student | Clean progress | Left (changed) | Right (changed) | Finishes |
|---|---:|---:|---:|---:|
| Uniform | 1,523 m | 233 m (8/8) | 623 m (4/8) | 0/3 |
| Recovery 4× | 734 m | 576 m (8/8) | 513 m (6/8) | 0/3 |

Only the left result improved. Both lost clean progress relative to the 3,078 m
parent. This is one aggregation round, not evidence against every form of
recovery training. Avoid selecting on this development panel.

### Multi-teacher steering panel

Repeat `just steering-panel --checkpoint ... --out ...` on both final students
and their unchanged parent. Of eight windows that actually changed inputs for
both fine-tuned students, the mixture drove farther in six. The mixture reached
100 m locally in 8/8 and specialist-only in 7/8. Neither finished. Among seven
windows that also changed the parent controls, the mixture beat its parent in
only 3/7 by terminal progress (paired median difference −155 m). Excluding the
previously studied decision-100 interventions leaves 2/6 wins over the parent.
Windows are matched by decision and direction, not identical physical state.
The generalist was the `scale/eight/last.pt` checkpoint from the expanded study
(SHA256 `21699ee944088bb104d969aa49bb8a8e2eeaa584135759a18b3deb277b3fdbd6`).

## Interpreting the outputs

Use fresh output directories. Retain `summary.json`, configuration, seeds and
checkpoint hashes locally. Report final weights, not the furthest run selected
after the fact. In the standard camera test, left/right mean eight forced
steering decisions from decision 100. An override that changed no inputs is a
no-op, not a successful correction. A local gain of 100 m is not a full finish.

## Run the development pilots

Prepare the pinned simulator including its native engine and use trusted local
checkpoints. Commands below assume the [distillation datasets](distillation.md)
and [camera studies](vision-followup.md) use the indicated relative paths.
`study101` and `study201` contain final DAgger checkpoints plus their study
summaries. `teacher` must be the exact file that labelled the demonstrations;
a repackaged checkpoint may have identical weights but a different file hash.
`generalist` is the eight-track `last.pt`. Use fresh output paths for every run.

```bash
teacher=runs/pack-dagger/init.pt
student=runs/study101/dagger-3.pt
generalist=runs/scale/eight/last.pt
just recovery-audit --study101 runs/study101 --study201 runs/study201 \
    --teacher "$teacher" --out runs/audit-expanded
just verified-dagger --data runs/demos-v1 --teacher "$teacher" \
    --study runs/study101 --out runs/verified-mini
just action-history --data runs/demos-v1 --initial "$student" --out runs/action-history-mini
just long-memory --data runs/demos-v1 --parent runs/distill-v1-single/camera_rgb.pt \
    --out runs/long-memory-mini
just recovery-ppo --init "$teacher" --student "$student" --out runs/recovery-ppo-mini
just stall-penalty --init "$teacher" --out runs/stall-penalty-mini
just multi-teacher --data runs/demos-v1 --specialist "$teacher" --generalist "$generalist" \
    --initial "$student" --out runs/multi-teacher-mini
```

The recurrent experiment uses a **single-frame** parent with its original
`summary.json`, not the four-frame DAgger parent. Its 96-decision gradient
chunks cover 3.072 s each; the carried state survives chunk boundaries.
The camera + speed and action-history arms are hybrids; they do not qualify
as image-only. Compare each treatment to its own paired control.

<!-- related-lessons:begin -->
## Related lessons

- [02 · PPO and GAE](../learn/ppo.md)
- [03 · Reward shaping](../learn/rewards.md)
- [06 · DAgger](../learn/dagger.md)
- [08 · Temporal memory](../learn/memory.md)
- [09 · Recovery](../learn/recovery.md)
- [10 · Multiple teachers](../learn/teachers.md)
<!-- related-lessons:end -->
