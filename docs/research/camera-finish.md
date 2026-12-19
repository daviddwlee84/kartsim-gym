# Did the camera driver learn to race?

[Learning map](../learn/index.md) · [Three observation modes](../vision.md) · [Previous camera studies](vision-followup.md)

A driver sees only four recent 48 × 27 RGB images and completes two laps of Village Highway in **104.688 seconds**. Can it correct a steering error? Before reading further, decide what you would test. Is the problem the input, the policy or the race conditions?

## Three claims that need different tests

| Claim | Minimum evidence | Insufficient evidence |
|---|---|---|
| A camera policy can reproduce a run | Live pre-action frames, actions selected from images, official finish | A movie of a recorded race |
| A neural student can finish independently | Model weights frozen before the test; no teacher, scripted controls or privileged inputs at evaluation; a clean `finished` outcome | Finishing after a forced turn, or covering nearly the whole distance |
| A driver can recover reliably | Multiple effective interventions, matched controls and independent training runs | One lucky recovery, or a forced action the driver already chose |

Except for the explicitly labelled cross-track check, these are development tests on `village_R01`. The camera is a **synthetic perspective view**. It is not a capture of the original game. At evaluation, neither the image lookup policy nor the CNN receives the 82 state features, a track position, an episode clock or the next command.

## A visual memory can finish

The first driver is a nearest-neighbour lookup, **not a neural network**. At every decision it hashes the four latest images and looks for a matching history in the training set. On a miss it looks for the nearest pooled brightness descriptor. There is no playback cursor. Two recorded runs can nevertheless start with the same image and different actions. We tested both fixed lexicographic tie rules, not just the better one.

| Training memory | Tie rule | Clean | Left override | Right override |
|---|---|---:|---:|---:|
| All three training races | Max | 104.688 s | 339 m | 195 m |
| Exclude greedy demonstration | Max | 104.688 s | 492 m | 187 m |
| All three training races | Min | 401 m | 1,575 m | 232 m |
| Exclude greedy demonstration | Min | 401 m | 342 m | 573 m |

Seconds denote a finish; metres denote progress at failure. In both successful runs, **3,272 of 3,272** histories matched exactly. The whole action sequence matched the sampled training run `race-1.npz`. Removing the greedy demonstration did not remove that race. All eight disturbed runs failed. An image-only interface did not prevent memorisation.

**Remove the actual match.** We then excluded `race-1` by both RGB and
action digest. With 6,477 training rows left, neither tie rule finished clean
(401 and 437 m). All four disturbed conditions also failed. After the eight
forced actions, none of the 2,855 subsequent image windows in those four runs
matched exactly. This result is about the retrieval policy, not a failure of
DAgger. Six conditions at a fixed start are not six random replications.

## What changed when the student drove longer blocks?

The [first DAgger study](distillation.md#matched-data-expansion-dagger-vs-more-teacher-driving) switched drivers by coin flip at each decision. In this pilot the student drives uninterrupted for 64, 96, then 128 decisions in successive rounds. A greedy state teacher gets 32 decisions between blocks. The teacher labels pre-action states; sampled launch prefixes are excluded from new targets. At test time the student drives alone.

Our starting point was the strongest clean parent of the three earlier DAgger runs (study 101). One chain used training seeds 601–603, **not** three independent replicas. Each round used 8,192 simulator decisions and 384 Adam updates of 64 rows at learning rate 0.00006. A quarter of each batch came from the original demonstrations, the rest from the growing collection. Steering KL counted three times as much as each other head. The local and Colab demonstration archives have different hashes despite matching episode metadata.

| Final checkpoint | Clean | Forced left | Forced right |
|---|---:|---:|---:|
| Original seed-101 DAgger | 3,078 m | 230 m | No change |
| Block-mixed pilot, first seed 601 | 7,282 m | 7,188 m | 1,505 m |
| Repeat, first seed 701 | 4,359 m | 1,132 m | No change |
| Repeat, first seed 801 | 658 m | 4,392 m | 3,612 m |
| Repeat, first seed 901 | 3,801 m | 2,864 m | 656 m |

The first pilot ended `stuck` on clean and left, and `noProgress` on right.
We fixed three more start seeds before repeating the same schedule. Each
row uses its last checkpoint and three successive round seeds. **No clean
run finished (0/4); none of the eight override runs finished either.** The
701 right override was a no-op. Median clean terminal progress was 4,080 m,
and three of four exceeded the shared parent. This is promising, not stable:
the best and worst clean runs differ by more than 6.6 km. Seed 999 selects
the Gym reset, not an independently randomised simulator start.

**Decision:** keep the closed-loop training method, but do not buy a larger
run of this exact recipe yet. Separate the effect of steering weight from
block duration, log why the last kilometre fails, and reserve new perturbations
for confirmation. See the [acceptance criteria](../roadmap.md#next).

The two mixed-control finishes while collecting examples are not student finishes. Multiple changes were introduced together; this comparison cannot isolate steering loss, block duration or extra training alone.

## One neural finish after an intervention

For the original three paired studies, force left or right for eight decisions beginning at 32, 64, 100, 160 or 240. Require changed inputs on both sides, leaving 20 paired windows out of 30. The short-term criterion was 100 m of extra progress within 12 s of the intervention or a finish. The study-301 DAgger checkpoint finished after six steering changes in the left window beginning at decision 160. This is an **intervention-assisted trajectory**, not a clean finish.

| Study | Teacher-only local passes | DAgger local passes | Full finishes, teacher-only / DAgger |
|---|---:|---:|---:|
| 101 | 3/6 | 5/6 | 0 / 0 |
| 201 | 5/6 | 5/6 | 0 / 0 |
| 301 | 4/8 | 7/8 | 0 / 1 |

The two policies can be at different places at the same decision. As a sensitivity check, exclude the original decision-100 window, keep only studies 201 and 301, and require that both clean runs already meet the local criterion. The apparent advantage becomes **7/7 vs 7/7**. The original result supports continued testing of driving progress, not a claim that DAgger alone fixes recovery.

### Frozen ensemble check

As a follow-up, take the four `block-128.pt` final CNNs above, average their
softmax probabilities equally within each action head and take the argmax.
No retraining, route index or teacher inputs were used. The fixed official
start ended in `noProgress` at 6,019.173 m. Forced left at decisions 100–107
changed all eight steering inputs and led to a **148.016 s finish**. Forced
right changed only one input and ended in `stuck` at 2,771.851 m. One
externally changed trajectory finished, not the clean run. The independent
camera-only milestone remains open.

## Paired steering weights

The [registered follow-up](round-two.md#steering-weight-experiment-design)
used the same study-101 parent, fresh 48 × 27 demonstrations from the same
teacher and a fixed 24,576 collection decisions per arm (not all are training
targets). Each row uses three successive seeds, 1,152 Adam updates, final
weights only. The four archive hashes differed from the original parent data
but the new six arms used the same dataset. All 18 checkpoint hashes matched.
The Colab CPU job took 2,064.2 seconds including setup, training and evaluation.

| First seed | Steering weight | Clean | Left | Right |
|---|---:|---:|---:|---:|
| 1001 | 1 | 2,802.966 m | 2,802.966 m (no-op) | 1,225.203 m |
| 1001 | 3 | 2,945.093 m | 240.775 m | 2,299.118 m |
| 1101 | 1 | 1,065.080 m | 2,185.833 m | 1,065.080 m (no-op) |
| 1101 | 3 | 667.964 m | 295.507 m | 506.824 m |
| 1201 | 1 | 5,245.250 m | 1,572.328 m | 1,534.305 m |
| 1201 | 3 | **198.432 s finish** | 6,783.251 m | 3,578.857 m |

The previously fixed `[100,108)` tests changed 8 left and 1 right proposals
on the finisher. Neither run finished. One clean finish among six candidates
is evidence of possibility, not stable driving or a reliable effect of
steering weight. Loss weighting can also alter which later states are collected.

```bash
just dagger-followup --data runs/demos --teacher init.pt --study runs/study-101 --seed 1201 --steer-weight 3 --out runs/b-1201-3
just verify-camera --checkpoint runs/b-1201-3/block-128.pt --out runs/verification
```

### Independent finish verification

**M1 passed on the home track.** The seed-1201 chain (1201–1203), steering
weight 3, finished the official two laps of `village_R01` with kart 0 and the
default simulator assistance in 198.432 s, 6,201 decisions and 7,421.699 m.
Two fresh local `CameraRGBEnv` processes with new student histories reproduced
the Colab time, outcome, decision count and rounded progress. The two local
runs matched each other on every action and the digest of the pre-action
frames. A separate JS action replay matched the complete action sequence and
time. No teacher, state, speed channel, manual reset, override, lookup table
or step index was supplied to the controller. Simulator seed 999, pin `6c631c8`.

- Frozen checkpoint SHA256: `f6d12518f24f3cdcd530b4270705bbf80f24b44ca5a0b18645834d657bdb216e`
- Local flat action bytes SHA256: `375cb6dbd9ef40c426cf5f346fc2f5a1982047e999e93e9819b9f01b953f482a`
- Local RGB stream SHA256: `ec1137cac62f775137cb183eb304fb9ea001df0e4ac27e1a4307844e59c6379a`

`just steering-panel --checkpoint runs/b-1201-3/block-128.pt --out runs/panel-1201.json`
repeated the clean finish and ten steering windows. Only right at 160 finished,
with **zero** changes to the driver's proposal. The nine effective interventions
all failed. Repeating a deterministic start is a verification, not a new seed.
A learned closed-loop driver may still specialise to a familiar trajectory.

### Cross-track check

The same final network was run without adaptation using `just steering-panel`
with `--track` on four development layouts. Clean progress: R01 reverse
294.995 m, R12 208.931 m, China R07 236.589 m and WKC R04 853.936 m. The
first three ended `noProgress` and WKC ended `stuck`. None of the 40 steering
trials finished either. The single home success does not transfer here.

## Reproduce and challenge

Use the inputs from the [distillation pilot](distillation.md), the final student from study 101, and new output directories. Each panel directory below contains `teacher_only.json` and `dagger.json` from `just steering-panel`. Use local checkpoints only; these commands do not fetch the unpublished students.

```bash
just visual-retrieval --data runs/demos-v1 --out runs/retrieval
just visual-retrieval --data runs/demos-v1 --out runs/leave-out --leave-out-matched
just dagger-followup --data runs/demos-v1 --teacher runs/pack-dagger/init.pt \
  --study runs/study101 --out runs/block-601 --seed 601
just replica-panel --pair runs/study101 runs/panel101 --pair runs/study201 runs/panel201 \
  --pair runs/study301 runs/panel301 --out runs/panel-summary.json
```

Repeat `just dagger-followup` with `--seed 701`, `801` and `901` and separate output directories.

**Exercise:** why is the first row of the visual memory table faster than the block-mixed pilot? It is not meaningful to compare their times: one finished and the other did not. First ask [which outcomes count](../learn/evaluation.md), then decide whether to invest in [better training data](../learn/dagger.md) or [verified recovery](../learn/recovery.md).

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
- [06 · DAgger](../learn/dagger.md)
- [07 · Camera observations](../learn/vision.md)
- [12 · TAS and search](../learn/search.md)
<!-- related-lessons:end -->
