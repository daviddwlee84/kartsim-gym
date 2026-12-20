# DAgger: who teaches the kart after a missed turn?

[Learning guide](../learn/index.md) · Before this: [Imitation and soft labels](imitation.md)

The camera driver turns a little late. Now the outside wall fills the frame.
At the same instant in the demonstration, the expert was already accelerating
out of the bend. Replaying that expert action answers the wrong question.
What would the expert do **from here**?

This is **distribution shift**: the mix of situations the student encounters
while driving differs from the mix it practised on. A small error changes the
next image, which can lead to a larger error. More laps on the expert's usual
line may still leave the student with very few examples of escaping the wall.

## Separate who drives from who labels

Dataset Aggregation (**DAgger**) starts with a student trained on demonstrations.
Let it take the wheel, then ask the expert to label the situations it actually
visits. In KartSim the expert can read simulator state while the student sees
four camera frames. The collector queries the expert before every action, so it
can relabel a student decision immediately, without replaying the race.

Suppose the student proposes left and the expert favours right. If the student
drives, the kart goes left and the next image reflects that choice. Save the
expert's full action scores for the **current** image, including its preference
for right. At the next image, ask again. Training on the executed left input
instead would teach the student to repeat its own mistake.

In the [matched experiment](../research/distillation.md), a fresh random draw at
each decision selects either a sampled expert action or the student's most
likely action. The probability of expert control falls from 75% to 50% to 25%
over three rounds. In the last round, expect `0.25 × 32,768 = 8,192` expert
turns, but **all 32,768 labels** still come from the expert. The mixture controls
which states come next, not whose answer counts.

After each round, append the new examples to the earlier ones and train for
three passes over the combined set. The comparison student gets just as many
labels and updates, but the expert drives throughout collection. Both students
race alone for evaluation.

## Try changing the test set

Illustrative exercise: student A agrees with the expert on 100% of straight-road
decisions and 0% of recovery decisions. Student B scores 90% and 80%. Who wins
on 95 straight and 5 recovery decisions? Expected agreement is 95% for A and
`0.95 × 90% + 0.05 × 80% = 89.5%` for B. Now give each situation equal weight:
A drops to 50%, B scores 85%. Neither average tells you whether the kart finishes.

## Did the camera driver improve?

In the [three paired studies](../research/vision-followup.md) on `village_R01`
(seeds 101, 201 and 301), the final DAgger student drove farther in every clean
pair. Median progress at termination was 2,187 m versus 260 m for the student
trained only on expert-driven states. Starting weights matched within each pair
but differed across studies. **Neither approach finished.** DAgger won two of
three forced-left comparisons and lost the only forced-right comparison where
both students' inputs changed.

That makes [testing recovery](recovery.md) a useful next step: can the
[teacher](teachers.md) actually escape from the student's trouble spots, and
can the student learn those corrections? The [recovery experiments](../research/recovery-experiments.md)
separate short-term progress from a full finish.

Original method: Ross, Gordon and Bagnell,
[A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html) (2011).

**Case study:** [What if we switch drivers in blocks rather than flipping a coin every step?](../research/camera-finish.md)

At [the first teacher–student disagreement](../research/teacher-action-forks.md), why should a full takeover reproduce the teacher's own race? What does giving control back to the student after one command test instead?

In [one round of student-state rehearsal](../research/student-state-rehearsal.md), why compare against both ordinary rehearsal and the unmodified parent? Which comparison isolates the choice of states, and which tells you whether to replace the original driver?

In the [student-state collection](../research/student-state-labels.md), the student drives even when the teacher would choose a different action. Why include failed runs but exclude the first rescue decision? What evidence would you still need before calling the teacher's action a correction?

In the [teacher takeover audit](../research/student-recovery-coverage.md), why exclude student commands and failed teacher suffixes? What bias does that exclusion introduce?

In the [suffix imitation experiment](../research/suffix-imitation.md), why exclude each student’s own recovery trajectory, and what selection bias remains even after that exclusion?

When [equal draw counts leave whole progress bands empty](../research/suffix-coverage.md), how could you compare recovery and ordinary examples without dropping the start of the race?

How does the [progress-matched comparison](../research/progress-matched-suffix.md) handle a missing band? Which differences between states can remain within the same 500 metres?
