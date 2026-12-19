# Learning from two teachers who disagree

[Learning map](../learn/index.md) · Prerequisite: [Imitation and distillation](imitation.md)

A kart slides wide. One coach wants to steer left immediately. Another wants to
countersteer right. If a camera driver learns equally from both, which key will
it press? The answer depends on **what we average**.

KartSim's *specialist* practised on `village_R01`. The *generalist* here is a
policy fine-tuned on eight tracks. Those names describe training experience,
not skill at this particular corner. Both teachers see simulator state. We ask
both about the **same recorded moment**, then train one student that sees only
four camera frames. Neither coach drives at test time.

## Mix advice one control at a time

Each policy has five output groups, called *heads*: steering, acceleration,
drift, booster and exceed. Within each head, softmax converts the model's raw
scores (logits) into probabilities that sum to one. For each choice, compute
`target = (1 - w) × specialist probability + w × generalist probability`.
The weight `w` is the generalist's share of the training target. Averaging raw
scores before softmax generally gives a different answer.

**Worked example (illustrative).** In steering order `none, left, right, both`,
suppose the specialist gives `[0.35, 0.60, 0.04, 0.01]` and the generalist gives
`[0.35, 0.04, 0.60, 0.01]`. At `w = 0.5`, left gets `(0.60 + 0.04) / 2 = 0.32`.
So does right. Neither teacher ranks `none` first, yet it wins with 0.35.
A student matching the target exactly and choosing the most probable option
would press neither steering key. Flipping a coin between the teachers' top
choices would never do that.

**Try it on paper.** Reduce `w` to 0.25. You should get
`[0.35, 0.46, 0.18, 0.01]`. Left wins again. Does that make left safer? The
numbers describe preferences, not outcomes. Mixing each head separately can
also pair one coach's steering with the other's drift timing.

## Test the labels, then test the driver

The student minimises KL divergence, a measure of how far its probabilities
are from the target, averaged equally across heads. In the
[matched pilot](../research/recovery-experiments.md), both students started
from the same [DAgger](dagger.md) checkpoint and saw the same examples for
153 updates each (seed 101, learning rate 0.0001). Only training targets
changed. Validation still measured imitation of the specialist. The teachers'
top choices differed on at least one head on 69.7% of training states. That is
a disagreement rate, not an error rate.

On the follow-up steering panel, the 50:50 student drove farther than the
specialist-only student in six of eight windows where both had inputs changed.
Against the unchanged parent it won only three of seven common changed windows.
Neither fine-tuned student finished. Matching intervention times does not match
road positions. This compares two ways to label familiar-track data, not the
teachers' driving ability or [transfer to new layouts](transfer.md).

For the underlying ideas, see [Hinton, Vinyals and Dean on soft targets](https://arxiv.org/abs/1503.02531)
and [Rusu et al. on policy distillation](https://arxiv.org/abs/1511.06295).
To test whether a coach can actually rescue a slide, try a
[paired recovery handoff](recovery.md).
