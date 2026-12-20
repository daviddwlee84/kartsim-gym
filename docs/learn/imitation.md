# Imitation learning: should the kart drift now?

[Learning guide](../learn/index.md) · Before this: [How PPO learns to drive](ppo.md)

At the entrance to a bend, the expert leaves the drift key up. Does that mean
it was sure not to drift? If the expert samples its actions, even a driver that
favours drifting four times out of five will sometimes leave the key up. What
should a camera student learn from that one demonstration?

## One action or a distribution?

In **hard-label behaviour cloning** (BC), treat the recorded action as the
answer to a supervised learning problem. If the expert did not drift, the loss
for that choice is `-ln(student probability of drift off)`. The student can
learn a preference from repeated examples, but this one example tells it
nothing about how close the decision was.

**Policy distillation** uses the expert's scores before it chooses an action.
These scores, called *logits*, become probabilities through softmax: exponentiate
each score and divide by the sum of the exponentials. KartSim makes five choices
at once: steering, acceleration, drift, booster and exceed. Each has its own
set of scores, called a **head**. Apply softmax separately to groups of 4, 3,
2, 2 and 2 scores. A single softmax over all 13 would make steering left compete
with accelerating, even though the kart can do both.

For each head, let `p` be the teacher probabilities and `q` the student's.
The loss is `KL(teacher || student) = sum over choices of p * ln(p / q)`.
It is zero when the distributions match. Average the five head losses equally,
then average across examples. The student learns from these targets, not from
lap rewards.

## Try it on paper

In this **illustrative** decision, the teacher gives drift on/off probabilities
`(0.8, 0.2)` and the student gives `(0.6, 0.4)`. Both would choose *on* if
they always picked the most likely option. Their drift loss is still
`0.8 * ln(0.8 / 0.6) + 0.2 * ln(0.2 / 0.4) ≈ 0.0915`. If the other heads
match perfectly, the example contributes `0.0915 / 5 ≈ 0.0183`.

Now change the student to `(0.8, 0.2)`. What happens if the recorded key was
*off*? KL falls to zero, but hard-label loss **rises** from `-ln(0.4) ≈ 0.92`
to `-ln(0.2) ≈ 1.61`. The same improvement in matching the teacher makes that
particular sampled key less likely.

## Give the student the right picture

Every 32 ms, the collector pairs the camera frame with logits computed from
82 simulator values **before** applying the action. Using the next frame would
let the student see the effect of a decision it has yet to make. The teacher's
state is privileged: the [camera student](vision.md) gets recent images only,
even if two similar views hide different speeds.

In the [distillation pilot](../research/distillation.md), the four-frame camera
student matched the teacher's most likely steering choice on 54.9% of a held-out
race, yet its own clean run ended at 151 m. That measures one student's imitation
and driving, not whether soft labels outperform hard labels. There was no
hard-label control. Next, [DAgger](dagger.md) changes which situations get
labelled while keeping the same loss.

For the underlying ideas, see Hinton, Vinyals and Dean on
[soft targets](https://arxiv.org/abs/1503.02531) and Rusu et al. on
[policy distillation](https://arxiv.org/abs/1511.06295).

**Check your prediction:** Does a camera student finish if we add one speed measurement? Compare [matched students](../research/round-two.md) and distinguish an improvement in distance from a finish.

Is the student too small, or trained too briefly? Compare [width and learning rate](../research/capacity.md).

Compare the [verified source trajectories](../research/verified-teachers.md) with the [paired student experiment](../research/source-distill.md). If three teachers finish the same five roads, what does a second teacher add besides more frames?

In the [common-state audit](../research/source-agreement.md), the student ranking reverses when the reference bank changes. Why is neither ranking a measure of closed-loop recovery?

In the [target fit audit](../research/gap-fit.md), all three pairs reduced KL but none finished the target. Which states would you need to observe to test whether the student can correct its own mistakes?

In the [short history comparison](../research/short-road-history.md), why pair observations before drawing random batches? What could leak between roads if the lag were applied after joining trajectories?

In [adaptive road weighting](../research/adaptive-road-loss.md), why use the previous batch's loss history to set the next weights? If a road receives a larger weight, does that mean the student saw more examples from it?

In the [shared gate encoder test](../research/shared-gate-encoder.md), each design adds 220 parameters. How many hidden activations does each compute for the five gates? Why can the full policy still distinguish the nearest gate from the farthest one?

In the [90-input gate comparison](../research/gate-appendix.md), why give the control eight duplicate values rather than just eight zeros? If two policies produce identical initial logits, can their gradients still differ on the first update?

In the [adjacent gate experiment](../research/gate-turns.md), what changes if the same road is viewed from a kart facing a different direction? Why would using the original raw inputs with a transformed checkpoint be incorrect even though both have 82 features?

In the [extra-practice comparison](../research/expanded-dose.md), both students keep the same 240 draws. What fraction of the 300-example loss do these draws occupy? Why compare against 60 extra original examples instead of the earlier 240-example model?

In the [six-road versus ten-road test](../research/expanded-student.md), count how many draws each original road loses. Why would a gain on an added road answer a different question from a gain on the ten development directions?

In the [expanded teacher bank](../research/expanded-teachers.md), why are roads that the student has never practised still excluded from transfer scoring? Compare the teacher's training history with the student's direct examples.

The [sixth demonstration road](../research/teacher-gaps.md) changes which roads a student can practice. In the [paired continuation](../research/gap-student.md), why would counting only the total number of finishes hide forgetting?

When [two teachers disagree](../research/teacher-disagreement.md), a single changed button counts as a complete command mismatch. How would you test the [effect of changing a single head](../research/button-swap.md) without giving a student a recorded route?

The [opening swaps](../research/button-window.md) changed commands without changing the finish time. Why is matching a button press at every step different from matching a driving outcome?

The [six-source width comparison](../research/source-width.md) holds the training examples fixed. How do parameter count, optimizer updates and CPU time differ as notions of budget?

In the [single-road comparison](../research/target-only-fit.md), the total budget stays constant but the target gets more updates per example. Why does this limit what we can conclude about interference?

In the [fixed exposure test](../research/matched-target-dose.md), why multiply the mean loss on 40 target examples by 40/240? Compare the target gradients at identical logits, then consider what happens to the optimizer state after one update.

In the [quarter-weight comparison](../research/auxiliary-weight.md), the target road keeps weight 1/6 while each other road goes from 1/6 to 1/24. Why would renormalizing these weights change the question?

In the [mirror consistency test](../research/reflection-consistency.md), what would change if both predictions received a gradient from the consistency term? Does using all original labels also keep compute fixed?

When [reflecting a demonstration](../research/mirror-imitation.md), why swap the teacher’s left and right steering logits as well as the observation? How does this differ from [averaging predictions at inference](../research/mirror-probe.md)?

When [matching a frozen parent](../research/retention-anchor.md), why keep the original parent and an unanchored adaptation as separate controls? Can the anchor preserve a parent's mistakes as well as its skills?

[Gradient projection](../research/conflict-projection.md) changes only updates where the other roads oppose the target. If the target gradient is `(1, 0)` and the other roads contribute `(-2, 3)`, what is left after removing the opposing component? Why might Adam still take a different direction from the corrected gradient?
