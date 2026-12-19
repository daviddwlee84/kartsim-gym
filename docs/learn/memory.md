# Is the kart sliding toward the wall or away from it?

[Learning map](../learn/index.md) · Start with [what the camera sees](vision.md)

Imagine two runs where the same wall edge is now at pixel column 60. In one
run it moved through columns `54, 56, 58, 60`; in the other, `66, 64, 62, 60`.
The last column is identical, but the motion is opposite. Steering also rotates
the camera, so this cue alone can't tell you the kart's sideways speed. What
history would help a driver decide whether to keep correcting?

## Give the driver a short film

A **frame stack** puts four RGB images in order, oldest first. A convolutional
network sees `4 × 3 = 12` channels together and can learn to compare them.
At 32 ms per decision, four frames span **three** gaps, or 96 ms from first
to last. At reset we repeat the first image rather than borrowing frames from
the previous race. [Mnih et al.](https://arxiv.org/abs/1312.5602) used a
four-frame input to learn control from Atari pixels.

A **window GRU** reads those same four frames one at a time. A gated recurrent
unit ([Cho et al.](https://aclanthology.org/D14-1179/)) learns which parts of a
running summary, called the hidden state, to keep or replace. In the
[window experiment](../research/vision-followup.md) the summary starts empty
for every window. When the window slides from frames `0–3` to `1–4`, the model
processes `1–4` afresh. It has no way to consult frame 0 directly.

## Exercise: reconstruct the steering history

Suppose the student proposes `straight, right, right, straight` at decisions
0 through 3. An evaluator forces left at decision 2. At decision 4 the teacher
recommends right. Write the four previous steering inputs on paper before
reading on.

The answer is `straight, right, left, straight`. The kart responded to the
**executed** left input, not the student's proposal. The teacher's new right
recommendation is a target for [imitation](imitation.md), not an input. Feeding
it back now would leak the answer. In the action-history pilot we encode all
five controls per decision and pad missing history with zeros, distinct from
an actual neutral command. Both arms also received speed, so neither tested
camera-only driving.

## Carry memory beyond a training chunk

The persistent GRU takes one camera frame at a time and passes its summary to
the next decision. Training uses **truncated backpropagation through time**
(TBPTT): process 96 decisions, or `96 × 32 = 3,072 ms` of controls, then detach
the hidden state. Decision 96 still gets the summary from decision 95, but its
loss cannot send gradients back through that boundary. Reset the summary at
the next race. Resetting at every chunk would discard the information we want
to test.

## Did remembering help?

In the [recovery experiments](../research/recovery-experiments.md), removing
history before an identical final 96 frames changed the model's preferred
action in 12 of 32 validation comparisons. Earlier images mattered. In a
separate driving test with the same weights, carrying memory reached 163 m
clean versus 351 m with memory cleared every decision. Neither finished.
One seed shows dependence on history, not a reliable advantage or a ranking
against the separately trained window GRU. Next, [test recovery](recovery.md)
when a steering intervention actually changes the kart's path.

[Short-term system identification](../research/vehicle-memory.md) compares a GRU with a snapshot. See [delayed actions](delay.md) for why an input echo can reveal latency.
