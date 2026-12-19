# Why a delayed driver needs to remember commands in flight

[Learning map](index.md) · [Memory](memory.md) · [Recovery](recovery.md) · [Experiment](../research/delay-recovery.md)

A kart hits a wall. You release the steering key, but an earlier left turn
is still on its way to the simulator. Should you turn again? The last action
**applied** and the last action **requested** answer different questions.

## A 64 ms example

The simulator accepts a decision every 32 ms. With two decisions of fixed
delay, the command chosen now will execute only after the two already queued.
The 82-state driver sees an echo of the previous applied command in five
fields. It does not see the queue. In the [matched wall case](../research/delay-recovery.md#what-changed),
the two pending flat IDs at the branch were 13 and 3:

| Time relative to the decision | Command applied over the next interval |
|---|---|
| 0 ms | 13: left, accelerate, drift |
| 32 ms | 3: no steering, accelerate |
| 64 ms | The proposal made now |

The queue shown here is the queue at the branch, **not** necessarily the
queue at a later intervention. A command cannot erase earlier pending inputs.

## Our queue-aware input echo

**Queue-aware feedback** is our descriptive label for this particular wrapper,
not a claim of a new general algorithm or a standard paper title. The exact
implementation is `forecast` and `drive` in `scripts/delay_recovery.py`.

1. Keep the actual simulator state and delay queue unchanged.
2. Only when touching a wall and absolute forward speed is below 20 km/h,
   copy the observation. Advance the five previous-input fields through the
   queued commands in order, including the steering-chord convention.
3. Feed that copy to the same frozen policy. Enqueue its new proposal normally.
   The simulator still executes the oldest command first.

This predicts **what the previous command will be when the proposal arrives**.
It does not forecast the kart's speed, position or heading. The other 77 fields
still describe the present. This deliberately inconsistent approximation can
hurt: it slowed three of six shared finishes in the [15-pair test](../research/delay-recovery.md#transfer-with-the-queue-intact).
It assumes the delay is fixed and known. An unknown variable delay is a
different identification problem.

## What if the delay is unknown?

A [16-step GRU diagnostic](../research/vehicle-memory.md) distinguished three
latency settings on development roads at 63.98% accuracy vs 35.00% for a
single-state MLP. Hiding the previous-input echo reduced the GRU to 54.07%.
This supports a role for recent history. It does not justify treating every
estimate as correct: the wrapper above **knows** the delay. In a future
closed-loop test, compare estimated delay with a known-delay control and a
no-estimate control. Report failures caused by incorrect estimates too.

An alternative when echoes are exact: compare the observed previous input
with what each candidate delay would have executed. If the last five proposals
were identical, several delays might explain it; wait until the observations
rule out all but one. See the [bounded delay experiment](../research/delay-recovery.md#infer-the-queue-without-reading-the-simulator-delay).
This works on fixed queues, not arbitrary network jitter.

## Test the claim, not just the clock

At the known wall contact, the wrapper eventually changed two proposals and
the kart finished in 131.856 s. The unmodified model stalled, but a simple
steering-release rule also worked. That is evidence for a feedback intervention,
not proof that this is the best one or that the neural policy learned delay
compensation. The next control is to train with the **whole** queue plus a mask,
then vary latency and measure finishes on fresh roads. Compare with the same
network and a zeroed queue. Include the cost when the base driver already works.

**Exercise.** If delay grows to 96 ms, how many proposals are pending? Three.
Does adding their IDs make an image-only observation fully observable? No:
motion, occlusions and other vehicles can remain hidden.

**Further reading.** [Bouteiller et al., *Reinforcement Learning with Random
Delays* (2021)](https://arxiv.org/abs/2010.02966) studies delayed interaction
and uses richer history and replay corrections. Our fixed-delay heuristic is
not an implementation of that method.

[Changing lag during the race](../research/adaptive-delay.md) breaks the constant-delay assumption. Does identifying every switch guarantee a finish?
