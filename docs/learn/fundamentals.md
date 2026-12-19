# RL fundamentals: should you turn now?

[Learning map](../learn/index.md) · Before you start: [read a right-hand bend](../guide/first-race.md)

Imagine two karts at the same spot, pointing into the same bend. One is
moving slowly. The other is sliding towards the outside wall. A photograph
could look identical, yet the second driver might need to correct the slide
immediately. What information would you give a driver learning by trial and
error?

## What the driver knows

A **state** contains enough information that, given the next action, knowing
the earlier history would not change your predictions about the next state
and reward. This is the Markov property. A **Markov decision process (MDP)**
models how actions move the driver between such states and earn rewards.

An **observation** is what the driver actually receives. KartSim's default
observation has 82 numbers, including forward and lateral speed, the next
five route gates and readings from eleven road rays. Those speeds help
distinguish our two karts. Even this rich observation need not reveal the
entire simulator state.

When relevant information is hidden, we have a **partially observable MDP
(POMDP)**. A camera driver could compare successive views to estimate motion.
[Memory](memory.md) can help when a single view leaves several explanations
open.

## One decision, five controls

A **policy** is a rule for choosing actions from the available information.
Our baseline policy produces five groups of probabilities, called **heads**.
It chooses steering (neither, left, right or both), acceleration (neither,
forward or back), then an on/off choice each for drift, booster and Exceed.
Together these give `4 × 3 × 2 × 2 × 2 = 96` combinations. The choices take
effect together: `[2, 1, 0, 0, 0]` requests right and forward.

One **timestep** here means one decision. By default the simulator holds the
controls for two 16 ms physics ticks. Eight decisions therefore cover 256 ms.
The driver receives a new observation and a **reward**, a number reflecting
route progress and adjustments such as wall penalties.

## Try a corner on paper

Suppose holding forward earns `+2` now and `-4` after hitting the wall.
Lifting off earns `0` now and `+3` on exit. These are invented rewards.
Which action wins if you count only the first step? Now calculate the
two-step **return** with discount `0.9`, meaning the next reward gets 90%
weight. Holding forward gives `2 + 0.9 × (-4) = -1.6`; lifting gives `2.7`.
Reinforcement learning aims to improve expected return, so the smaller
immediate reward can be the better choice.

## Follow your first episode

With `kartsim-gym` installed and `village_R01` set up, run:

```bash
kartsim-gym smoke --track village_R01
```

This checks the Gymnasium interface and runs a random **episode**. It starts
with `reset()`. Each `step(action)` returns an observation, reward, two end
flags and diagnostic information. Stop on either `terminated` (for example,
finished or stuck) or `truncated` (practice limit), then reset. A random
driver failing to finish is compatible with a working installation.

**Measured example:** in the [seed-101 camera diagnostic](../research/vision-followup.md),
the forced-left student requested forward on 467 of its last 468 decisions
yet gained only 20.55 m. The commands tell us what it tried, not why it
stalled. Compare the [observation modes](vision.md), or learn how
[PPO](ppo.md) uses delayed rewards to change the policy.

For the formal definitions, see Sutton and Barto's
[Reinforcement Learning, chapter 3](http://incompleteideas.net/book/the-book-2nd.html)
and the [Gymnasium environment API](https://gymnasium.farama.org/api/env/).

A single kart can still use a [team boost meter](../research/solo-boost.md). The race rules are part of the environment.
