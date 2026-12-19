# Rewards: should a wall scrape cost more?

[Learning map](../learn/index.md) · Before this: [The RL loop](fundamentals.md) and [PPO](ppo.md)

A kart clips the barrier, slows down and gets wedged. What should the driver learn: take a wider line, or steer out once trapped? Charging more for contact gives a reason to avoid the barrier. It gives no practice steering out if the driver never gets into that position during training.

## Score the same corner twice

A **reward** is a number attached to one transition. PPO learns from a sequence of rewards, giving less weight to more distant ones. **Reward shaping** changes the feedback along the way. To understand a change, hold the driving fixed and score it under both rules first.

KartSim describes costs in **metre equivalents**. To get the **raw reward** sent to the trainer, multiply by 0.05. For example, +1 m of progress gives +0.05 reward. The next figures are metre equivalents. A fall costs 100, a rescue costs 2.5, and a `stuck` or `noProgress` ending costs 60. The `base` preset adds 100 per full nitro gauge and charges 0.4 per 32 ms of wall contact. `pace` and `polish` drop the gauge bonus, keep the contact cost and charge another 0.3 per km/h lost on impact.

**Illustration.** Over three contact decisions the kart advances 6 m and loses 10 km/h on impact in total. With no other events, the undiscounted `polish` subtotal is `6 − 3 × 0.4 − 10 × 0.3 = 1.8`. Doubling both wall costs gives `6 − 3 × 0.8 − 10 × 0.6 = −2.4`. In raw reward units that changes +0.09 to −0.12. Neither calculation includes a terminal penalty: the kart is still racing.

## Change the practice, or change the score?

Starting stationary at different points changes the **state distribution**: how often the learner encounters each situation. It need not change a single reward coefficient. In the [recovery experiments](../research/recovery-experiments.md), standing practice also changed weak-spot sampling and episode length. To isolate the wall costs, compare the two standing variants, not the higher-cost variant against ordinary practice. A stationary start still lacks the angle and momentum of a real crash.

A separate pilot kept practice fixed and added −3 **raw reward** only on `stuck` or `noProgress` termination, doubling that terminal cost from −3 to −6 (−60 to −120 m equivalent). A time-limit truncation does not qualify. The optional +1 recovery bonus used a different rule, applied before PPO reward normalisation:

1. While the episode is still running, open one window per episode at the first 33 consecutive progress readings all at least 10 m and spanning at most 3 m. Record the last reading as the anchor.
2. Pay once if progress reaches `anchor + 100 m` on one of the next 250 decisions while the episode is still running. An expired window cannot reopen.

**Try it on paper.** Readings stay between 40 and 42 m and the window opens at 41 m. Is 140 m enough? No. Reaching 141 m on decision 250 after opening qualifies, but finishing on that same decision does not.

**Measured:** in 65,536 training decisions at seed 37, zero windows opened. Penalty-only and bonus-enabled weights were identical. Deliberate braking in the separate `just stall-exposure` check produced three payouts across six runs. That verifies the trigger, not a learning benefit. To repeat it, prepare the native simulator with `kartsim-gym setup --native`, place the specialist at `runs/pack-dagger/init.pt`, and start with no `runs/stall-exposure-mini` directory.

The [camera student](imitation.md) learns to match the teacher's action probabilities, not to maximise simulator reward. Changing a penalty while keeping the same recorded examples and labels gives that student no new feedback.

[Ng, Harada and Russell (1999)](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) show when shaping preserves optimal policies. Arbitrary wall costs have no such guarantee. Next, [evaluate](evaluation.md) finishes under unchanged race rules and [test recovery](recovery.md) separately.

**Measured example:** [Does forward progress require a positive body-forward velocity?](../research/reverse-driving.md)

**Try a factorial design:** separate [fault exposure from wall penalties](../research/robust-training.md).

**Credit assignment:** compare a [shared reward with and without a team signal](../research/team-learning.md). What would count as cooperation?
