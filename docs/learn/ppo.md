# PPO: how much should one good turn change the driver?

[Learning map](../learn/index.md) · Prerequisite: [actions, rewards and returns](fundamentals.md)

A driver eases off before a bend and finds a fast exit. Should it lift off
more often? The answer depends on how good that exit was **compared with
what the driver usually achieves**. And if we practise on the same example
several times, we need a reason to stop reinforcing it.

## Give the entry some credit for the exit

In Proximal Policy Optimization (PPO), the **actor** chooses controls. The
**critic** predicts the discounted return from the current observation under
the policy. Call that prediction `V`. During a stretch of driving (a
**rollout**), KartSim's trainer records both the critic's prediction and the
probability of the sampled controls in log form.

An **advantage** estimates how much better or worse the chosen action was
than the policy's usual performance there. Start with a one-step prediction
error: `delta = reward + gamma × V(next) - V(now)`. The discount `gamma`
weights future rewards. Generalized Advantage Estimation (GAE) works backwards
through the rollout, passing some of each later surprise to earlier actions:

`A(now) = delta + gamma × lambda × A(next)`

For illustration, if the entry error is `-1`, the exit advantage is `+3`
and both factors are `0.9`, the entry advantage is `-1 + 0.81 × 3 = 1.43`.
The good exit outweighs the slow entry. Smaller `lambda` gives later errors
less influence. The trainer defaults to `gamma = 0.997` and `lambda = 0.95`.
It trains the critic towards `V(now) + A(now)`.

## Stop at the right boundary

The vector environment immediately resets an ended kart. Its next observation
may already show a different start. The trainer sets `done = terminated OR
truncated` and multiplies both the next value and the next advantage in the
recursion by `1 - done`. Otherwise the next race could earn credit for this
turn.

A true finish has no future reward. At a practice time limit, however, the
kart could have kept driving. Before applying the mask, the trainer adds
`gamma × V(info["final_obs"])` for the truncated kart to its scaled reward.
This is **bootstrapping**. With reward `1`, final value `5` and illustrative
`gamma = 0.9`, the last target is `5.5` on timeout versus `1` at a true
finish. A rollout ending mid-race needs no reset: use the next observation's
value.

## Try clipping on paper

PPO revisits the rollout in small groups of decisions called minibatches.
The trainer centres and scales advantages within each group. Divide the new
probability of the same five controls at the same observation by their
recorded probability to get `ratio`. With the default clip setting, the
actor maximises the average of:

`min(ratio × A, clip(ratio, 0.8, 1.2) × A)`

Suppose the joint probability rises from `0.10` to `0.15` and the normalised
advantage is `+2`. The ratio is `1.5`, but this sample contributes
`min(3, 2.4) = 2.4`. Try `A = -2` instead. You should get `-3`, not `-2.4`:
making a bad action more likely still hurts. Clipping limits the incentive,
not the actual probability change.

## Did more training help?

In the [state PPO recovery pilot](../research/recovery-experiments.md),
the specialist covered 100 m within 12 seconds from 25 of 32 standing starts.
After 65,536 more training decisions under the standard schedule, it passed
27 of 32, but its official race slowed from 102.640 to 104.496 s.
One seed shows a trade-off, not that clipping caused it. See [evaluation](evaluation.md)
for choosing a test and [rewards](rewards.md) for choosing a training signal.

Original papers by Schulman and colleagues: [GAE](https://arxiv.org/abs/1506.02438)
and [PPO](https://arxiv.org/abs/1707.06347).

Distinguish [widening a PPO driver](../research/ppo-scaling.md) from giving the [critic extra information](../research/team-mappo.md).

In [the longer rank-reward study](../research/balanced-rank-exposure.md), why check the actual scoring events on both grids instead of just counting resets? Why would restarting Adam from a saved adapter at round 32 change the comparison?

In [the cross-opponent comparison](../research/team-reward-transfer.md), why hold the six adapters fixed and replace only the rival drivers? What would be lost by adding the two starting grids together before checking contact and completion?

The [team reward pilot](../research/team-reward-pilot.md) checks the first rank point actually earned in training. Why would a rollout that never reaches a finish fail to test a finish bonus? Why should the two policies agree through their first reward difference but not necessarily afterwards?

Compare [simulation time with wall time](../research/training-clock.md) before selecting a larger training budget.
