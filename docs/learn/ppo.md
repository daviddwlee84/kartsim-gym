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

The outcomes `finished`, `fell`, `stuck` and `noProgress` **terminate** the
episode. The last target is the scaled reward. Reaching the step limit
without one of those outcomes **truncates** the episode. For each truncated
slot, the trainer adds `gamma × V(info["final_obs"])`
once, **after** scaling the reward. This is **bootstrapping** from the last
observation before reset. If the rollout ends while the race continues,
the trainer uses the next observation's value and starts the backward pass
with zero future advantage.

Imagine two slots with scaled reward `1` and `gamma = lambda = 0.5`.
Slot A times out with final value `6`; slot B finishes with final value `12`.
Their targets are `1 + 0.5 × 6 = 4` and `1`. Changing A's final value to `10`
raises its target by `2` and its previous advantage by `0.5` if that step
belongs to the same episode and rollout. Changing either reset observation
cannot change these targets.

In a separate CPU check, we compared the training loop before and after
extracting the two functions used by the regression test. With two simulated
slots, three decisions and a fixed value function, a raw reward of `1.5`
scaled to `0.75`. Adding `0.5 × 6` gave `3.75`; scaling the sum instead would
give `2.25`. Both versions produced identical advantages and returns before
the first update. This check measured no driving or training performance.

Official evaluation allows 300 seconds to finish. During training, the
default limits at two ticks per decision are 9,375 decisions for official
starts and 1,000 for practice starts. PPO bootstraps both kinds of truncation.
Treating the official deadline as the end of all future reward would change
the training objective.

### Count training episodes by start type

The Python PPO `train()` function accepts an optional `start_stats` list.
The default, `None`, disables counting. An empty list works, and a nonempty
list keeps its existing entries. Each completed training stage appends one
in-memory snapshot. If the observer raises, training stops without retrying
the action or appending the incomplete stage. Earlier snapshots remain.
The default logs and returned summary have no extra fields.

Each snapshot groups learning decisions, ended episodes, truncations and
unfinished episodes by `official`, `practice` and `unknown`. An unfinished
episode has taken at least one learning step. Divide truncations by ended
episodes within the same group; a group with no endings has no rate.
Warm-up and evaluation decisions are excluded. Each stage uses its last raw
reset observation. Within a stage, labels survive rollout boundaries. On a
same-step reset, the old label gets the ending before the slot takes its new
label. This assumes stable slot order and unmodified simulator observations.

Use a fixed number of rounds when comparing the same number of learning
steps, keeping rollout length and slot count fixed and early stopping off.
Counting adds work, so a wall-clock budget can yield different round counts.

### How far back does a timeout matter?

Assume the episode ending in slot A started officially and use the original
`V(final_obs) = 6`: the differences `-3` and `-0.75` below illustrate exact
arithmetic and are not guaranteed for arbitrary float32 inputs.
Keep the rollout and critic
predictions fixed. Recompute GAE with zero continuation value only at
official-start truncations. Before normalisation, subtract the current
advantage from the recomputed one. At A's timeout the difference is
`1 - 4 = -3`. One decision earlier in the same episode and rollout it is
`0.5 × 0.5 × (-3) = -0.75`. Save the scaled reward before adding the
bootstrap: rounding can erase a small reward when the added value is large.

The diagnostic sums the differences, their absolute values and their
squares. It also counts **support** (each such timeout and the preceding
decisions in that episode within the rollout) and **nonzero differences**.
For the mean absolute change per decision, divide the absolute sum by all
slot steps in valid rounds. For the fraction of supported decisions that
changed, divide the nonzero count by support. A zero denominator leaves
the result undefined. One timeout can cover many decisions.

**Check `overflow_at` first.** Exceeding the retention limit (128 rounds
by default) clears the whole series and stops recording. Otherwise check
each round. The diagnostic requires CPU float32 tensors and allows 4,096
official-start truncations per round by default. Exceeding that limit,
using unsupported tensors or encountering non-finite results makes all
five measures unavailable for the round. Exclude its denominators too.
`no_events` means no official truncations; `zero_diff` means there were
some but no advantage changed.

A record means the targets were computed. The optimiser may never run.
These synthetic checks measure sensitivity on fixed samples;
they cannot tell us whether a driver would improve.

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
