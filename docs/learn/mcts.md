# Monte Carlo tree search for a faster tape

[Learning map](index.md) · [Local search](search.md) · [Reward units](rewards.md) · [Measured edit experiment](../research/tape-tree.md)

A completed run gives us a reference and a safe fallback. Can we combine
small changes even when none is faster on its own? This is a different
question from training a [PPO driver](ppo.md) that reacts to traffic.

## Why start from a driver?

A 3,167-decision run with 96 choices at every step has roughly 10^6,278
fixed-length input strings. Many are equivalent or useless. That number is
not a lower bound on the work needed to find a fast run, but it explains
why blindly sampling *complete* runs is an unhelpful baseline. A trusted
human or neural demonstration can give a feasible starting trajectory.
It need not be a policy. Editing a specific tape does not require RL.

## Four operations in one simulation

1. **Select.** A node records the edits already chosen. Pick a child by its
   mean return plus `sqrt(2 * log(parent visits) / child visits)`. This is
   UCT: a good mean attracts trials, but rarely visited branches get a bonus.
2. **Expand.** Try an unvisited edit for the next time block. Keep the
   original command pattern as one legal choice.
3. **Roll out.** Sample the remaining edits uniformly and run the resulting
   commands from the real start. The 82 observations are not a restorable
   physics state. Replaying the fixed prefix costs time but avoids pretending
   that two similar observations necessarily have the same future.
4. **Back up.** Add the same sampled scalar outcome and one visit to every
   selected node. There is no gradient update or opponent in this tree.

This is a tree of *edits*, not online steering. Different starting tapes or
karts require a new evaluation. A policy prior, value network or policy-driven
tail is optional; none is used in this pilot.

## Where reward and penalties enter

Let `T0` be the original finish in milliseconds, `T` the new finish and
`R - R0` the raw simulator reward difference over the edited suffix. Count
only rewards before termination, not the auto-reset episode. The time-only
utility is `P = 0.5 + 0.5 * tanh((T0 - T) / 64)` on a finish, or `-1` on a
failure or cutoff. The shaped arm backs up:

```text
U = 0.75 * P + 0.25 * tanh((R - R0) / 5)
```

These scales are pilot choices, not learned constants. A failure cannot
outscore a finish even at the reward extremes. The [official evaluation
rules](rewards.md) apply: step rewards include progress and contact costs,
not all PPO training-only bonuses. The time term is essential because two
finishing runs may cover nearly the same distance at different speeds.

**Which score decides the record?** Only a faster complete race can replace
the incumbent. A reward-rich but slower route can influence what the tree
explores, never the final time. Independently replay the action file and
check its exported input events.

## Exercise

If each of six proposed edits alone fails to improve a finish, should a
search discard all combinations? [The subset test](../research/tape-tree.md#remove-edits-before-trusting-the-explanation)
shows why not. Conversely, a faster tree result on one seed is not evidence
of a better search algorithm. Compare identical starting states, edit spaces,
rollout budgets and random seeds, and include a random baseline.

Further reading: Kocsis and Szepesvári, [Bandit Based Monte-Carlo Planning](https://doi.org/10.1007/11871842_29) (2006).
