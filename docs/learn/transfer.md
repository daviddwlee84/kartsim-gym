# Transfer: does practice on other tracks save time?

[Learning map](../learn/index.md) · Before this: [How PPO learns](ppo.md) · [Evaluating a driver](evaluation.md)

A driver learns to carry speed through wide bends. On a new track, it recognises the first bend and steers smoothly. Then it takes the same approach to a hairpin and hits the outside wall. Would it have learned to brake sooner if it had started from scratch?

**Transfer** means reusing experience from a source task to help on a target task. Here we copy a trained policy, the *parent*, and continue training its weights on the target. That step is called *fine-tuning*. If the inherited habit makes the target harder to learn than starting with random weights under matched conditions, that's **negative transfer**. One crash isn't enough to tell.

## Put two clocks on the experiment

First, race the parent before any target practice. This measures *zero-shot* performance. Then pick a pace threshold in advance and count training decisions until the first finish at or below it. Keep attempts that never get there in the report: record the budget spent and mark the threshold as missed. Check final finish rates too. A lucky fast race can hide an unreliable driver.

The [proposed transfer study](../research/transfer.md) uses blocks of `64 updates × 4 workers × 32 environments × 256 decisions = 2,097,152 decisions`. Which comparison answers your question?

- **Target practice:** give a four-track parent, a one-track parent and a randomly initialised driver one block each on the target. The two parents had equal pretraining budgets, so comparing them tests the value of source diversity.
- **Total training:** the four-track driver spent a block on sources first. Give another driver starting from scratch *both* blocks on the target. This tests what else that pretraining budget could buy.

Pair the training seeds and keep the **curriculum** fixed within each block. A curriculum schedules what the driver practises as learning progresses. KartSim's `kartsim` chain changes [reward presets](rewards.md) in order: `base`, `pace`, `polish`. If only one driver gets that progression, you can't separate its effect from the starting weights. Log warm-up, evaluation and elapsed time separately.

## Check what the driver kept

**Measured:** in [C1–C2](../index.md), four-track fine-tuning produced 31 finishes in 108 held-out races versus 15 for single-track fine-tuning. But `wkc_R04` accounted for 12 of the 16 extra finishes. Both groups started from the same trained policy. This suggests better performance on part of that test set, not faster learning on a fresh target.

To measure **retention**, rerun the parent and each specialist on the original tasks under identical conditions. Losing speed at home measures a different cost from learning the new hairpin slowly.

## Try it: when does reuse break even?

**Illustration, not a run.** Suppose pretraining costs 10 machine-hours. At equal pace and reliability, each new track costs 3 hours to adapt or 5 from scratch, including evaluation. Compare `10 + 3 × N` with `5 × N` for four, five and six tracks. You should get 22 vs 20, 25 vs 25, then 28 vs 30 hours. Five tracks repay the investment; six save time. If adaptation costs as much as scratch, reuse never repays that upfront cost.

For the underlying ideas, see [Bengio et al., Curriculum Learning](https://doi.org/10.1145/1553374.1553380) and [Cobbe et al., Quantifying Generalization in Reinforcement Learning](https://proceedings.mlr.press/v97/cobbe19a.html). If only one verified time matters, compare the cost of [searching a replay](search.md) instead.

**Measured example:** [Can the same driver adapt to a different kart without retraining?](../research/reverse-driving.md)

**Before training:** Would a reverse layout count as new if the original was used for diagnostics? Audit the [family split](../research/families.md) before comparing target practice.

**Freshness check:** why did we retire all four [scouting layouts](../research/road-scout.md), including the blocked one?

**First-trial test:** inspect [six unfamiliar layouts](../research/novel-roads.md) and the two blocked routes before interpreting the finish rate.

Before scaling to [sixteen sources](../research/road-diversity.md), distinguish [catalogue admission](../research/support-audit.md) from a verified driving result.

How does a [first visit within a familiar theme](../research/first-visits.md) differ from the final sealed test?
