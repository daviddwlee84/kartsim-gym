# Does the contact cost transfer to unrelated rivals?

[Original contact study](contact-duels.md) · [Racecraft counters](racecraft-probe.md#reading-the-counters) · [Research queue](research-queue.md)

**Status: proposed, before scoring.** Does the R12 cost-trained driver make
fewer contacts and convert more clean passes without giving away wins against
rivals that did not descend from the home expert? Only the rivals are new.
`village_R01` is a training road for both sides, not a held-out layout.

## Frozen inputs

- Reuse the six final **visible-trained** R12 adapters. Each of seeds 121,
  122 and 123 pairs own progress with own progress minus 0.05 per new pair
  contact tick. Same frozen home parent (`22229567…`), training rival
  (`6641c1ff…`), 128 × 128 active decisions and 512 updates per adapter.
  No new learner updates, weight selection or blind-trained replacements.
- Take both final solo PPO policies from `scratch-pair-v1`: `single` (seed
  141, home only) and `eight` (142, equal shares of `road_diversity.BASE`,
  including home). Each starts without a checkpoint and trains for 128 rounds,
  5,242,880 decisions. Neither trained against these adapters. These are two
  individual opponents, **not** a causal contrast of training grid sizes or
  road counts: the seeds also differ.
- Require the same KartSim pin (`6c631c8…`) and all eight local track hashes.
  Check the scratch plan, budgets, per-track counts and both file digests per
  rival. Use only the flat `actor.pt` tensors for inference; hash `last.pt`
  without loading it. Reject declared parents, reused panel digests and actor
  copies of the parent or one another. This checks recorded lineage, not proof
  against an incorrectly labelled export. Verify the R12 plans, training
  summaries, fixed final hashes, embedded settings and frozen base tensors.

## Schedule and denominators

Run deterministic CPU policies with the JS two-kart environment, collisions and
slipstream on, reset seed 999 every time. Swap starting slots 0 and 1. Cross
three training seeds × two rewards × two observation modes × two rivals × two
slots = **48 races**. For each adapter compare normal vision with its own peer
mask zeroed at inference. Keep the rival unchanged and measure the true geometry
in both modes. No evaluation penalty, restarts, extra opponents or tuning.

1. Report each reward × mode over 12 starts, then by rival (six) and by seed
   (four). Keep cumulative pair-contact ticks and both DNF counts over **all**
   starts. Count wins and ties only when both finish; divide wins by those
   races. Flag a win ceiling when all eligible races are wins, and give the
   remaining possible wins. No eligible race means no rate, not a ceiling.
2. For behavior, match `(training seed, rival, slot)` across **all four**
   reward × mode arms. If either car retires anywhere, drop that setup from
   every behavioral denominator. Report the common count and contact ticks
   on this subset too. The setups match; the opportunities need not.
3. Use the original `racecraft_probe.measure` windows: 16 moving decisions
   closing by at least 1 m at a 5–20 m gap, then 96 moving decisions to score.
   Separate short and interrupted windows. Count passes from behind and lead
   retentions from ahead, with successes and opportunities both overall and
   restricted to windows with no new contact ticks. Clean rate is clean
   successes / clean scored opportunities; zero opportunities gives `null`.
   Also count jointly active and moving-behind decisions, sustained aligned
   following decisions and bouts, and actual draft bursts. Following alone
   does not establish intentional drafting.

**Decision rule.** Compare contact-visible against own-visible. Require fewer
all-start contact ticks, more clean passes and a higher clean conversion rate,
without a lower two-finisher win rate or additional DNFs. Check each rival
separately before claiming transfer across both; a pooled gain alone does not
suffice. Missing clean opportunities or no eligible wins denominator leaves
that comparison unresolved. A saturated win panel cannot establish better
winning ability. Inspect retention, drafting, seed concentration and the two
masked controls before attributing a difference to peer information. These
are repeated deterministic matchups, not 48 independent samples.

## Reproduce after training

Use a prepared local workspace and the original `runs/r12-contact-a/out`
(seeds 121 and 123) and `runs/r12-contact-b/out` (122) trees. Under each
`seed-N/{own,contact}` keep `plan.json` and `N-visible/{summary.json,last.pt}`.
The scratch study needs `plan.json`, `summary.json`, and each rival's
`actor.pt`, `last.pt` and PPO `summary.json`. `--init` defaults to
`runs/r2-state-a-send/init.pt` and can relocate only the same parent.

```bash
OMP_NUM_THREADS=1 just independent-duels --study runs/scratch-pair --out runs/independent-duels
```

Use a new output directory. Keep `summary.json` (provenance, race rows and
aggregate, seed and rival breakdowns) and all weights under `runs/`, outside Git.
