# Does the contact cost transfer to unrelated rivals?

[Original contact study](contact-duels.md) · [Racecraft counters](racecraft-probe.md#reading-the-counters) · [Research queue](research-queue.md)

**Result: win ceiling, no pass advantage established.** Does the R12 cost-trained driver make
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

## Independent evaluation results

Every focal driver won and both cars finished all 48 races. All 12 paired
setups remain in every cell. The [scratch opponents](scratch-screen.md)
recorded solo Home times of 136.496 and 144.960 seconds. The speed gap
limits this test: no arm could improve on 12/12, and there were no draft bursts.

| Arm | Wins | Contacts | Following / behind | Clean passes | Clean retentions |
|---|---:|---:|---:|---:|---:|
| Own visible | 12/12 | 250 | 0/598 | 0/4 | 0/0 |
| Own masked | 12/12 | 267 | 0/635 | 1/5 | 0/0 |
| Cost visible | 12/12 | 253 | 21/512 | 0/4 | 1/1 |
| Cost masked | 12/12 | 284 | 21/484 | 0/3 | 1/1 |

`0/0` means no opportunity, not a zero conversion rate. Visible contact ticks
were tied at 115 against Single and increased from 135 to 138 against Eight.
Cost-visible had no clean challenge against Eight; Own-visible had one. The
contact benefit did not transfer, and the passing comparison is underexposed.
Do not infer defensive skill from one retention. Match opponents by independent
solo pace before another evaluation, without selecting by duel results.

## Post-hoc: create a closing opportunity

To reduce the win ceiling, hold only the focal kart neutral for 16, 32 or
48 decisions (0.512, 1.024 or 1.536 s). Then let the home expert drive until
the first [closing setup](racecraft-probe.md#reading-the-counters), checking
only frames already observed, before decision 600. Each scratch rival drives
normally throughout. Cross both rival identities and grids. Do not substitute
a new duration if no encounter occurs. This is a controlled handicap, not
normal-start performance.

Six of 12 setups triggered (two against Single and four against Eight).
Replay the same two-car history for all six R12 adapters with visible,
presence-only or fully masked peer observations. Verify the full observable
prefix and score the next 96 decisions. There were 108 branches but only six
unique starting histories. For **each** reward × peer condition there were
3/6 clean passes against Single and 6/12 against Eight. The latter included
six interrupted windows counted as failures. All 36 adapter × setup triples
had identical pass, contact and interruption outcomes across peer inputs.
This tests sensitivity at the selected forks, not whether every command was
identical or whether a different policy could learn racecraft.

```bash
just head-start --study runs/scratch-pair --out runs/head-start
```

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
