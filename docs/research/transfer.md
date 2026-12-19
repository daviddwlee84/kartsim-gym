# Does a general driver learn a new track faster?

[Research log](../index.md) · **Preregistration draft. No runs or results yet.**

C1–C2 compared fine-tuning on different source tracks, not learning a new target. C3–C5 used one training seed. Neither tells us whether a general driver saves enough practice to justify pretraining. Test three claims separately: driving without practice, learning a specialist, and finding a faster replay.

## Freeze the split before training

Use [difficulty-stratified grouped folds](difficulty.md) for development if the training budget permits. The final sealed test is not a validation fold.

Group each layout with its reverse, aliases and close variants sharing the same route. Check track hashes **and** route overlap; different hashes do not prove independence. Audit all ancestor manifests, training, benchmark, diagnostic, search and human inspection logs. Exclude uncertain families from fresh data.

- **Source:** freeze four distinct families from the previous eight-track pool, one layout each. Designate the first as the single-source control.
- **Development:** reserve the entire `village_R01` family (C6 adapted on `village_R01_rvs`), `village_R12` (repeated inspection), `china_R07`, `wkc_R04` and all other previously explored non-source families. Use these only for protocol checks and regression tests.
- **Fresh:** reserve four new target families for adaptation and four different families for a sealed generalisation test, one layout each. Never adapt or search on the sealed set. A target is unseen only before its first exposure; restart every target from its own copy of the parent.

Freeze the family map, IDs, hashes, exclusions, simulator pin, settings and seed lists in a manifest. Stop on overlap, missing provenance or insufficient families. If a sealed result informs a change, move that family to development and register a fresh test before rerunning.

## Match the training budgets

Pair seeds 1, 2 and 3 across arms. A block is 64 native PPO updates × 4 workers × 32 environments × 256 steps = **2,097,152 training decisions**. Use the same `kartsim` curriculum per block, 82 observations, default kart, assistance, starts, optimiser settings and worker layout. No early stopping. Train all parents from random weights, not historical checkpoints.

| Arm | First block | Second block |
|---|---|---|
| General | Four sources, equal decisions | Target |
| One-track | First source only | Target |
| Scratch | None | Target from random weights |
| Long scratch | Target from random weights | Same target |

General vs one-track isolates source diversity at equal cost. Scratch matches target practice only. Long scratch matches the full two-block training budget for one target. Reuse each source parent across targets, never a specialist. At block boundaries load `last.pt` including normalisation and return statistics, reset Adam and use the same second-block seed across arms. Never select by home `best.pt`.

**Runner prerequisite:** the opt-in `ppo.train(args, transfer_controls=True)` now matches the first 150 warm-up steps per environment, preserves loaded normalisation, isolates evaluation RNG and saves `round-0008.pt` and subsequent eight-round snapshots. `just test tests/test_transfer_controls.py` exercises this on short blocks. This is not the four-arm study: [layout review](families.md), independent pace references and the complete paired schedule are still required. Without the option, scratch normally gets 150 extra warm-up steps per environment. Run the same seeded warm-up and reset in every block (19,200 additional decisions); initialise statistics only for random starts. Isolate evaluation RNG. Check actual per-track totals and log warm-up, evaluation, search, replay and elapsed cost separately. Equal training decisions do not imply equal runtime.

## Score each objective independently

1. **General driver.** After locking all checkpoints, run benchmark v1 `official`, `random-start`, `flying-start` and `sticky-actions` on sealed layouts with identical task seeds. Compare source parents before adaptation and report each specialist's change from its parent. Also rerun the original suite for regression only. Report finish rates by task; require higher average official completion than one-track without lower disturbed completion to advance the general driver.
2. **Specialist (primary).** At target update 0 and every 8 updates, run one deterministic official race (seed 999). Freeze a pace cutoff in seconds per layout from an independent reference before seeing any arm's times. Record target decisions and elapsed time to first finish and first finish at or below cutoff. Count both target blocks for long scratch. At the final checkpoint report deterministic time and v1 official finish rate (17 races). Timeouts and other non-finishes are failures. Right-censor unmet milestones at budget; report hit counts and mean decisions capped at budget, never a finishers-only learning curve.
3. **Record search.** Start from every final deterministic sequence, including unfinished attempts. Compare against its own unedited replay. Use native `search` with `--tail open`, one worker, 16 slots, paired training seed as search seed and exactly 1,024 candidate evaluations, including abandoned candidates. Keep mutation settings fixed. A binding wall limit invalidates the budget comparison; rerun the whole pair with a higher safety limit. Require fresh JS replay of initial and best sequences under identical rules. Count no verified finish as failure; report verified finish rate, best times and paired gains where both finish. A faster replay is not a better feedback policy.

Average paired differences across seeds within each family, then weight families equally. Show every family and seed; episodes are not independent replications. Advance general pretraining for specialisation only if it reaches pace in fewer capped decisions than both equal-practice controls without reducing pace-hit or final finish rates. Claim a single-target cost advantage only if it also beats long scratch on time to pace including pretraining at equal reliability. Prefer it for search only if it retains every verified finish of the three controls and lowers mean verified time against each on common finishes. No common finishes means no speed comparison. Otherwise report the trade-off or an inconclusive comparison. Small panels and one source choice limit generalisation.

## When does reuse pay?

For equal pace and reliability, let `P` be one parent's training cost and `A` and `S` the per-target costs to criterion with adaptation and scratch, including evaluations and any required search. Use one hardware and cost unit. Compare `P + N × A` with `N × S`. Break-even is `ceil(P / (S - A))` targets if `S > A`; otherwise there is no saving. Do not infer uncensored costs from missed thresholds.

**Hypothetical only:** at 12 machine-hours upfront, 2 per adapted target and 5 from scratch, four targets tie at 20 hours. Savings begin at five.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
- [11 · Transfer](../learn/transfer.md)
- [12 · TAS and search](../learn/search.md)
<!-- related-lessons:end -->
