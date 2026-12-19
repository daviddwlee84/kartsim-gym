# Check an R15 finish for automatic rescues

[Source-scale controls](source-scale.md) · [Wheel-contact probe](ground-loss.md) · [Reset causes](reset-cause.md)

A KartSim `finished` outcome answers whether the kart crossed the line. To
check whether it did so without an automatic section rescue, use
`just rescue-free`. This is a fixed offline audit, not a new evaluation suite.

## Reproduce the audit

Use the locked environment with torch, Node and the prepared JS workspace
at KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`. The private archives
under `runs/` are required: `fold-screen-a`, `r15-score`, `r15-scale-a`
(seeds 151 and 153), `r15-scale-b` (152), `r15-hard-151`, `r15-hard` (152),
`r15-hard-153`, `ground-loss-d` with its original bundle and working profile
link, and `reset-cause-b`. The command does not download or rebuild them.
Choose a fresh output directory each time.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_rescue_free.py tests/test_ground_loss.py tests/test_reset_cause.py
just rescue-free --out runs/rescue-free-local
```

The original Eight and Sixteen policies were trained from scratch for
5,242,880 decisions each. Use the final Sixteen actor exports, not a best
checkpoint. Only those actors have archived finishes in the four code 5–6
development directions. There is no new training, split change, reserve
access or attempt on a different road. Use one worker and a 180 CPU-second
ceiling including children. The shared control stops starting races at 75
CPU seconds. Child CPU is accounted on exit, so these checks are not hard
scheduler limits. Never score a partial directory.

## Validate a replay

1. Check `plan.json` for the archived input digests. The greedy summaries
   bind both the original rows and the plans containing the actor hashes.
   The stochastic plans must name the same weights. Only digest-matched actor
   bytes are loaded with `weights_only=True`.
2. Require an official JS start (seed 999, practice kart) on `china_R09`.
   Recreate the greedy choices for seed 153 and sampled choices for training
   seeds 151 (7110), 152 (7110, 7112, 7113) and 153 (7110, 7114, 7116).
   The numbers in parentheses seed action sampling, not the simulator.
   Match outcome, seconds, terminal progress, decision count, action file
   digest and every action exactly.
3. Replay the matched actions in the separate ground probe. Check observations
   and progress at KRL1 float32 precision, the physics clock and outcome every
   decision, including the terminal packet, and the exact finish time. Count
   changes in `car.rescues` across individual 16 ms physics ticks, excluding
   spawn. Wheel contact, height and ending code are not rescue indicators.
   No rescue is requested by the probe.
4. Require all eight rows in `summary.json`. Compare seed 152 by draw against
   the earlier reset ledger: **2, 2, 1** in the order above. A matching total
   alone is insufficient. The gate checks reproduction and counting, not that
   any particular number of finishes must be rescue-free.

## Interpret the two denominators

Read `groups.greedy` and `groups.stochastic` separately. Each covers two
arms, three training seeds and four directions (`mine_R05`, `china_R09`,
`desert_R03`, `ice_R02`). Greedy has one start per cell (24); stochastic
uses draws 7110–7117 per cell (192). Preserve the original finish fractions
**1/24** and **7/192**. Divide `rescue_free` and `assisted` by the same
respective start counts, not by the number of tapes. `rescues` counts events,
not races. The 23 and 185 nonfinishers retain their original outcomes but
have unresolved rescue counts in this audit. Never impute zero for them.

For a regression check, expect **0/24 rescue-free greedy finishes** and
**4/192 rescue-free stochastic finishes**. The greedy finish at seed 153
(292.112 s) had one rescue. The four zeroes are 151/7110 and 153/7110,
153/7114 and 153/7116. The three sampled finishes at seed 152 account for
all five stochastic rescues. Check by training seed as well as draw: 7110
alone does not identify a trajectory. The reference audit passed all eight
comparisons in 65.35 CPU seconds including child processes.

A positive count documents simulator assistance, not whether the kart would
have failed without it. A zero count does not rule out contact or establish
robust driving. The draws share actors and one successful direction; they
are not independent road tests or evidence of online performance.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
