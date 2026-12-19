# Do two scratch drivers cover the same roads?

[Fold-drive panel](fold-drive.md) · [Split audit](fold-audit.md) · [Research log](../index.md)

**Status: protocol only.** Does the eight-road driver finish more directions
without reducing coverage on its weakest fold? Compare two final policies,
not the historical fold-drive scores. This is an exposed development panel,
not a new blind test or a way to select a training checkpoint.

## Inputs fixed before scoring

Both PPO runs start from scratch (`parent: null`). Each gets 128 updates of
8 workers × 20 environments × 256 decisions, or 5,242,880 decisions. The
`single` driver (training seed 141) practices only Home (`village_R01`). The
`eight` driver (seed 142) gets 655,360 decisions on each of the eight
`road_diversity.BASE` tracks, including Home. The scoring keys `parent` and
`candidate` mean `single` and `eight` respectively, **not** ancestry.

Check the `scratch-pair-v1` plan, both PPO budgets by track and both final
checkpoint and actor digests against the study summary. Hash `last.pt` only;
load the flat `actor.pt` state dictionaries with `weights_only=True` on CPU.
No best checkpoint, adaptation, search, route-specific policy or retry.

Use the [revised fold-drive registration](fold-drive.md#reproduce) and its
screened JS workspace at KartSim `6c631c8`. Check the pin, server, screen and
plan digests. Match all eight training tracks to the screen history and local
track bytes. Reject any source ID or byte overlap with the 59 directions.
Keep the registered geometry grouping, including the merged village proxy;
the whole-loop screen cannot rule out shared corners. Do not access reserved
roads or substitute failed directions.

## Scoring and interpretation

One deterministic official JS start per driver and direction, stock kart 0,
seed 999, one CPU thread. Run Home separately for each driver as an in-training
diagnostic only. Replay **every** finish, including Home, requiring identical
actions, outcome and time. A DNF counts as zero. A backend failure, incomplete
or duplicate grid, changed input or replay mismatch invalidates the comparison.

- **Primary:** average binary finishes within each proxy, average proxies equally
  within each of five folds, then take each driver's minimum fold mean.
- **Secondary:** average all 51 proxy means equally and report unweighted
  finishes out of 59, with gained and lost directions. Report differences as
  `eight` minus `single`. Home never enters these denominators.
- More directions with no weakest-fold decline motivates a matched-seed
  replication. Otherwise report the tie, loss or trade-off; do not substitute
  Home or the pooled score for the primary measure. Training seeds differ and
  there is only one run per arm, so this cannot isolate a causal effect of
  training grid size.

## Reproduce after training

Use a completed local scratch study and a new output directory. Keep plans,
rows, summaries, checkpoints and action archives under `runs/`, outside Git.

```bash
just fresh-driver --out "$STUDY"
just fresh-score --study "$STUDY" --screened runs/fold-screen-a --baseline runs/fold-drive-a --out runs/fresh-score-a
```
