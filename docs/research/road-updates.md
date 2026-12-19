# Does a smaller PPO update preserve coverage?

[Road diversity](road-diversity.md) · [Selection audit](selection-audit.md) · [Experiment queue](research-queue.md)

## Protocol

From the same compact eight-track parent (`36b5a5e11e98`), train three arms
per seed (91 and 92). Vary **one** factor relative to the control. Base
learning rate and entropy coefficient are 0.0001 and 0.01. Slow changes only
the base learning rate to 0.00003; Quiet changes only the entropy coefficient
to 0.002. Keep the race curriculum and its stage multipliers, reset schedule,
Adam, 16 training layouts, balanced worker counts, initial normalization,
transfer controls and disabled early KL stopping fixed. No tuning on the reserve.

Per arm: strict native, 16 workers × 4 slots, 150 warm-up decisions per slot,
128 steps × 64 rounds = 524,288 training decisions, 32,768 per training road.
Score `last.pt` only. Never mix the native trainer's home evaluations with
the local JS comparison. Two paired seeds are a screen, not confirmation.

Score every final policy and parent on the same local JS workspace: 5 old
and 11 later [development roads](first-visits.md) as the primary panel,
8 added training roads as a retention diagnostic, and the home finish as a
separate guardrail. All are exposed. Use the same stock kart 0, official
starts, deterministic feedback and seed 999. Report every parent finish
lost alongside new gains. To advance, improve primary coverage relative to
control on both seeds, lose no additional parent finishes and retain home.

## Results: neither change clears both seeds

The parent completed 4/16 development and 2/8 added training roads, and
finished home in 109.536 s. Gains and losses below are relative to the parent
on the 16 development roads only. The comparison for promotion is against
the same-seed control, not against the other seed.

| Seed | Arm | Development / 16 | Gained | Lost | Added / 8 | Home (s) |
|---|---|---:|---:|---:|---:|---:|
| 91 | Control | 6 | 3 | 1 | 1 | 118.448 |
| 91 | Slow | 6 | 3 | 1 | 1 | 111.824 |
| 91 | Quiet | 3 | 1 | 2 | 2 | 118.688 |
| 92 | Control | 1 | 0 | 3 | 0 | 111.616 |
| 92 | Slow | 3 | 0 | 1 | 1 | 111.168 |
| 92 | Quiet | 4 | 1 | 1 | 2 | DNF |

Slow improved over control on one seed and tied the other. Its seed-91
finish on `village_R05` (164.704 s, 5,147 decisions) is notable because all
seven earlier drivers failed there. But it lost `wkc_R02`, while Control
lost `mine_R04`. Seed 92 Slow gained no roads; its advantage was retention.
Quiet retained both previously solved added roads on both seeds, but seed 92
failed home at 2,327.646 m (`noProgress`). Do not promote either recipe.
Test preservation during training, not just selection by total finishes.

**Audit.** 3,145,728 training decisions across six arms. Both jobs returned
success markers. Input and final checkpoint digests, per-road budgets and
all 11 prior parent controls matched. The local panel included 175 starts:
42 finishes verified by complete JS action replay, 96 `noProgress`, 26 `stuck`,
11 `fell`. Summary SHA256
`b47799c5ae23751bcceb5279d6fdad0910be5e45433003a0b665ac5a8ea36406`.
The two successful wrappers took 630.9 and 761.1 seconds in parallel, including
setup and transfers. They are not two independent evaluations of fresh roads.

## Reproduce

On pin `6c631c8`, use a prepared native workspace with the 21 R6 layouts,
the trusted compact parent and two fresh output directories. For scoring,
supply the [original first-visit workspace and reports](first-visits.md).

```bash
just road-updates --init "$GENERALIST" --seed 91 --out runs/update-91
just road-updates --init "$GENERALIST" --seed 92 --out runs/update-92
just score-updates --init "$GENERALIST" --studies runs/update-91 runs/update-92 --visits runs/first-visits-b --out runs/update-score
```

Two initial remote setups attempted to prepare all 32 tracks and stopped
before training at `china_R06` with `load-error:ENOENT`. This is an input
availability failure, not a DNF or evidence that the road cannot be driven.
The replacement protocol separates native training and JS evaluation on
the full panel, with matching track digests, rather than dropping that road.
