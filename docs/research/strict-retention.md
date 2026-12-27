# Did the same roads improve across continuation seeds?

[Rescue-cost experiment](rescue-incentive.md) · [Zero-rescue coverage](rescue-coverage.md) · [Research queue](research-queue.md)

**Only `china_R04_rvs` gained a zero-rescue finish in all three pairs.** Raising
the rescue charge increased the number of directions that all three actors
finished, but reduced both the number any actor finished and the total number
of finishes. The [original decision](rescue-incentive.md#results) stands: keep
the 2.5 metre charge.

## Three questions, three denominators

Use the same Eight 143 parent and the six final R22 continuations (seeds 221,
222 and 223). A strict finish requires crossing the line with zero automatic
section rescues. This analysis reuses the original 354 starts, not a new test.

| Strict endpoint | Original cost | 10 metre cost |
|---|---:|---:|
| Directions finished by all three seeds | 17/59 | 21/59 |
| Directions finished by at least one seed | 33/59 | 29/59 |
| Finishes across all seed-direction pairs | 76/177 | 73/177 |

Six directions entered the all-three set: `china_R04`, `china_R04_rvs`,
`fairy_R03`, `village_I02_rvs`, `village_R08` and `wkc_R01`. Two left it:
`wkc_R07` and `wkc_R09`. Five of the six entries were already finished by
two control seeds. Counting all six as unanimous gains would be incorrect.

The union gained `china_R04_rvs` and `forest_R06` but lost `brodi_R02`,
`factory_R02`, `moonhill_R04`, `northeu_R02`, `northeu_R03` and `xyy_R01`.
A union assumes perfect driver selection, not one deployable driver.

### How many seeds finished each direction?

The control is the original-cost continuation of Eight 143. Count each
direction once per arm by how many of its three seeds finished strictly.

| Rescue cost | 0 seeds | 1 seed | 2 seeds | 3 seeds | At least 2 seeds |
|---|---:|---:|---:|---:|---:|
| 2.5 m | 26 | 7 | 9 | 17 | 26/59 |
| 10 m | 30 | 6 | 2 | 21 | 23/59 |

Subtract the number of directions finished by any seed from the total
strict finishes. This counts each two-seed direction once and each
three-seed direction twice. The distributions alone cannot identify which
directions moved between categories.

## Pair each direction before counting

For every seed and direction subtract the original binary strict outcome
from the higher-cost outcome. Mark **mixed** first if the three differences
include both signs, even when two seeds agree. Otherwise count nonzero signs.
A zero means equal binary outcomes, not necessarily identical trajectories.

| Change across seeds | Directions |
|---|---:|
| No paired changes | 39 |
| Gain in one / two / three, no losses | 6 / 0 / 1 |
| Loss in one / two / three, no gains | 7 / 2 / 0 |
| Both gains and losses | 4 |

`brodi_R02` and `wkc_R07` lost finishes for seeds 221 and 223. The mixed
directions were `china_R02_rvs`, `china_R12`, `factory_R03` and `village_R14`.
Thus the 13 gain events and 16 loss events in R22 are not 29 distinct roads.
The shared parent, repeated development layouts and small seed count preclude
a general conclusion about rescue penalties or an unseen family.

## Reproduce offline

Use the pinned R22 JS workspace, verified aggregate, `r22-score` files and
tapes, and the `r22-cost-a` and `r22-cost-b` training exports under `runs/`.
Check all six export identities, worker evidence, registrations, measured
finishes and paired fold scores. There is no training, new driving, additional
track selection or reserve access. Use a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_strict_retention.py
just strict-retention --out runs/strict-retention-local
```

The original recount produced summary SHA256
`10c31df6832b15d23b4e475798a97fdb2f8bc7e976050f3fcdb8a9bfa7e84b30`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
