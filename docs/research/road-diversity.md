# Does doubling the road set help?

[Research log](../index.md) · [Earlier comparison](round-two.md) · [Support audit](support-audit.md)

**Development protocol.** Widening the [PPO network](ppo-scaling.md) did not
clear either Village bottleneck. Instead of more parameters, spend the same
number of decisions on a broader set of roads. Do not open the 114 reserved
candidates to choose a recipe.

## Freeze the comparison

Start both arms from the same [eight-track generalist](robust-training.md),
compact SHA256 `36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`.
Keep the baseline sources. Add the first eight runnable layouts from the two
completed scouts in their original order: `beach_R01`, `castle_R01`,
`factory_R01`, `gold_R01`, `jurassic_R01`, `mechanic_R01`, `mine_R01` and
`moonhill_R01`. None is fresh. Score these eight separately: they measure
adaptation in the larger arm. Prior failures count; do not replace a road
if the native engine or asset setup fails.

**Primary:** number of full official finishes across the four v1 development
layouts plus the ninth runnable scout, `northeu_R01`. These are the same
five rows for the initial checkpoint and both reloaded final checkpoints.
**Secondary:** home retention, common-finish times, progress within each
failed layout, and coverage of the eight added sources. This is not a test
of model selection on an unseen theme; one test road reverses a source.

## Budget and reproduction

Use pinned native physics, stock kart 0, standard individual rules, default
assistance, 16 workers × 4 slots × 128 decisions × 64 rounds = **524,288
training decisions per arm** plus 9,600 warm-up decisions. Both use `race`,
learning rate 0.0001, no KL early stop, fresh Adam, seed 51. Each old source
gets 65,536 decisions in the smaller arm vs 32,768 in the larger arm.
Use greedy official evaluation, seed 999. Prepare all 21 tracks first.

```bash
just road-diversity --init "$GENERALIST" --out runs/diversity --seed 51 --rounds 64
```

`plan.json` records the pin, source assignments and track hashes before the
first policy run. Read `summary.json` only after both arms finish. Do not
advance from one seed directly to the [sealed coverage test](coverage-registry.md).

## Seed 51: longer progress, no extra finish

The initial model and **both** continuations finished 2/5 on the common
development panel. Only China R07 and WKC R04 finished. The broader arm
passed the first Village R12 bottleneck but stopped around 3.2 km. Neither
arm improved the parent's home time. Metres mean non-finish, seconds mean
finish. Compare progress only within each row.

| Evaluation layout | Parent | Eight | Sixteen |
|---|---:|---:|---:|
| Home (separate retention test) | 109.536 s | 115.408 s | 110.592 s |
| `village_R01_rvs` | 332.15 m | 336.87 m | 332.21 m |
| `village_R12` | 227.08 m | 226.04 m | 3,202.25 m |
| `china_R07` | 138.928 s | 137.712 s | 144.128 s |
| `wkc_R04` | 138.192 s | 143.056 s | 150.880 s |
| `northeu_R01` | 326.70 m | 189.04 m | 1,917.58 m |

| Additional practice layouts | Parent | Eight | Sixteen (trained here) |
|---|---:|---:|---:|
| `beach_R01` | 3,374.97 m | 3,431.95 m | 3,375.17 m |
| `castle_R01` | 1,929.00 m | 2,038.44 m | 1,922.78 m |
| `factory_R01` | 3,464.91 m | 985.13 m | 900.57 m |
| `gold_R01` | 144.912 s | 143.984 s | 3,566.52 m |
| `jurassic_R01` | 572.64 m | 576.43 m | 1,877.94 m |
| `mechanic_R01` | 158.432 s | 161.280 s | 153.984 s |
| `mine_R01` | 953.67 m | 1,102.35 m | 2,138.35 m |
| `moonhill_R01` | 2,853.35 m | 1,070.71 m | 2,853.51 m |

The sixteen-road arm lost `gold_R01` despite practising it (1/8 vs 2/8 for
both other policies on added layouts). A short continuation on one seed
cannot distinguish forgetting, insufficient practice per layout and sampling
variation. A follow-up must check retention, not just progress at a hard bend.

The 21 track digests were distinct. Final checkpoint SHA256 prefixes were
`df79e0f147a7` and `40affed1c95d`. Both had finite tensors and finite KL,
entropy and value loss across all 64 rounds. Three eight-track rounds had
no completed training episode, hence no mean terminal progress. Trainer wall
times were 115.193 and 118.205 seconds; the complete Colab CPU job took
736.2 seconds including setup and evaluation. A previous VM disconnected
before upload and contributed no training data.

<!-- related-lessons:begin -->
## Related lessons

- [11 · Transfer](../learn/transfer.md)
<!-- related-lessons:end -->
