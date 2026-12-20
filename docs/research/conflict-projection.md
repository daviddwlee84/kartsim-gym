# Can we keep useful gradients from other roads?

[Imitation learning](../learn/imitation.md) · [Fixed target exposure](matched-target-dose.md) · [Quarter-weight gradients](auxiliary-weight.md)

## Question

Reducing the weight of the five other roads improved imitation on
`village_R03` without producing a strict target finish. But that change
shrinks useful updates as well as conflicting ones. What if we remove only
the component that opposes the target gradient?

## One change before Adam

Let `m` be the gradient of the six-road mean loss over all actor parameters.
Compute `t` from the last 40 examples in the **same forward pass**, weighting
their mean loss by 40/240. The other five roads contribute `a = m − t`.

- If `dot(a, t) >= 0`, pass `m` to Adam unchanged. This includes a zero target gradient.
- Otherwise pass `m − dot(a, t) / dot(t, t) × t`. Use one dot product over
  the full actor, not one per layer or per road.

For example, `t = (1, 0)` and `a = (−2, 3)` give `m = (−1, 3)`. Removing
only the opposing component leaves `(1, 3)`. The second coordinate still
learns from the other roads. This is a one-sided projection, not a guarantee
that loss decreases: Adam also uses past gradients and rescales coordinates.
The intervention can change gradient magnitude as well as direction.

## Matched driving test

Use the R28 width-256 initialization for each seed (281–283), with no parent
checkpoint. Match normalization, all sampled indices and all 1,024 Adam steps
at 0.0003. Both arms see 40,960 target and 204,800 auxiliary draws per seed.
Verify every mixed control tensor against R28 before scoring. Test only the
final weights, on the **six training roads**, not new development or reserved
roads. Use JS `6c631c8`, kart 0 and reset seed 999. Reproduce all 18 mixed
controls and replay all finishes on the unmodified JS simulator.

Each seed must gain a zero-rescue autonomous finish on the target **without
losing any previously strict road**. A replacement win elsewhere cannot cancel
a loss. Neither a lower KL on the teacher trajectory nor frequent gradient
conflicts count as a driving gain.

## Results

**One new target finish, no net gain in strict coverage.** All 18 controls
matched R28. The projected student with seed 281 drove `village_R03` in
121.712 s without rescue, but stopped making progress on `desert_R02`.
None of the three pairs passed the full gate.

| Seed | Conflicts / 1,024 | Target KL, mixed → projected | Joint misses / 3,839 | Strict target | Other strict / 5 |
|---|---:|---:|---:|---:|---:|
| 281 | 974 | 0.024059 → 0.018985 | 1,537 → 1,428 | 0 → 1 | 4 → 4 |
| 282 | 968 | 0.024495 → 0.019453 | 1,574 → 1,443 | 0 → 0 | 5 → 5 |
| 283 | 966 | 0.024509 → 0.019194 | 1,569 → 1,434 | 0 → 0 | 5 → 4 |

Joint misses count teacher states with any greedy head different. All three
students improved on these recorded states. But seed 282 stopped making
progress after just 270 decisions on the target, down from 3,789 in the
control. All five failed target starts ended in `noProgress`.

- Seed 281 traded a strict `desert_R02` finish for a strict `forest_R05`
  finish. Its mixed control needed a rescue on `forest_R05`.
- Seed 283 kept a finish on `forest_R05` but now needed one rescue.
- The five other roads fell from 14/15 to 13/15 strict. Across all six,
  ordinary finishes stayed at 15/18 and strict finishes at 14/18 per arm.
  All 30 finishes matched stock replay. There were six `noProgress` runs,
  including one rescued mixed target run for seed 282.

**Decision:** retain the mixed baseline. Projection changed 2,908 of 3,072
updates. Frequent opposition did not predict which student would finish.
The next test should protect the baseline's actions on the other five roads
using training observations only. No evaluation trajectory should become a
training label. This is a proposal, not evidence of transfer.

The study used 142.66 CPU seconds including children. Local summary SHA256:
`3717f630734ff224abb792d92e1154bf71a982a971025da92c51c7ce299089e7`.

## Reproduce offline

Use the verified teacher bank and the private R28 checkpoints, draw digests
and prepared JS workspace from the [matched comparison](matched-target-dose.md).
Use a fresh output directory, one Torch thread and a 420 CPU-second limit
including children. No remote compute is required.

```bash
just test tests/test_conflict_projection.py tests/test_matched_target_dose.py
just conflict-projection --out runs/conflict-projection-local
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
