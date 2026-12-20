# Can a student finish Village R03 by training on that road alone?

[Mixed students](source-width.md) · [Demonstrations](teacher-disagreement.md) · [Imitation and KL](../learn/imitation.md)

**Two of three specialists finished without rescue, up from zero of three
mixed students. The all-seed requirement failed.** Seed 281 made the fewest
joint action errors of the three specialists on the recorded states, yet it
was the only one that did not finish. Better imitation on the demonstration
is not a substitute for driving the road autonomously.

## What changed in R29?

Both arms use the same 3,839 pre-action states and teacher logits from the
verified Sixteen 151 demonstration on `village_R03`. The mixed arm also
trains on five Eight 141 demonstrations. This is a **training road** in both
arms. Only this road was driven; no new or held-out roads were evaluated.

- Reuse the original [R28](source-width.md) width-256 checkpoints, not a new
  baseline or a parent for fine-tuning. Pair each with a fresh specialist
  using the same `source_width.fit` initialization and Torch seed (281, 282,
  283). Both have two width-256 hidden layers and 90,381 actor parameters.
  Normalize once on **all 30,332 states from all six roads**, in the same
  order, even for the specialist. Check that the normalization buffers and
  untouched critic match exactly within each pair.
- Both arms optimize only the actor with Adam at 0.0003 for 1,024 updates
  of 240 examples, sampled with replacement. Reconstruct the R28 draws
  (generator seed 28,000 + training seed) and verify their SHA256. Keep the
  exact 40 target draws per batch and replace the other 200 with new uniform
  draws from that same target demonstration (29,000 + training seed).
  This matches total work in examples and updates, **not target exposure**:
  40,960 versus 245,760 target draws per seed, **6×** as many, with no new
  target states or labels.
- Freeze all three new checkpoints before scoring. Compute mean
  KL(teacher || student) over the full target training trajectory and five
  equally weighted action heads. A joint miss means any greedy head differs.
  Recompute the mixed metrics and rerun each mixed race; require exact
  agreement with R28, including outcome, decisions, time and rescue count.
- Drive greedily from the official start on JS `6c631c8`, kart 0, reset 999,
  without teacher actions. Count actual simulator rescue events on every
  race. Replay every finish on stock JS and require identical actions, time,
  progress and outcome. **Gate:** gain a strict finish (finished, verified,
  zero rescues) over the mixed control in every pair. KL is descriptive only.

## Paired results

All arrows show mixed → target-only. Times are simulated seconds.

| Seed | Target training KL | Joint misses / 3,839 | Decisions | Rescues | Autonomous outcome |
|---|---:|---:|---:|---:|---|
| 281 | 0.024059 → 0.000480 | 1,537 → 221 | 3,720 → 3,436 | 0 → 0 | `noProgress` → `noProgress` |
| 282 | 0.024495 → 0.000471 | 1,574 → 249 | 3,789 → 3,851 | 1 → 0 | `noProgress` → 123.232 s |
| 283 | 0.024509 → 0.000467 | 1,569 → 232 | 3,546 → 3,946 | 0 → 0 | `noProgress` → 126.272 s |

All three mixed controls matched. Standard and strict finishes both rose
from 0/3 to 2/3. The six starts used 22,288 decisions; both finishes replayed
exactly (7,797 commands). The failed specialist still reduced training KL
by about 50×. The recorded states do not measure what the student does after
its own actions take it away from the demonstration.

**Decision:** keep the mixed reference. These two finishes show that a
width-256 student can drive this source under this budget. They do not prove
that the other five roads interfere: removing them also increases target
exposure sixfold. To test interference, compare at matched target exposure
and account separately for the other gradients. Three initializations and
one deterministic start per model do not establish reliability, retention
on other sources or transfer to unseen roads.

## Cost and reproduction

One local arm64 CPU worker, one Torch thread, 150 CPU-second cap. R29 used
38.31 CPU seconds including children (44.02 s elapsed inside the runner).
Specialist fits including initialization and export took 2.83, 1.88 and
1.99 CPU seconds. The total includes all six races and two replays, not the
historical training of the controls.

Requires the prepared JS workspace, the private [six-source inputs](teacher-disagreement.md#reproduce-offline),
the original `runs/source-width-r28` plan, summary and narrow checkpoints,
and an existing local temporary directory. Use a fresh output directory.

```bash
export TMPDIR="$PWD/runs/r22-tmp" UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_target_only_fit.py tests/test_source_width.py -p no:cacheprovider
just target-only-fit --out runs/target-only-fit-local
```

Summary SHA256 values (timings are part of the summaries):

- R28 input: `3736a4f0be619216d50385b9f42e92301db00aeede281858eef6bf3845bb135c`
- R29 measured run: `f89a5dabdbce9424e2f79ba93b6eaec1db7798fe4eb4b95b62b03ed30dfb6d27`

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
