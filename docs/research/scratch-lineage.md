# What can the training archive establish about Eight 143?

[First drives](fold-drive.md) · [Coverage contract](coverage-registry.md) · [Freshness review](freshness-review.md)

**The recorded training sources are consistent. The reserved roads remain closed.**
This offline check prepares one candidate's training evidence for independent
review. It neither selects a winner for a sealed test nor certifies an unseen layout.

## Recorded inputs

Use the original paired R14 score digest to check its plan, the scratch plan,
final checkpoints and flat actor exports. Eight 143 is the unmirrored final
actor, SHA256 `3e5e2cbb91a96725500922e658cf0287a58e5e41fa7d7c7f140147b85a357c28`.
The scratch plan records no parent and the training command records no initial
checkpoint. Both recorded training seeds (Torch and NumPy) are 143. The native
training record reports a clean checkout at `6c631c8` and no engine fallback.

The recorded road IDs and digests match the training plan, command arguments
and worker assignments. Each received 655,360 learner decisions:

- `village_R01`, `village_R03`, `forest_R02`, `desert_R01`
- `village_R04`, `forest_R04`, `desert_R02`, `forest_R05`

The 128-round budget totals 5,242,880 learner decisions. The additional
24,000 decisions in the 5,266,880 training counter match 150 warm-up steps
per environment × 8 workers × 20 slots. Both training stages and their Home
evaluation records specify kart 0 in configuration and process arguments.
This proves the requested profile, not the in-engine item ID at each tick.

## Limits of this evidence

The manifest digest was recorded retrospectively, not in the original scoring
plan. Matching records do not establish a tamper-proof history. The candidate's
training record cannot prove every prior human inspection, certify aliases or
shared segments, or establish runtime support on the 114 reserved directions.
The independent review remains necessary. No layouts were opened by this check;
no actor was executed, no evaluation was run, and no training was performed.

## Reproduce offline

Requires the private R14 paired training and score archives. The local audit
used 0.72 CPU seconds. Its summary contains the full source digests, an explicit
list of unresolved checks and `sealed_authorized=false`. Reference summary
SHA256 `ba26b27128ee8ef28114a511732b60963f5a8ae2ec38e4583ad5fbf01d968d1a`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1
just test tests/test_scratch_lineage.py
just scratch-lineage --out runs/scratch-lineage-local
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
