# Which directions have already been exposed?

[Training provenance](scratch-lineage.md) · [Coverage contract](coverage-registry.md) · [Evaluation](../learn/evaluation.md)

**95 distinct direction IDs appear in the checked records.** That is a lower
bound on documented project exposure, not 95 training roads and not an
exhaustive account of prior inspection. No candidate has been certified for
a sealed test. The 114 reserved directions remain closed.

## Separate three questions

| Question | Recorded evidence | What it cannot establish |
|---|---|---|
| What trained Eight 143? | Eight sources, no parent, seed 143. R27 recorded 5,242,880 learner decisions and 24,000 warm-up observations. | Which roads other models saw, or which layouts a researcher inspected. |
| What did the project already know? | 36 earlier IDs: 16 training, five other development, eleven first visits, one overlap and three blocked scouts. All eight candidate sources are inside these 16 training IDs. | A blocked scout is not a successful drive. A project-level training ID need not be a source for this actor. |
| Where was the candidate evaluated? | 59 additional development directions in 51 proxy groups. Each has exactly one candidate row and one single-road control row in R14. | ID disjointness does not rule out shared road segments or alternate names. |

The two exposure sets have no common literal direction ID. The inventory
binds the R27 actor, training manifest and source hashes, first-visit
registration, development fold plan, R14 checkpoint identity and the 118
paired evaluation rows. It checks membership and status, not how many races
were won. The eight training directions are not added a second time.
No geometry, held-out assets or driving policies are executed.

## Handoff for independent review

The private output carries separate flags for candidate training and panel
evaluation, project categories, and the recorded fold and proxy where
applicable. No field certifies that a missing ID is fresh. A reviewer must
still address the following and preserve a dated evidence record:

1. Verify runtime kart identity rather than relying solely on configured IDs.
2. Account for all training, teacher, adaptation and inspection history,
   including undocumented or externally inspected data. Mark unknowns unresolved.
3. Review aliases, reverse directions and shared geometry against all known
   exposure, separately from the literal ID check.
4. Verify runtime support for the full registered population. Do not drop
   unsupported, missing or unresolved directions to improve a denominator.

This inventory has no approval path. Its `independent_attestation` is null
and `sealed_authorized` is false. It cannot clear the separate review gates
or select Eight 143 as a final model.

## Reproduce offline

Use the existing first-visit registration, development fold plan, R14 paired
training and score archives and R27 scratch-lineage summary. All inputs are
local. No new training or races. The recorded check took 0.66 CPU seconds.
Local summary SHA256:
`1fa2719a67b8f5c3055a878c49f93555d11119b14e8f03f7c47e85d88e557985`.

```bash
just exposure-inventory --out runs/exposure-inventory-local
just test tests/test_exposure_inventory.py tests/test_scratch_lineage.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
