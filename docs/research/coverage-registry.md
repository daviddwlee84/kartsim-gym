# What would finishing every unfamiliar road mean?

[Roadmap](../roadmap.md) · [Family audit](families.md) · [First visits](novel-roads.md) · [Transfer study](transfer.md)

**Coverage gate: not evaluated.** An inventory is not a driving result. We
counted names and directions, not independent road geometries. No new road
was opened, rendered or driven. No candidate IDs are published here.

## Freeze the denominator before picking a driver

On pin `6c631c8ca1c8ad5986823602b1b5da181052a9e4`, all 1,930 indexed files
in the local p3553 mirror had their expected names and byte sizes. This did
not check contents or simulator support. Count the upstream time-trial
catalogue, not archive filenames: packs can contain several directions,
variants or shared data. Cross-check the accepted IDs and their race types in
`server-go/internal/data/economy/tracks.json` against the canonical entries
and reviewed aliases in `track-directory.json` at the same commit.

| Population | Accepted IDs | Canonical entries | Forward | Reverse | Themes | Family proxies |
|---|---:|---:|---:|---:|---:|---:|
| All types | 921 | 796 | 648 | 148 | 35 | 470 |
| All types, development or quarantined | 732 | 611 | 480 | 131 | 20 | 319 |
| All types, reserved candidates | 189 | 185 | 168 | 17 | 15 | 151 |
| Speed only | 481 | 440 | 386 | 54 | 35 | 281 |
| Speed, development or quarantined | 363 | 326 | 281 | 45 | 20 | 185 |
| **Speed, reserved candidates** | **118** | **114** | **105** | **9** | **15** | **96** |

Speed is a subset, not an extra pool. Item layouts stay in the inventory;
no claim about driving them follows from a speed-only test. Count a reviewed
alias once. Preserve every canonical direction as its own task, even when
both directions belong to a single family. Do not invent a missing reverse.

The proxy groups case-folded aliases transitively by the first theme and
letter-number course stem after stripping `facelift_`, `_rvs` and suffix
variants. If no stem matches, use the normalised ID. This can merge different
roads or miss renamed duplicates. Quarantine entire themes from the training
pool, development benchmarks, Ice and both previous scouting waves, including
blocked layouts. Propagate through matching theme tokens in aliases and linked
proxies until stable. This grows 18 known excluded themes to 20. The older
[scouting run](road-scout.md) and [second panel](novel-roads.md) are never
fresh again. A local cross-check of available research scripts, notes,
training manifests, summaries and benchmark reports found no extra catalogue
themes beyond these exclusions. Unrecorded inspection is still possible; this
script uses the declared exclusions, not automatic log discovery.

## What qualifies as 100%?

1. Keep the 114 speed entries reserved. A separate reviewer must check all
   ancestor histories, aliases, shared segments and route shape against all
   training/development roads before certifying family separation. Freeze an
   ID-level ledger with review evidence, support status, blocker reasons and
   an immutable digest before examining policy outcomes. Unknown membership
   or missing evidence blocks certification. No automatic replacements.
2. Freeze one policy, stock kart 0, standard individual speed, default assists,
   pinned JS, deterministic official starts, seed 999 and each layout's own
   lap count. No target practice, model switching, lookup, input overrides,
   teacher, manual rescue or tuning on failures. A second execution checks
   reproducibility, not another independent road.
3. Record every row as finished, DNF, unsupported, unresolved or execution
   error. A supported-set pass requires every preregistered supported direction
   to finish and no unresolved or errored cases. Require a nonempty set. A
   family passes only if **every** member passes. Report the worst family,
   not only an average. A claim covering **all reserved speed roads** requires
   114/114 verified finishes and no unsupported rows or unresolved freshness.
   Support limits cannot silently shrink that denominator. A changed scope
   needs its own version and an explicit reconciliation to the original 114.
4. Once results inform training, retire the affected families into development.
   Never relabel the same test as unseen. Validation on new karts, disturbances
   and traffic is separate; this gate alone would not prove universal driving.

The 326 development-side speed entries are a **ceiling**, not 326 trainable
roads. Expansion from eight to 16 or 32 sources is numerically plausible on
this side alone, subject to support, geometry review and reserving regression
controls. Keep new training, adaptation and sealed membership disjoint by
family. The 96 reserved proxies are not evidence that even eight fresh
independent families have been verified for the transfer protocol.

## Reproduce the metadata audit offline

```bash
just coverage-registry --upstream "$KARTSIM_ROOT" --folds 5 --out runs/coverage-registry/v2.json
just test tests/test_coverage_registry.py
```

The checkout must match the pin and include the complete mirror. The command
reads the three pinned JSON documents via Git and checks file sizes only. It
writes a new counts-and-hashes file, refusing overwrites. Version 2 adds [difficulty histograms and optional development folds](difficulty.md) without changing membership. The original two version-1
runs produced SHA256 `1d94615ff6c2a1541a3c6a4f41b92c81728604bcfa7aa42ce28ad7bcb9659a24`.
The reserved speed membership digest is
`e9bcc2cc4d081eb56fc956ddc2544aa39f8e42fda27121b37a235231ce1e76a8`.
Pass all subsequent exposure IDs together via `--exposed` in a new registration;
unknown IDs fail closed. Version changes require a new inventory and audit.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
