# Can this route count as unseen?

[Transfer protocol](transfer.md) · [Research log](../index.md) · [Transfer lesson](../learn/transfer.md)

**Development only.** The transfer protocol needs four source families, four
fresh adaptation families and four different sealed families. A family includes
both directions, aliases and close variants. A new filename, a different file
hash or a different kart does not make a route fresh. No complete historical
inventory or reviewed route matrix is established here. No holdout was run.

## Known exclusions

Retire all themes from the [first scouting panel](road-scout.md) and the
[next eight roads](novel-roads.md), including blocked layouts. The audit now
rejects these themes and Ice outside development, including aliases. The
historical screening inputs stay fixed for reproducibility.

- Keep the whole `village_R01` family in development. The original expert
  trained there and C6 adapted on `village_R01_rvs`. `village_R12` was repeatedly
  inspected. `china_R07` and `wkc_R04` already informed benchmark and transfer
  comparisons. See the [C1–C6 record](../index.md). All five layouts and stock
  karts 0, 1398 and 83 are development conditions, not fresh tests.
- The historical eight-track training pool also included `village_R03`,
  `forest_R02`, `desert_R01`, `village_R04`, `forest_R04`, `desert_R02` and
  `forest_R05`. These seven are **source candidates**, not seven confirmed
  independent families. Reserve unselected families for development. Never
  recycle any of the eight into adaptation or sealed evaluation.
- Check every other training, benchmark, diagnostic, search and human inspection
  log. Missing parent links, kart histories, hashes or route evidence are reasons
  to stop, not invitations to infer provenance from checkpoint names. If a
  sealed result informs a change, retire that family to development and register
  a new split before rerunning.

## Register a `transfer-v1` JSON object

Before collecting evidence, compare upstream HEAD, the checkout and the adapter
pin. Review and validate any update in isolation before adoption. Recheck route
and settings evidence for the adopted version; never mix pins within a study.
The offline audit compares only the declared pin to the installed adapter.

All fields below are required. IDs use ASCII letters, digits, `_` and `-`,
starting with a letter or digit. Digests are nonzero lowercase SHA-256 hex.
Keep the manifest and its supporting records together outside the published site.

| Field | Contract |
|---|---|
| `schema_version`, `kartsim_commit` | `transfer-v1` and the full `KARTSIM_COMMIT` Git SHA. |
| `engine`, `init`, `seeds` | `native`, `random`, `[1, 2, 3]`. Historical weights are not starting points. |
| `settings_sha256` | Digest of the frozen protocol settings including task seeds, kart, starts, budgets and pace cutoffs. Record actual costs separately in run manifests. |
| `history_sha256`, `inspected` | Digest of the complete exposure log and a list of previously inspected track IDs, including non-training uses. Include kart uses in the log. |
| `lineage` | Parent-first array of historical records: `checkpoint` (weights digest), `parent` (earlier checkpoint digest or `random` for a root), `manifest_sha256`, nonempty `tracks` and nonempty `karts` (nonnegative integer IDs). Include every ancestor. Training must cover the original pool; training plus inspection must cover the known development layouts. |
| `families` | Array of objects with unique `family` ID, `split` (`source`, `development`, `adaptation` or `sealed`) and nonempty `layouts`. Each layout has `track`, `sha256` of the track bytes and `aliases` (possibly empty). The first layout represents its family; the first source is the one-track control. Other members are excluded from selection. |
| `reviews` | One object per unordered pair of layouts in different families, including development and non-representative members. `left` and `right` are layout digests, `verdict` must be `disjoint`, and `evidence_sha256` identifies the retained review report. A shared report may cover multiple pairs. |

Register identical bytes once and list alternate IDs as aliases. Names are
case-insensitive for collision checks; `_rvs` stays with its base even through
an alias. Inspect route geometry in both directions, not just names or hashes.
Group substantial overlaps together, then regenerate all comparisons. If the
reviewer cannot rule out overlap, do not certify the pair. The tool checks
coverage and consistency, **not** the contents of referenced files, the truth of
review decisions or the completeness of an operator's disclosures.

## Run without a simulator

```sh
# Runnable synthetic example: constructs a full manifest and checks the output.
just test tests/test_family_audit.py -k test_example
# Includes rejection cases for lineage, aliases, counts and route evidence.
just test tests/test_family_audit.py
# Only with an independently assembled registration:
just family-audit --manifest runs/transfer/manifest.json
```

The synthetic example expects 4 source, 4 adaptation, 4 sealed and 7 development
families. Those counts are fixture data, not measured route independence. The
command prints family counts on success; invalid or unreadable registrations
exit 4. Resolve every gap before freezing the split. Passing this check does not
unlock sealed evaluation: lock all models first, restart each adaptation from
its own copy of the parent and never search on sealed routes.

<!-- related-lessons:begin -->
## Related lessons

- [11 · Transfer](../learn/transfer.md)
<!-- related-lessons:end -->
