# Freeze a grouped development screen before driving

[Coverage registry](coverage-registry.md) · [Catalogue admission](support-audit.md) · [Difficulty codes](difficulty.md) · [First visits](first-visits.md)

Use `just fold-audit` to prepare **five development folds for one frozen policy**.
Do not train on the other four folds. This is a way to compare the same drivers
across groups, not cross-validation with refitting or a sealed transfer test.
The metadata gate checks known training overlap, difficulty balance and every
exclusion. Passing it does **not** clear a road for driving.

## Rebuild and verify the plan

Use the full local KartSim checkout at `6c631c8ca1c8ad5986823602b1b5da181052a9e4`
and the original local [first-visits registration](first-visits.md#reproduce-offline).
Only its pre-drive plan is needed, not the geometry screen, results or weights.
The command checks the registration digest, checkout HEAD and installed pin.
It reads the directory, accepted IDs and JS admission table from pinned Git
blobs without lazy fetching. No pack extraction or remote HEAD check is involved.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
just test tests/test_fold_audit.py tests/test_coverage_registry.py tests/test_support_audit.py
just fold-audit --upstream "$KARTSIM_ROOT" --registration runs/first-visits-b/plan.json
just fold-audit --upstream "$KARTSIM_ROOT" --out runs/fold-audit-repeat.json
cmp runs/fold-audit.json runs/fold-audit-repeat.json
```

Use fresh `runs/fold-audit*.json` names; existing files are never overwritten.
Keep both the ledger and sorted assignments local. Verify the exact JSON bytes
(including the final newline) before further work. Two independent writes gave
SHA256 `9d6a31e1e5ca2da4e98b9b45b93e52fc295c298852030bdb5be542bcf6bd753c`.
The reference run took about 0.32 s locally on one thread, with zero training
updates, policy evaluations, simulator steps or cloud jobs.

## Check the denominator

1. Reuse the registry's theme quarantine and transitive lexical proxies over the
   full directory **before** filtering for support. Require the original count
   and membership digest of the 114 reserved speed directions. Never assign
   them. On the development side, 363 names represent 326 canonical speed
   directions; the 37 aliases get no votes.
2. Check each canonical direction with the [JS catalogue rules](support-audit.md).
   An alias can contradict admission or lap count but cannot supply a missing
   canonical record. Expect 96 admitted, 102 blocked and 128 unconfirmed.
   These are catalogue decisions, not measured runtime support.
3. Resolve the 16 training and five previous development directions, 11 first
   visits, the one rejected near-duplicate and three previously blocked scouts.
   Retire their **whole** proxies. Of the 96 admitted, 16 match training IDs,
   20 belong to training proxies and 37 belong to any exposed proxy (nested
   counts). The remaining **59 directions in 52 proxies** have zero known
   training-ID, training-proxy or other exposure-proxy overlap.

Use this reconciliation table to check a rebuild. Aliases are additional names,
not part of the canonical total. Assign exactly one reason per direction in
order: training, other known exposure (5 + 11 + 1 + 3), proxy relative, blocked,
unconfirmed, eligible. That priority explains why the last two exclusion counts
are lower than the raw catalogue counts. Codes are directory labels, not stars.

| Code | Aliases | Canonical | Train | Other known | Relative | Blocked | Unconfirmed | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 79 | 0 | 0 | 3 | 71 | 5 | 0 |
| 1 | 2 | 17 | 0 | 0 | 0 | 12 | 5 | 0 |
| 2 | 10 | 50 | 2 | 7 | 9 | 6 | 14 | 12 |
| 3 | 8 | 94 | 2 | 4 | 8 | 5 | 48 | 27 |
| 4 | 13 | 54 | 9 | 5 | 19 | 1 | 4 | 16 |
| 5 | 3 | 29 | 3 | 4 | 7 | 1 | 11 | 3 |
| 6 | 0 | 3 | 0 | 0 | 0 | 0 | 2 | 1 |
| Total | 37 | 326 | 16 | 20 | 46 | 96 | 89 | 59 |

## Keep proxies intact and score the weakest fold

Reuse the registry's [deterministic balancing rule](difficulty.md#five-fold-development-rehearsal)
on eligible directions only. Check that each appears exactly once and no proxy
crosses folds. A theme may recur. Rare codes cannot be balanced by copying
members: code 6 appears once, code 5 in three folds, and codes 0 and 1 nowhere.
Report absent strata as unavailable, not zero.

| Fold | Directions | Proxies | Reverse | Code 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12 | 11 | 1 | 3 | 5 | 3 | 0 | 1 |
| 2 | 12 | 11 | 1 | 2 | 5 | 4 | 1 | 0 |
| 3 | 12 | 10 | 2 | 2 | 6 | 3 | 1 | 0 |
| 4 | 12 | 10 | 2 | 2 | 6 | 3 | 1 | 0 |
| 5 | 11 | 10 | 1 | 3 | 5 | 3 | 0 | 0 |

**Before driving**, review runtime support, shared geometry and the complete
lineage of each proposed policy, including teachers. Names can merge unrelated
roads or miss renamed duplicates. Stop on a conflict; retain the original ledger
and register any revised split separately. Do not replace failures or borrow
from the reserve. Freeze checkpoint hashes and the paired comparison first.

For a future screen, budget 59 official starts per policy (118 per pair):
deterministic JS, seed 999, stock kart 0, default assists and each direction's
own lap count. Keep one policy across all folds. Score a finish as 1 and DNF
as 0. Average directions within each proxy, then average proxies equally within
each fold. **The primary score is the minimum of those five fold means.**
Also report all fold means, the pooled equal-proxy mean, the worst proxy,
direction-level rates by code and reverse status, and paired gains and losses.
Missing, unsupported, unresolved or errored planned rows block scoring rather
than shrinking the denominator. No performance score exists at this stage.
