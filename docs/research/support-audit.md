# Check JS catalogue admission before training

Use this preflight to check a proposed coverage claim against the [frozen speed
registry](coverage-registry.md). It does not select training roads or certify
runtime support, freshness or finishes. Keep all 114 canonical directions in
the denominator, including blocked and unconfirmed entries.

## First metadata-only result

| Status in the pinned JS training catalogue | Reserved speed directions |
|---|---:|
| Explicitly admitted | 33 |
| Explicit active blocker | 59 |
| Unconfirmed | 22 |
| **Frozen denominator** | **114** |

The 59 blocked entries include missing lap count (39), special surfaces (16),
runtime objects (14), moving roads (6), road descriptors (6) and game mode (3).
Categories overlap: count each direction once per reason, not once per object.
Reconcile lap metadata before attempting any physics changes; do not invent a
lap count just to make a route pass admission.

The catalogue SHA256 was `75495bb915782385a6b7c1151a1b4942e738cc32e211231a7c5f950605129866`.
No reserved geometry or policy outcome was inspected. The 33 are candidates
for runtime verification, **not** 33 finishes. The current catalogue cannot
certify all 114 directions. Before a final test, audit the unresolved cases
and account for simulator limitations separately from driving failures.

## Run offline

From the child worktree, with the original `runs/coverage-registry/v2.json`
and the matching local KartSim checkout:

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 just support-audit --upstream "$KARTSIM_ROOT"
UV_NO_SYNC=1 UV_OFFLINE=1 just test tests/test_support_audit.py tests/test_coverage_registry.py tests/test_road_scout.py
```

The command reads three Git blobs at the installed pin with lazy fetching
disabled. It checks the checkout, registry version, hashes of `track-directory.json`
and `tracks.json`, and the reserved membership digest. It reuses the registry's
development folds only to recover the partition in memory. It never writes the
registry. Save stdout only under `runs/support-audit/` if needed.

Use the committed `kart-train/webclone/rl/maps.json` consumed by `newmap.py`,
not a local regenerated catalogue. Do **not** invoke `track-info`, even with
`--list`: `bench/track-info.ts` calls `describe`, which reads route bytes to
check surfaces, roads and runtime objects. Pack sizes and the server's speed
label do not answer those questions.

## Interpret the gate

Match the canonical key case-insensitively and check the direction. Never
substitute an alias, infer a reverse, or count a direction twice. A present
alias with conflicting admission or lap count makes the decision unconfirmed.

- `catalog_trainable`: explicit `trainable: true`, speed mode, positive integer
  laps and no active blockers. `relaxedBlockers` are historical, not active.
- `catalog_blocked`: explicit `trainable: false` with a known active road,
  surface, runtime object, rail, mode or missing-lap blocker. This describes
  the pinned training catalogue, not an assertion that the road is impossible.
- `unconfirmed`: no reliable decision, including missing keys, direction
  mismatches, incomplete evidence and load errors without a diagnosed blocker.

For a development-only control, compare the recorded `setup_failed` blockers
in `runs/road-scout/repeat/summary.json` and `runs/novel-roads/repeat/screen.json`
with the same pin's active blockers. Check the development split and pin in
`plan.json` first. A setup error without a recorded cause is not a blocker
classification. Do not launch either scout for this check.

Exit 4 means the audit input failed validation; discard the result. Exit 0
means the counts were computed, **not** that the coverage gate passed. Any
blocked or unresolved direction rules out assuming full catalogue admission.
Even unanimous admission would leave `runtime_support` unconfirmed. The
[full coverage protocol](coverage-registry.md) still requires independent
freshness review and 114 verified finishes, with no silent substitutions.

<!-- related-lessons:begin -->
## Related lessons

- [11 · Transfer](../learn/transfer.md)
<!-- related-lessons:end -->
