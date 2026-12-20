# Does wall feedback transfer to a second set of roads?

[Recovery](../learn/recovery.md) · [Command hold](transfer-wall-response.md) · [Wall flag mask](wall-flag-ablation.md) · [First panel](width-transfer.md)

R64 and R65 used the same ten directions. Here the three frozen R28
width-256 students face a second set of ten directions. The question is
whether the earlier advantage of immediate, unmasked control repeats
without changing the drivers or selecting roads by their results.

## Freeze the roads before driving

Start from the same 59 previously inspected development directions. Exclude
the 16 training roads and the first ten directions by ID, track bytes and
available original and revised proxy groups. Within each fold, keep the R29
ordering by SHA256 of `r29:` followed by the direction ID. Take the first
two remaining directions with disjoint proxies. Freeze the panel and model
hashes before starting the simulator.

| Fold | First direction | Second direction |
|---|---|---|
| 1 | `mine_R05` | `china_R03_rvs` |
| 2 | `china_R09` | `gold_R02` |
| 3 | `wkc_R09` | `wkc_R07` |
| 4 | `ice_R02` | `factory_R02` |
| 5 | `china_R04_rvs` | `china_R11` |

Proxy checks do not establish that layouts share no segments. These are
model-held-out development roads, not a researcher-blind sample. The sealed
reserve was not used. The same roads recur across seeds 281, 282 and 283.

## One control, two interventions

Use stock JS `6c631c8`, kart 0, official starts and reset 999. No new training,
teacher assistance or tuning. Drive one unmodified **Live** race per start.
At the first pre-action wall flag before rescue, compare two branches against
that same control:

- **Held:** repeat the last applied command for eight decisions (256 ms),
  then resume the same student on current observations.
- **Masked:** continue making live decisions but zero only `wall_contact`
  for eight decisions. Count direct changes by comparing both proposals on
  the same state, not all later differences between trajectories.

Match the full prefix at the cut. Replay every race, including failures, on
stock JS. Keep missed flags, previous rescues, short windows and no-ops in
the inventory. A strict finish requires no automatic rescue. For **each**
comparison and seed require at least four changed pairs, more strict Live-only
finishes than alternative-only finishes and no extra Live rescue events on
those pairs. Both comparisons must pass. Their changed subsets need not
coincide, and sharing a Live control does not create independent evidence.

## Results: the advantage did not replicate

**No seed passed either contrast.** The unmodified students finished strictly
in 6/30 starts on the second panel, compared with 17/30 on the first. The
models did not change. This is a difference between panels, not a decline
in the same driver's performance on the same roads.

| Live control | First panel | Second panel |
|---|---:|---:|
| Finishes including assisted runs | 18/30 | 9/30 |
| Strict finishes | 17/30 | 6/30 |
| Strict by seed (281 / 282 / 283) | 6 / 5 / 6 | 2 / 3 / 1 |
| Automatic rescue events | 13 | 24 |

Five of the six strict finishes came from two directions: `wkc_R07` (all
three seeds) and `wkc_R09` (281 and 282). The sixth was `factory_R02` (282).
On `china_R09`, 281 and 282 finished with assistance; 282 also needed
assistance on `gold_R02`. The remaining 21 Live starts ended in `noProgress`
(17), `fell` (3) or `stuck` (1). The two panels are not matched for difficulty.

### Changed pairs by seed

Each comparison uses only the pairs in which that intervention actually
changed a command and the driver resumed. Both columns in a pair refer to
the same starts. The number of eligible Live successes is small: most
changed pairs failed to finish strictly under either condition.

| Alternative | Seed | Changed | No-op | No flag | Strict Live / alternative | Rescue events Live / alternative |
|---|---:|---:|---:|---:|---:|---:|
| Held | 281 | 8 | 0 | 2 | 1 / 1 | 6 / 10 |
| Held | 282 | 8 | 1 | 1 | 1 / 0 | 7 / 6 |
| Held | 283 | 9 | 0 | 1 | 0 / 0 | 8 / 10 |
| Masked | 281 | 5 | 3 | 2 | 1 / 1 | 4 / 4 |
| Masked | 282 | 5 | 4 | 1 | 1 / 1 | 3 / 3 |
| Masked | 283 | 3 | 6 | 1 | 0 / 0 | 0 / 3 |

Of 30 starts, 26 had an eligible first wall flag. Four had no pre-action
flag: 281 on `gold_R02` and `wkc_R09`, and 282 and 283 on `wkc_R07`.
None was excluded for a short window or prior rescue. On the 13 starts where
**both** interventions changed a command, strict counts were 2 Live, 1 Held
and 2 Masked. Across all 26 eligible starts, including no-ops, they were
3, 2 and 3 respectively.

### One change in strict status

On `factory_R02` (282), the first wall flag appeared at decision 254.
Live finished in 175.168 s and Masked in 177.008 s, both without rescue;
Held ended in `noProgress`. Immediate control mattered on this start, but
the explicit flag was not necessary for a strict finish. Across that seed's
eight changed Held pairs, Live also used one more rescue, failing the safety
criterion. Masking changed 13 command histories without changing any strict
finish, and seed 283 had only three changed Masked pairs, below the minimum.

This panel provides little evidence about recovery on the seven directions
without a single strict baseline finish. It does not establish that wall
feedback is useless. A comparison of the same roads with independent frozen
drivers can help separate low coverage specific to these students from low
coverage shared by other policies.

All 82 races (30 Live, 26 Held, 26 Masked) matched stock replay over 268,920
decisions. The run used 329.48 CPU seconds including children (293.77 s
elapsed). Local summary SHA256:
`0ef6dd2aad396edcd2c5aab2b3be12e527934b458c67c1e646ff3b5273a6951c`.

## Reproduce offline

Requires the private development fold records, R28 models, R29 panel and
R64/R65 control archives. Use a fresh output directory. The run permits one
Torch thread and one JS worker at a time, with 540 CPU seconds including
children.

```bash
just wall-response-replication --out runs/wall-response-replication-local
just test tests/test_wall_response_replication.py tests/test_transfer_wall_response.py tests/test_wall_flag_ablation.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
