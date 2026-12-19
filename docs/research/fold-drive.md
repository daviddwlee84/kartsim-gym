# Did the 7/16 driver improve on new layouts?

[Metadata audit](fold-audit.md) · [Parent rehearsal](anchor-study.md) · [Research log](../index.md)

**No net gain.** Both drivers finished 14/59 (23.73%). Ten finishes were shared,
four gained, four lost, and 41 directions defeated both. The candidate kept the
weakest fold at 18.18% but did not improve coverage. These are first drives on
a development panel, not the final reserved-road test.

## Two registrations, one driving panel

Before preparing new geometry, freeze the eight-track parent (`36b5a5e11e98`)
and the ordinary **control**, not KL, from rehearsal seed 101 (`19361c83f6e5`).
We selected this continuation after its 7/16 result on older development roads.
It trained on the same 16 sources as the other continuations and used no
additional teachers. Selection used prior results, never these 59 outcomes.

The original [metadata split](fold-audit.md) had 52 proxy groups. All 59 JS
resets worked. Compare track bytes and centerlines against 33 prior directions
and one another using the [whole-loop screen](first-visits.md). Three directions
in two proxies crossed the 0.99 threshold across groups: `village_I02`, its
reverse and `village_R10`. This was an internal conflict, not a match to the
prior inputs. **Do not score the original split.** Freeze a second plan before
any policy run, grouping all three under `village_I02` in fold 4. No direction
was removed, replaced or taken from the 114 reserved entries. After resolving
the overlap there were 51 groups and no remaining cross-group flags. Whole-loop
similarity does not rule out shared corners or undocumented exposure.

## All 118 starts

One deterministic JS race per direction and policy, stock 0, seed 999, KartSim
`6c631c8`, official laps and standard assists. The same weights drive every
fold; there is no fold-specific training, selection or retry. All 28 finishes
replayed with identical time and full action sequence. Average finish indicators
within proxy, then weight proxies equally. The minimum fold mean is primary.

| Fold | Directions | Proxies | Parent | Control 101 |
|---|---:|---:|---:|---:|
| 1 | 12 | 11 | 45.45% | 27.27% |
| 2 | 12 | 11 | 18.18% | 18.18% |
| 3 | 12 | 10 | 20.00% | 30.00% |
| 4 | 13 | 10 | 23.33% | 33.33% |
| 5 | 10 | 9 | 22.22% | 22.22% |
| All proxies | 59 | 51 | 26.14% | 26.14% |

Worst individual proxy: zero for both. The following are unweighted direction
counts. Codes are catalog metadata, not a calibrated difficulty scale.

| Stratum | Parent | Control 101 |
|---|---:|---:|
| Forward | 14/52 | 14/52 |
| Reverse | 0/7 | 0/7 |
| Code 2 | 6/12 | 7/12 |
| Code 3 | 6/27 | 6/27 |
| Code 4 | 2/16 | 1/16 |
| Code 5 | 0/3 | 0/3 |
| Code 6 | 0/1 | 0/1 |

Codes 0 and 1 are absent. Reverse here means reverse-direction **roads**, not
backwards-driving karts. Seven failures per policy motivate a paired direction
analysis, not a conclusion about the cause. All 59 directions are now exposed;
future tests on them are regression or adaptation. This is one selected
continuation, not a three-seed test of the training recipe.

## Reproduce

Use the original local metadata registration, prepared first-visit workspace,
local mirror, compact parent and tensor-only seed-101 control export. A changed
registration or screen digest halts the comparison; do not bypass the checks.

```bash
just fold-screen --registration runs/fold-audit.json --visits runs/first-visits-b --packs "$KARTSIM_ROOT/mirror/p3553" --init "$GENERALIST" --candidate "$CONTROL_101" --out runs/screen
just fold-drive --registration runs/fold-audit.json --screened runs/screen --init "$GENERALIST" --candidate "$CONTROL_101" --out runs/driving
```

Screen SHA256 `68acdc26af313585b57f8de8139165c3359db42a0d69eed86d43a746b881898c`;
revised plan `b418d6f3e6ef75bc75f7bbf0c259281e2cd97fb9c9a4c730eb6b5c62bf1de311`.
