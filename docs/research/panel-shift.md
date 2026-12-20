# Does the second-panel drop extend to other drivers?

[Evaluation](../learn/evaluation.md) · [Second panel](wall-response-replication.md) · [PPO source count](source-scale.md) · [Rescue audit](rescue-coverage.md)

**Both PPO families finished fewer roads without rescue on panel two, but
omitting fold 1 reversed both comparisons.** The Student drop persisted
when any one fold was removed. This is evidence that the selection of roads
matters, not that the second panel has a fixed difficulty for every driver.

## What was compared

Keep the two ten-direction panels from [R29](width-transfer.md) and
[R66](wall-response-replication.md) exactly as recorded. Compare the R15
Eight and Sixteen PPO drivers (seeds 151–153) within each family. Show the
R28 width-256 students (281–283) separately: their results motivated this
analysis and do not count as confirmation. Training budgets and objectives
differ, so the table does not rank algorithms. All records use JS `6c631c8`,
stock kart 0 and official starts with reset 999.

For each PPO family, require fewer strict finishes on panel two in aggregate,
in at least two of the three seeds, and after omitting **each** single fold
from both panels. Both families must pass. This is a sensitivity check on
existing scores, not cross-validation with refitting or a new blind test.
The roads were already exposed to researchers. The sealed reserve was not used.

## Results

Each count is out of 30 starts: three policies on the same ten roads.
Standard finishes include assisted runs. A strict finish requires no automatic
rescue. A DNF is not a strict finish, even when its rescue count is unknown.

| Family | Standard, first → second | Strict, first → second | Strict by seed, first → second |
|---|---:|---:|---|
| Eight | 15 → 8 | 13 → 8 | 151: 4 → 3; 152: 5 → 3; 153: 4 → 2 |
| Sixteen | 17 → 11 | 13 → 9 | 151: 4 → 4; 152: 4 → 2; 153: 5 → 3 |
| Student | 18 → 9 | 17 → 6 | 281: 6 → 2; 282: 5 → 3; 283: 6 → 1 |

### Omit one fold at a time

Each cell shows strict finishes on the remaining eight directions per panel
(24 starts on each side). The same two directions per fold are removed for
all drivers within a panel. The omitted roads differ between panels.

| Omitted fold | Eight | Sixteen | Student |
|---|---:|---:|---:|
| 1 | 7 → 8 | 8 → 9 | 11 → 6 |
| 2 | 11 → 8 | 11 → 8 | 14 → 6 |
| 3 | 9 → 2 | 8 → 5 | 11 → 1 |
| 4 | 13 → 6 | 13 → 7 | 15 → 5 |
| 5 | 12 → 8 | 12 → 7 | 17 → 6 |

Fold 1 contributed six strict Eight finishes and five strict Sixteen
finishes on `beach_R03` and `park_R01`, versus zero on `mine_R05` and
`china_R03_rvs`. That difference alone exceeds the full-panel drop for
both PPO families. Neither met the registered rule. For Student the
corresponding fold contributed six versus zero, accounting for only six
of the eleven fewer strict finishes.

### All directions

Each entry shows **standard / strict** finishes among the three seeds.
A 3/0 means all three finished but all needed rescue. A 0/0 means none
finished; it says nothing about how often those drivers were rescued.

| Panel | Fold | Direction | Eight | Sixteen | Student |
|---|---:|---|---:|---:|---:|
| First | 1 | `beach_R03` | 3/3 | 2/2 | 3/3 |
| First | 1 | `park_R01` | 3/3 | 3/3 | 3/3 |
| First | 2 | `china_R13` | 0/0 | 0/0 | 0/0 |
| First | 2 | `wkc_R06` | 2/2 | 2/2 | 3/3 |
| First | 3 | `china_R02_rvs` | 2/2 | 2/2 | 3/3 |
| First | 3 | `desert_R04` | 2/2 | 3/3 | 3/3 |
| First | 4 | `mine_R02` | 1/0 | 3/0 | 3/2 |
| First | 4 | `mine_R06` | 0/0 | 1/0 | 0/0 |
| First | 5 | `moonhill_R04` | 2/1 | 1/1 | 0/0 |
| First | 5 | `forest_R03` | 0/0 | 0/0 | 0/0 |
| Second | 1 | `mine_R05` | 0/0 | 0/0 | 0/0 |
| Second | 1 | `china_R03_rvs` | 0/0 | 0/0 | 0/0 |
| Second | 2 | `china_R09` | 0/0 | 1/0 | 2/0 |
| Second | 2 | `gold_R02` | 0/0 | 1/1 | 1/0 |
| Second | 3 | `wkc_R09` | 3/3 | 2/2 | 2/2 |
| Second | 3 | `wkc_R07` | 3/3 | 2/2 | 3/3 |
| Second | 4 | `ice_R02` | 0/0 | 0/0 | 0/0 |
| Second | 4 | `factory_R02` | 2/2 | 2/2 | 1/1 |
| Second | 5 | `china_R04_rvs` | 0/0 | 1/1 | 0/0 |
| Second | 5 | `china_R11` | 0/0 | 2/1 | 0/0 |

## Reproduce offline

The audit checks all 354 R15 records and reconciles the 142 finishes with
the R20 rescue recount before selecting the 120 PPO rows. It verifies 60
unmodified Student controls from R64 and R66, not the intervention branches.
The original R20 summary lacks per-seed ledger hashes. Use the R20 recount,
whose three ledger files match the originals byte for byte. No new simulator
runs or training were required. The 180 selected records took 1.10 CPU seconds
to audit locally (30 s limit). Local summary SHA256:
`873714f0b556d76037141e2ea9e6488e39d875bd901c0ac9a9c931c2154560f2`.

```bash
just rescue-coverage --out runs/rescue-coverage-r20-recount --summarize-only
just panel-shift --out runs/panel-shift-local
just test tests/test_panel_shift.py tests/test_wall_response_replication.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
