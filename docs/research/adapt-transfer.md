# Did the anchor protect development performance?

[Training-road adaptation](retention-anchor.md) · [Parent versus anchor](anchor-transfer.md) · [Development directions](width-transfer.md)

**No seed passed.** Adding the frozen-parent KL term to target adaptation
produced one strict win and six strict losses against adaptation alone.
The two adaptation recipes therefore tell different stories: target-only
adaptation finished 18/30 starts strictly, compared with 17/30 for the
unmodified parent and 13/30 for the anchored student.

## The missing comparison

[R41](anchor-transfer.md) compared each R28 width-256 parent with its R40
anchored student. That comparison changed two things: adaptation to
`village_R03` and a penalty for departing from the parent on five other
training roads. R42 adds the matching R40 **adapt-only** actors. Each pair
started from the same parent and used the same 256 Adam updates at 0.0001,
40 target draws and 200 auxiliary draws per step. Both divide the target
term by 240. Only the anchor adds the auxiliary KL term.

No actor was retrained or selected. Before scoring, verify the R40 exports,
R41 plan, results, tapes and rescue counters, including all 30 parent rows
against the complete R29 retry. Freeze all nine actor hashes, ten direction
hashes and five folds. Reuse the 60 R41 rows unchanged; drive only the 30
missing adapt-only starts. Use greedy JS `6c631c8`, official starts, practice
kart 0 and reset 999. Stock-replay every new finish, matching actions, time,
progress and outcome. A strict finish requires zero rescues.

Compare the same seed and direction throughout. A strict win means only the
candidate finished strictly; a loss means only the comparator did. To call
the anchor protective, **each seed** must win more than it loses against
adapt-only and keep every strict parent direction. No seed met even the
first condition, regardless of how parent retention is counted.

## Matched outcomes

All triples are **parent / adapt-only / anchor**. Events include rescues on
failed starts. Win and loss counts compare the anchor with adapt-only.

| Seed | Finishes /10 | Strict /10 | Rescue events | Wins | Losses |
|---|---:|---:|---:|---:|---:|
| 281 | 6 / 6 / 6 | 6 / 5 / 5 | 5 / 1 / 10 | 0 | 0 |
| 282 | 6 / 7 / 7 | 5 / 7 / 5 | 5 / 6 / 6 | 0 | 2 |
| 283 | 6 / 7 / 3 | 6 / 6 / 3 | 3 / 5 / 3 | 1 | 4 |
| Total | 18 / 20 / 16 | 17 / 18 / 13 | 13 / 12 / 19 | 1 | 6 |

- **281:** both adaptations lost the parent's strict `mine_R02` finish.
  Adapt-only needed one rescue there; the anchor needed two.
- **282:** adapt-only kept every parent strict finish and added `mine_R02`
  and `moonhill_R04`. The anchor kept the latter gain but needed a rescue
  on `mine_R02` and stopped making progress on `china_R02_rvs`.
- **283:** adapt-only traded `mine_R02` for `moonhill_R04`. The anchor
  restored `mine_R02`, its only win against adapt-only, but lost
  `moonhill_R04`, `park_R01`, `wkc_R06` and `china_R02_rvs` in that comparison.

### Strict finishes by development fold

Each seed contributes two directions per fold. The last column pools the
same two directions across three seeds.

| Fold | Directions | 281 /2 | 282 /2 | 283 /2 | All /6 |
|---|---|---|---|---|---|
| 1 | `beach_R03`, `park_R01` | 2 / 2 / 2 | 2 / 2 / 2 | 2 / 2 / 1 | 6 / 6 / 5 |
| 2 | `china_R13`, `wkc_R06` | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 0 | 3 / 3 / 2 |
| 3 | `china_R02_rvs`, `desert_R04` | 2 / 2 / 2 | 2 / 2 / 1 | 2 / 2 / 1 | 6 / 6 / 4 |
| 4 | `mine_R02`, `mine_R06` | 1 / 0 / 0 | 0 / 1 / 0 | 1 / 0 / 1 | 2 / 1 / 1 |
| 5 | `moonhill_R04`, `forest_R03` | 0 / 0 / 0 | 0 / 1 / 1 | 0 / 1 / 0 | 0 / 2 / 1 |

**Decision:** do not use this anchor as a transfer safeguard. Relative to
parent, adapt-only had three wins and two losses; anchor had one win and
five losses. Adapt-only's higher total does not establish reliable retention:
it lost `mine_R02` twice and [never finished its training target](retention-anchor.md).
These are ten previously exposed R29 development directions, not 30 distinct
roads. One deterministic reset, three matched seeds and one anchor weight
cannot establish performance on unseen layouts or rule out other weights.
No reserved layouts were used.

## Reproduce offline

Use the verified local R28, R29 retry, R40 and R41 archives and the prepared
JS workspace. Run with a fresh output directory, one Torch thread and one JS
worker at a time. The second test checks the combined 90 rows when present.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export TMPDIR="$PWD/runs/r22-tmp"
just test tests/test_adapt_transfer.py
just adapt-transfer --out runs/adapt-transfer-r42
just test tests/test_adapt_transfer.py
```

The 30 new starts used 113,850 decisions: 20 finishes, seven `noProgress`
and three `fell`. All 20 finishes replayed exactly (96,028 commands),
including both assisted finishes. The study used 109.02 CPU s including
children and 84.44 s wall time; the full command used 109.35 CPU s and
85.39 s wall time under a 300 CPU-second cap. This excludes the original
cost of the reused races.

Local SHA256 identifiers:

- R41 archive: `ce1ecdca69af45b15726a5325908cf14cbf8cee804008d7b4f93c7bbfd63a584`
- R42 plan: `6a5057e17fe9828e5a3affaa41b37f59acfec58269049028300d38358e01d0cf`
- R42 summary: `ef6a31901aca489d45ebace45ee0556e1cc7e8a1dcf1969d6d630111b570b3c1`

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
