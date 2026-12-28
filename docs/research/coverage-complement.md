# Which roads defeat all nine drivers?

[Evaluation](../learn/evaluation.md) · [Student census](student-development-coverage.md) · [Rescue audit](rescue-coverage.md) · [Two-panel comparison](panel-shift.md)

**No driver finished 23 of the 59 development directions without rescue.**
On five of those directions at least one driver finished with assistance.
On the other 18, none of the nine finished at all. Even choosing a different
driver for each road after seeing the results would leave those gaps.

## The comparison

Join the 177 frozen R28 Student records from R68 with the 354 R15 PPO
records checked against the R20 rescue recount. Each of the 59 directions
has nine records: Student seeds 281–283, Eight seeds 151–153 and Sixteen
seeds 151–153. All use official starts, JS `6c631c8`, stock kart 0 and reset
999. This is an offline audit, not new training or another set of drives.

A **strict** finish means zero automatic rescues. A DNF never counts as a
finish, even when the number of rescues during that DNF is unknown. A road
is Student-only if any Student finishes strictly and none of the six PPO
drivers does. PPO-only is the reverse. Both and Neither refer to whether
each side has at least one strict finish, not whether all seeds agree.

| Directions | Both | Student only | PPO only | Neither | Total |
|---|---:|---:|---:|---:|---:|
| First two panels | 8 | 1 | 4 | 7 | 20 |
| Remaining directions | 17 | 0 | 6 | 16 | 39 |
| All development directions | 25 | 1 | 10 | 23 | 59 |

## Do the unique successes repeat?

The registered test uses **only the remaining 39 directions**. It requires
at least one Student-only and one PPO-only direction with two or more
successful seeds in the same family. One Eight and one Sixteen success do
not constitute replication within a family.

| Panel | Direction | Strict Student seeds | Strict Eight seeds | Strict Sixteen seeds |
|---|---|---|---|---|
| First 20 | `mine_R02` | 281, 283 | — | — |
| First 20 | `moonhill_R04` | — | 151 | 152 |
| First 20 | `gold_R02` | — | — | 153 |
| First 20 | `china_R04_rvs` | — | — | 151 |
| First 20 | `china_R11` | — | — | 151 |
| Other 39 | `brodi_R02` | — | 152, 153 | — |
| Other 39 | `china_R03` | — | — | 153 |
| Other 39 | `factory_R03` | — | 153 | — |
| Other 39 | `northeu_R02` | — | 152 | 153 |
| Other 39 | `northeu_R03` | — | 151 | 152, 153 |
| Other 39 | `xyy_R01` | — | 151 | — |

**The two-way test failed.** Eight repeated on `brodi_R02` and Sixteen on
`northeu_R03`, but no road in the 39 was Student-only. The two Student
successes on `mine_R02` came from the first panel and cannot supply the
missing side of the test.

## What can one fixed PPO driver add?

Across both panels, select the 33 directions where no Student finished
strictly, using Student results alone. Filtering for failures by all nine
drivers would exclude every PPO success. The six PPO drivers together
covered 10 of the 33 after the fact: exactly one driver finished strictly
on six directions, two on three and three on one.

Each row keeps one driver for all 59 starts. Count its additions above,
then subtract them from its [strict total](rescue-coverage.md) to find
how many of the 26 Student-covered directions it also finished strictly.

| Fixed driver | Added / 33 | Shared / 26 | Strict / 59 |
|---|---:|---:|---:|
| Eight 151 | 3 | 20 | 23 |
| Eight 152 | 2 | 18 | 20 |
| Eight 153 | 2 | 19 | 21 |
| Sixteen 151 | 2 | 19 | 21 |
| Sixteen 152 | 2 | 14 | 16 |
| Sixteen 153 | 4 | 21 | 25 |

These counts reuse the same exposed directions and training seeds. No
single driver covered all ten additions, and the union gives no way to
choose a driver before a start.

## Where the gaps overlap

- **Only assisted finishes:** `mine_R06`, `china_R09`, `china_R01`,
  `gold_R03`, `ice_R03`.
- **No finishes on the first 20:** `china_R13`, `forest_R03`, `mine_R05`,
  `china_R03_rvs`, `ice_R02`.
- **No finishes on the remaining 39:** `china_R01_rvs`, `china_R04`,
  `china_R08`, `china_R10`, `desert_R03`, `fairy_R02`, `fairy_R02_rvs`,
  `ice_I01`, `ice_I01_rvs`, `ice_R05`, `mine_R07`, `nemo_R02`, `village_R14`.

Student had 66 strict finishes in 177 starts, Eight 64 and Sixteen 62.
A high count of successful starts can coexist with fewer distinct roads
covered. There are six PPO drivers versus three students, with different
training histories and budgets. The 36-direction union is not a single
policy, a routing rule or a fair ranking of algorithms. The directions are
already exposed to researchers; the sealed reserve was not inspected.

## Reproduce offline

Use the private R68 archive and its verified inputs, R15 score records and
R20 recount. Use a fresh output directory. The 531-record audit used 0.94
CPU seconds (30 s limit), excluding the earlier driving studies. Local
summary SHA256:
`d98fac9123b6bbf8100684fdb36efd9edae3f0d099192f0398a8d06787e6b871`.

```bash
just coverage-complement --out runs/coverage-complement-local
just test tests/test_coverage_complement.py tests/test_student_development_coverage.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
