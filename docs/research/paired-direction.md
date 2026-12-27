# How often did the same family and seed finish in both directions?

[Evaluation](../learn/evaluation.md) · [R69 coverage across nine drivers](coverage-complement.md)

**12 of 63 pairs finished both ways under either scoring rule.** Counting
every recorded finish adds one forward finish but no two-way pair. All 12 came
from two of the seven roads: six on `china_R02` and six on `village_I02`.

## What makes a pair?

The [R69 comparison](coverage-complement.md#the-comparison) summarized 59
development directions for nine family and seed combinations, giving 531
unique records. Seven roads had both a base name and its exact `_rvs`
counterpart. Match each base record to its reverse **within the same family
and seed label**. For example, Eight 151 and Sixteen 151 are separate labels.
The seven roads contribute 126 distinct records, or 63 pairs. We kept all
seven pairs for each label. This offline count added no runs or training.

The summary records two flags, `finished` and `strict`. Of 126 direction
records, 30 had both flags set, one had only `finished` set and 95 had
neither set. None had missing or contradictory flags. R69 counts a finish
as `strict` when the rescue count is zero. Counting all finishes requires
only `finished`.

## What changes when every finish counts?

The only additional finish was **Sixteen 152 on `china_R01` forward**.
The finish ledger records one rescue for that run. That label did not
finish in reverse. In fact, none of the nine labels
finished `china_R01_rvs`. Forward finishes rise from 16/63 to 17/63;
reverse finishes stay at 14/63. The four pair counts change from 12, 4,
2 and 45 to 12, 5, 2 and 44 (both, forward only, reverse only, neither).

Each direction has nine labels. The last column counts labels that succeeded
in both directions on the same road. That count is identical under both rules.

| Road | Forward strict | Forward finished | Reverse strict | Reverse finished | Same label both ways |
| --- | ---: | ---: | ---: | ---: | ---: |
| `china_R01` | 0/9 | 1/9 | 0/9 | 0/9 | 0/9 |
| `china_R02` | 7/9 | 7/9 | 7/9 | 7/9 | 6/9 |
| `china_R03` | 1/9 | 1/9 | 0/9 | 0/9 | 0/9 |
| `china_R04` | 0/9 | 0/9 | 1/9 | 1/9 | 0/9 |
| `fairy_R02` | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 |
| `ice_I01` | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 |
| `village_I02` | 8/9 | 8/9 | 6/9 | 6/9 | 6/9 |

**Seven of 14 directions had zero finishes:** `china_R01_rvs`,
`china_R03_rvs`, `china_R04` and both directions of `fairy_R02` and `ice_I01`.

**Two of seven roads had finishes both ways:** `china_R02` and `village_I02`.
Requiring at least one label to succeed both ways covers 2/7 roads. Allowing
different labels for the two directions also covers 2/7. Both results hold
for `strict` and for `finished`.

## How do strict finishes overlap?

Each pair occupies one of four columns. **Neither** means neither direction
met the strict criterion. A pair in **Both** contributes to both directional
totals: forward has 12 + 4 = **16/63**, reverse has 12 + 2 = **14/63**.

| Family | Both | Forward only | Reverse only | Neither | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight | 4 | 2 | 0 | 15 | 21 |
| Sixteen | 3 | 1 | 2 | 15 | 21 |
| Student | 5 | 1 | 0 | 15 | 21 |
| All | 12 | 4 | 2 | 45 | 63 |

The same pairs grouped by road give nine pairs per row. Adding the two
tables together would count every pair twice.

| Road | Both | Forward only | Reverse only | Neither | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `china_R01` | 0 | 0 | 0 | 9 | 9 |
| `china_R02` | 6 | 1 | 1 | 1 | 9 |
| `china_R03` | 0 | 1 | 0 | 8 | 9 |
| `china_R04` | 0 | 0 | 1 | 8 | 9 |
| `fairy_R02` | 0 | 0 | 0 | 9 | 9 |
| `ice_I01` | 0 | 0 | 0 | 9 | 9 |
| `village_I02` | 6 | 2 | 0 | 1 | 9 |

On `china_R02`, seven labels succeeded forward and seven in reverse. Only
six succeeded both ways. The two one-way successes belong to different
labels, so they cannot form a seventh two-way success.

## Which families repeated the result across seeds?

Each cell counts seeds with strict finishes **in both directions on that
road** out of three seeds in the family. Parentheses identify those seeds.

| Road | Eight | Sixteen | Student |
| --- | --- | --- | --- |
| `china_R01` | 0/3 | 0/3 | 0/3 |
| `china_R02` | 2/3 (152, 153) | 1/3 (151) | 3/3 (281, 282, 283) |
| `china_R03` | 0/3 | 0/3 | 0/3 |
| `china_R04` | 0/3 | 0/3 | 0/3 |
| `fairy_R02` | 0/3 | 0/3 | 0/3 |
| `ice_I01` | 0/3 | 0/3 | 0/3 |
| `village_I02` | 2/3 (151, 153) | 2/3 (151, 153) | 2/3 (281, 283) |

Five of 21 cells reached the descriptive threshold of at least two seeds:
Eight and Student on `china_R02`, and all three families on `village_I02`.
Sixteen reached both directions on `china_R02` with seed 151 alone.

## How many roads did each label cover?

Each column counts strict finishes over the same seven roads. Forward is the
baseline. Both counts only the roads shared by the forward and reverse
successes for that label.

| Family | Seed | Forward /7 | Reverse /7 | Both /7 |
| --- | ---: | ---: | ---: | ---: |
| Eight | 151 | 2 | 1 | 1 |
| Eight | 152 | 2 | 1 | 1 |
| Eight | 153 | 2 | 2 | 2 |
| Sixteen | 151 | 2 | 3 | 2 |
| Sixteen | 152 | 0 | 0 | 0 |
| Sixteen | 153 | 2 | 2 | 1 |
| Student | 281 | 2 | 2 | 2 |
| Student | 282 | 2 | 1 | 1 |
| Student | 283 | 2 | 2 | 2 |

## Which two drivers matched the directional coverage of all nine?

**Sixteen 151 and Sixteen 153 were the only duo to match the full group's
strict coverage of 6/14 directions.** Sixteen 151 was
the only driver to cover 5/14: both ways on `china_R02` and `village_I02`,
plus `china_R04_rvs`. Only Sixteen 153 added `china_R03` forward.
Seven directions had no finishes (`finished`), and eight had no rescue-free
finishes (`strict`). The difference was Sixteen 152's finish with one rescue on
`china_R01` forward.

The published road totals, named two-way finishers and individual totals
allow only one assignment of the 126 `strict` flags (nine labels × 14
directions). We checked all 36 two-driver combinations after seeing the
results. For each fixed combination, we counted a direction once if either
driver had a strict finish there.

Strict coverage in both directions peaked at **2/7 roads**: `china_R02`
and `village_I02`. The rule for sharing a road changed who reached that mark:

- **30/36 combinations** covered both roads when one driver had to finish
  both ways on each road. The driver could change between roads.
- **31/36 combinations** covered both when drivers could split directions.
  Only Eight 151 and Sixteen 153 joined the list: on `china_R02`, Eight 151
  finished forward and Sixteen 153 in reverse. Each finished both ways on
  `village_I02`.

This reconstruction relies on the published audit for completeness of the
underlying records. We did not recheck those records or rerun races for
this comparison. The retrospective counts cannot tell us which driver to
deploy before a race or how well the combination would generalize.

## What if we selected drivers using only the other six roads?

In each of seven folds we set aside both directions of one road. We ranked
the nine drivers and the 36 duos separately by strict coverage across the
other 12 directions. A duo scored once per direction if either driver
succeeded. We gave equal weight to all ties for first place and calculated
exact expectations across the 14 directions without rerunning any races.

| Selection rule | Recorded attempts used | Expected directions covered (out of 14) |
| --- | ---: | ---: |
| One top driver for both directions (baseline) | 14 | 37/10 |
| One top duo for both directions; pick either member with equal probability per direction | 14 | 407/112 |
| One top duo for both directions; count either member's success (union) | 28 | 239/56 |
| Choose each direction's top driver using only the six results in that direction | 14 | 16/5 |

**The union used twice as many attempts.** Its coverage rate exceeded the
baseline by +159/3920 (about 4.06 percentage points). Only three directions
contributed to the gain of 159/280 expected directions: `china_R02` forward (+1/2),
`china_R03` forward (+1/8) and `china_R04_rvs` (−2/35). Across the 560 ways
to break driver and duo ties freely in each fold, the difference ranged
from −1 to +3 directions.

At equal cost, choosing uniformly among the top duos and then randomly
selecting one member per direction fell 0.472 percentage points below the
baseline. This result applies only to that particular random selection rule.

Ranking by direction fell **1/2 direction (3.57 percentage points)** below
the baseline in expectation, entirely on `china_R02` forward. Breaking ties
separately gave a difference of −2 to +1 directions. The positive endpoint
required different outcomes from the same five tied drivers on `china_R04_rvs`:
the direction-specific rule had to pick Sixteen 151, the sole finisher there,
while the baseline picked someone else.
Requiring both methods to pick the same driver from identical lists within
a fold narrowed the range to −1 to 0 without changing the expectation.

These ranges measure sensitivity to tie breaking. They are not confidence
intervals. We had already seen the full table, and any two folds shared five
roads for ranking. The union credits two attempts per direction and cannot
predict the outcome of a single deployment. This retrospective comparison
cannot establish how well the rules generalize to new roads.

## What could the source records verify?

An independent count from the R69 summary matched all 63 pairs under both
rules. A separate check reconstructed both flags for all 126 records from
archived outcomes and rescue counts where available, without rerunning races.

- **Student:** All 42 runs recorded kart ID 0 at runtime. Rescue events
  matched the change in the rescue counter in every run. Both measurements
  came from the same probe.
- **PPO (Eight and Sixteen):** The finish ledger lists 19 finishes with zero
  rescues and one with a single rescue. It lacks per-tick events for a recount.
  **Rescue counts are unknown for all 64 PPO runs that did not finish.**
  The 20 finishes have action files specifying kart 0, covering both directions
  in seven of 42 PPO pairs. The other runs have only the batch specification.
  No PPO run has a recorded runtime kart ID.

For each of the 63 pairs, both labels trace through the source plans to the
same verified weights file. No run recorded a hash of the weights at load
time. The pairing therefore rests on family and seed labels. These records
cannot establish how a rescue affected an outcome.

All seven roads were already exposed during development. The same labels
and roads recur, so the 63 pairs are dependent. The counts cannot establish
that one direction is harder, rank the families or predict performance on
unseen roads.
