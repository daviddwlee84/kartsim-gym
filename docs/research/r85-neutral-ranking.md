# Is neutral steering more common just before a stall?

[Recovery](../learn/recovery.md) · [R85 Live runs](wall-counterfactual.md) · [Steering around a first stall](r03-steering.md)

At the same decision index on the same road direction, the run closer to
its first stall had more neutral steering in **5 of 14 pairs**, the same
amount in five and less in four. **Four of the five wins involved just two
reused control windows.** These comparisons do not establish an advance
warning. Even the result for elapsed time alone depends on how we pair runs.

## What was known at the decision point?

Use 30 archived R85 Live runs: Student seeds 281, 282 and 283 on ten road
directions. All 30 eventually had a first stall. At each decision boundary
`t` on a 32-decision grid, count how often neither steering key was pressed
in the preceding 32 commands, from `t−32` through `t−1`. Divide by 32.
Pressing both keys does not count as neutral. The commands alone cannot
establish the kart's heading or path.

The input uses past commands. The labels and eligibility use later records.
Write `k` for the retrospectively identified first stall onset. Of 1,765
candidate boundaries, exclude 1,003 where `k` was already reached, then
nine under the rescue rule. That rule checks for a rescue through the next
64 decisions. No remaining window lacked the required follow-up.

- **23 positives:** `k` falls in the next 32 decisions (`t < k ≤ t+32`).
- **730 negatives:** `k` falls later than `t+32`. A negative window can
  come from a run that becomes positive later.

Give a pair one point if the positive has a higher neutral fraction, half
a point for a tie and zero for a lower fraction. A win here describes the
ordering of two windows. It says nothing about which driver finished.

## Compare each run with its own past

Pair each eligible positive with every earlier negative from the same run.
This yields **574 pairs in 23 runs across nine roads**: 91 wins, 109 ties
and 374 losses. The rescue filter removed the positive from seven other
runs, leaving their 156 negatives unpaired. `ice_R02` had no comparable run.

Average the pair credits within each run, then average the comparable runs
equally within each road, then give each of the nine roads equal weight.
The score is **0.362321**. Pooling the 574 credits directly would give more
weight to runs with more earlier windows.

**Time alone wins 574/574.** Every positive is later than its own controls
by construction. The comparison also spans different parts of the route.
It cannot tell us whether steering adds information beyond elapsed time.

## Compare different seeds at the same time

Now require the same road direction and the same `t`, pairing every positive
with every eligible negative from another seed at that point. Ten of the 23
positives and 12 of the 730 negatives qualify. The other 13 positives and
718 negatives have no match. The future rescue filter separately rules out
four potential pairs involving three candidate positives. They are unscored.

The **14 pairs use 22 distinct windows from 18 runs**. They form eight
groups, each defined by one direction and decision index. Average pair
credits within each group, groups equally within each road, then the six
represented roads equally. Four roads have no comparison: `forest_R03`,
`ice_R02`, `mine_R05` and `mine_R07`.

| Road | Decision indices | Wins | Ties | Losses | Road score |
| --- | --- | ---: | ---: | ---: | ---: |
| `china_R08` | 288 | 2 | 0 | 0 | 1 |
| `china_R10` | 288 | 0 | 1 | 1 | 1/4 |
| `china_R13` | 224, 512 | 0 | 2 | 1 | 3/8 |
| `desert_R03` | 3072, 3136 | 0 | 2 | 1 | 3/8 |
| `ice_R05` | 512 | 1 | 0 | 1 | 1/2 |
| `nemo_R02` | 640 | 2 | 0 | 0 | 1 |
| Six roads | Eight groups | 5 | 5 | 4 | 7/12 |

For example, `china_R13` has a tie and a loss at 224, worth 1/4 together,
then a single tie at 512, worth 1/2. Giving the two times equal weight yields
3/8. Across roads the score is **7/12 (0.583333)**. A score based only on
direction and `t` ties every pair and earns **1/2**. Even at equal `t`,
absolute progress differences ranged from 2.527 to 190.468 m. The drivers
could be negotiating different sections of the road.

On `china_R08` at 288, two positives beat the same seed 282 negative.
The same pattern occurred on `nemo_R02` at 640. Together these two groups
contribute 1/3 of a possible point, or **4/7 of the observed score**.
The 14 pairs are dependent.

## How much do the two shared controls matter?

Each of these ten post hoc checks starts from the same 14 pairs and reuses
their original credits. Recalculate the averages within groups, then within
roads, then across roads. Counts of positive and negative windows below
refer to distinct windows still in a pair.

### Remove one road at a time

Removing either `china_R08` or `nemo_R02` brings the score down to **1/2**,
the time-only baseline. Across all six omissions the scores span 1/2 to 13/20.

| Road omitted | Pairs | Positives | Negatives | Groups | Roads | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `china_R08` | 12 | 8 | 11 | 7 | 5 | 1/2 |
| `china_R10` | 12 | 9 | 10 | 7 | 5 | 13/20 |
| `china_R13` | 11 | 8 | 9 | 6 | 5 | 5/8 |
| `desert_R03` | 11 | 8 | 9 | 6 | 5 | 5/8 |
| `ice_R05` | 12 | 9 | 10 | 7 | 5 | 3/5 |
| `nemo_R02` | 12 | 8 | 11 | 7 | 5 | 1/2 |

### Use each shared negative once

Keep one positive opposite seed 282 on each of the two roads. The table
lists all four choices of retained positive seeds.

| `china_R08` at 288 | `nemo_R02` at 640 | Score |
| ---: | ---: | ---: |
| 281 | 281 | 7/12 |
| 281 | 283 | 7/12 |
| 283 | 281 | 7/12 |
| 283 | 283 | 7/12 |

All four choices reduce the pair count from **14 to 12** and the positive
window count from **10 to 8**. All 12 negatives, eight groups and six roads
remain. Both pairs in each affected group originally won, so retaining
either one leaves the group mean at 1. The surviving pair in each group
doubles its weight from **1/12 to 1/6**. That explains the unchanged 7/12.
These checks reuse the same outcomes and provide no independent validation.

## Why the scores cannot measure improvement

Both analyses reuse the same archive. Changing the pairing rule changes
which runs and roads contribute, how much weight each comparison receives
and what time alone can predict. Subtracting 0.362321 from 0.583333 cannot
measure a gain in warning performance. The future rescue exclusions also
require information unavailable at `t`.

All 30 runs on the ten directions had a first stall, including the seven
whose positive windows the rescue rule excluded. The 30 corresponding R68
keys overlap this set, and R87 supplies intervention controls. Neither adds
a separate group of uninterrupted runs that stayed stall-free throughout.
With zero such runs, we cannot estimate how often an alert would fire on a
whole run without a stall. These comparisons also cannot establish causation
or performance on unseen roads.

## What was checked?

Independent offline calculations reproduced both rankings. The early record
covered the rules, scoring functions and matching keys. The command-line
wrapper for the same-time analysis came **after the within-run output**.
It reused the original functions for labeling, matching, feature calculation
and ranking. The wrapper was recorded and archived separately before the
logged start of the same-time calculation. Local timestamps and logs cannot
independently establish the first calculation time, which code actually ran
or whether it ran only once. No new simulator runs were needed.
