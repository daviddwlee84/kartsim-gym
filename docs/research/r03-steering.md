# What did three Students do near their first stall on reverse China R03?

[Recovery](../learn/recovery.md) · [R85 Live runs](wall-counterfactual.md) · [Forward and reverse finishes](paired-direction.md)

On `china_R03_rvs`, the first stalls of three Student runs spanned just
**0.435 m of recorded progress**. Around those stalls, all three issued no
steering input at **55 of 64 aligned offsets**, compared with **216 of 1,728**
earlier offsets. **Only the confirmation half exceeded the earlier range**
when comparing equal 32-decision intervals. Their complete commands matched
only once in the main window.

## How the stalls line up

Use the original progress and commands from the three R85 Live runs, with
no replay or new training. Let `P[k]` be progress after `k` decisions.
Find the first strict new high of at least 20 m for which no reading through
`P[k+32]` exceeds `P[k]` by more than 2 m. This is a stall in progress:
the readings can fall and rise again. None of the three runs recorded a
rescue through its confirmation point.

| Student seed | Start index k | Confirmation index | P[k] (m) | Change over next 32 decisions (m) |
| --- | ---: | ---: | ---: | ---: |
| 281 | 1817 | 1849 | 2664.863 | −0.437 |
| 282 | 1825 | 1857 | 2664.654 | +0.897 |
| 283 | 1838 | 1870 | 2664.428 | −0.152 |

The highest and lowest starting readings differ by about 0.435 m. The
indices differ by up to 21 decisions. Align each run to its own `k` and
compare commands at offsets −32 through +31. Command −1 reaches `P[k]`;
command 0 follows that reading. Only after command +31 can we confirm the
stall, **1.024 seconds after the anchor**. This retrospective alignment
cannot serve as a warning at offset 0. Equal offsets imply neither a shared
race clock nor the same physical position.

## Where could the stalls have occurred?

Assume an official start, only adjacent changes of road section as seen by
the progress tracker, and normal lap counting. Under those conditions the
three anchors and their confirmation windows fall on **lap 1, section 42**
(zero-based section numbering). The mapped gate distances put the latest
possible entry to section 42 at about 2624.694 m and the earliest entry to
section 43 at about 2703.748 m. All confirmation readings lie between
2660.412 and 2665.551 m, inside those bounds.

The preceding 32 decisions could include section 41. Crossing several gates
in one tick can break the distance calculation. The archive lacks the
per-tick gate transitions, lap and section records, vehicle coordinates and
headings needed to verify the assumptions or compare poses directly.

## How often did all three leave steering neutral?

Compare the main window with the 27 consecutive, non-overlapping windows
of 64 decisions immediately before it (offsets −1760 through −33). Count
one observation per offset across all three runs. Each historical range
below gives the smallest and largest counts in a single 64-offset window.

| Input pattern across all three | Main /64 | Earlier /1,728 | Earlier range /64 |
| --- | ---: | ---: | ---: |
| No steering key pressed | 55 | 216 | 0–42 |
| Same nonzero steering input | 0 | 452 | 0–39 |
| Same steering input, including neutral | 55 | 668 | 5–42 |
| Drift key released by all three | 64 | 1,633 | 32–64 |
| Identical complete command | 1 | 155 | 0–26 |

All 55 steering matches in the main window were neutral. At the other nine
offsets the steering inputs differed. Earlier, 452 of 668 steering matches
involved the same nonzero input, leaving 216 neutral matches. The main
window exceeded the highest earlier neutral count by 13 offsets.

All three kept the drift key released for the entire main window. This also
happened in **22 of 27 earlier windows**. Only at offset +1 did all five
inputs agree in the main window: steering, acceleration, drift, booster and
Exceed. Repeated commands can reflect a held input. Neutral steering does
not establish straight travel, and key states alone cannot establish a
physical drift, a collision or whether a requested boost took effect.

## Did the pattern stand out before the stall?

Split each of the 27 earlier windows into two consecutive halves, giving
54 reference intervals of 32 decisions each. Count offsets where all three
Students left steering neutral. Measure the longest uninterrupted sequence
of those offsets separately within each half, stopping at its boundary.

| Interval | All three neutral | Longest neutral sequence together (decisions) |
| --- | ---: | ---: |
| Earlier halves (range across 54) | 0–28 of 32 | 0–19 |
| Before the stall (−32 through −1) | 24/32 | 9 |
| Confirmation (0 through +31) | 31/32 | 29 |

Both measures stayed within the historical ranges before `k`. One earlier
half had more than 24 shared neutral offsets, and three had a longer sequence
than nine. Only during confirmation did both measures exceed all 54 earlier
halves. The 29 consecutive decisions lasted 0.928 seconds.

## What can this comparison tell us?

These adjacent windows reuse the same three runs on one known direction.
They provide context for the observed commands, with no independent trials
to establish a cause or estimate warning performance on other roads. We
identified `k` retrospectively using progress through `k+32`. The unusual
confirmation interval therefore supplies no advance warning at `k`. The
proposed six-model comparison was never run.
