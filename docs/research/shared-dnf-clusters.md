# Where do all nine drivers fail together?

[Coverage audit](coverage-complement.md) · [First stalls](stall-trace.md) · [Evaluation](../learn/evaluation.md)

**Four of the 18 directions with no finish had a same-outcome cluster across
all three driver families.** On `ice_I01_rvs`, all nine drivers ended in
`noProgress` within 0.386 m of one another in route progress. Their races
lasted 273–474 decisions. This makes it a useful replay candidate, not proof
that they encountered the same obstacle.

## Freeze the denominator and the window

Use the [R69](coverage-complement.md) directions on which no driver finished,
not the five additional directions with assisted finishes. Match the original
R15 PPO and R68 Student records to the 531 audited endpoints, then extract the
162 non-finishes on those 18 roads. Eight and Sixteen use seeds 151–153;
Student uses 281–283. All used official starts, kart 0, reset 999 and stock
JS `6c631c8`. These are previously inspected development roads.

Within a road, check every closed 20 m interval beginning at an observed
terminal progress value, separately for each terminal outcome. Require at
least two seeds **from each family** in the same interval. Do not chain
adjacent endpoints into a wider group. Prefer a qualifying window, then the
most drivers, shortest span and earliest start. Report 5 m and 50 m as
sensitivity checks only. The study passes if any road meets the 20 m rule.

## Results

| Direction | Outcome | Terminal progress range (m) | Eight | Sixteen | Student |
|---|---|---:|---:|---:|---:|
| `china_R01_rvs` | `noProgress` | 2,946.007–2,946.412 | 2 | 2 | 3 |
| `china_R03_rvs` | `noProgress` | 2,665.331–2,665.683 | 2 | 3 | 2 |
| `forest_R03` | `fell` | 744.817–744.822 | 2 | 2 | 2 |
| `ice_I01_rvs` | `noProgress` | 193.961–194.347 | 3 | 3 | 3 |

Exactly these four directions qualified at all three widths. Across all 162
records there were 92 `noProgress`, 46 `fell` and 24 `stuck` outcomes. The
other 14 directions did not meet the rule. For example, six `ice_I01`
drivers fell within 0.008 m in route progress, but only one was a Student.

Route progress is not a world position. A rollback, a rescue or a fall can
move the endpoint away from the first loss of control. The audit does not
attribute a failure to a wall, identify a common heading or measure recovery.

## Which outcomes accounted for a majority?

**Between 5 and 16 of the 18 directions had a `noProgress` majority** (at least
5 of 9 drivers). The reported windows establish three: `china_R01_rvs` and
`china_R03_rvs` each had at least 7, and `ice_I01_rvs` had all 9. On `forest_R03`
and `ice_I01`, at least 6 of 9 fell. A majority can occur even when a window
misses the two-per-family threshold, as on `ice_I01`.

These five directions account for at least 23 `noProgress` and 12 `fell`
outcomes, leaving 10 of their 45 labels unspecified. The other 13 directions
therefore had **59–69 `noProgress`, 24–34 `fell` and 14–24 `stuck`**. These
ranges cannot be combined freely: the counts must sum to 117.

Without a `noProgress` majority anywhere among those 13, the maximum would be
13 × 4 = 52. Each majority direction adds at most 5, so reaching 59 requires
at least two. The totals cannot identify which ones.

The bounds are attainable under the published constraints. Assigning all 10
unspecified labels to each outcome in turn leaves totals of (59, 34, 24),
(69, 24, 24) or (69, 34, 14), respectively. For 59, two directions can have
9 and 6 `noProgress` outcomes and the other 11 can have 4 each. For 69, four
can have 6 each and nine can have 5 each. In these hypothetical examples,
the remaining endpoints within each direction are at least 60 m apart in
route progress and at least 60 m from any reported group on that direction.
This preserves the same four qualifying directions at all three window widths.

With one terminal label per run, the three outcomes cover all 162 runs,
leaving no separate timeout label. Whether a truncation flag also fired on
the same step is unknown.

## Reproduce offline

Requires the private R69 archive and its verified R15, R20 and R68 inputs.
No new simulator runs or training were required. The audit used 1.10 CPU
seconds (30 s limit). Local summary SHA256:
`f0cb348b8b644d420ef79b275437d5498f6e9ace6195b9b65f239fe1d554323e`.

```bash
just shared-dnf-clusters --out runs/shared-dnf-clusters-local
just test tests/test_shared_dnf_clusters.py tests/test_coverage_complement.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
