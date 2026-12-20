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
