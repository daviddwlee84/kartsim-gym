# Does explicitly reporting the teammate gap help a team?

[Shared blue boost](team-learning.md) · [Teammate identity](team-transfer.md) · [Evaluation](../learn/evaluation.md)

## Change one input, not the rules

Two drivers share the same frozen R4 radio adapter. In **Truth** each receives
the signed route gap to its teammate divided by 30. In **Zero** only that
number becomes zero for both learners. This is a numeric substitution, not
a missing-value flag. The presence mask still switches off when a teammate
retires. Peer geometry, teammate identity, shared gauge, blue slots and lock
state are unchanged inputs at a matched state. After actions diverge, the
world can of course differ. This tests one explicit signal, not whether the
cars can see one another or whether the team benefits from shared boost.

Use R4 seeds 11, 21 and 31 and both grids A (slots 0, 2) and B (slots 1, 3).
Both opponents run the original Home Expert. Run JS `6c631c8`, `village_R01`,
practice karts, reset 999, collisions, slipstream and shared gauge enabled,
catchup off. No new training. Match the six Truth races to their original
finishes, scores, impacts, contacts and blue boost counters. Replay all 12
command grids in a fresh environment and compare full packet digests.

The offline score awards 10, 8, 6 and 4 points in finish order and zero for
DNF. Equal times use slot order. A strict finish requires no rescue. For both
grids separately, Truth must improve summed team points without adding field
contact ticks or DNFs or losing strict finishes on either side. Do not infer
intentional cooperation from a higher score alone.

## Results

**Only grid A passed.** Truth earned 42 versus 40 points on A, but 44
versus 50 on B. In B the entire six-point loss came from seed 11. In the
other two B pairs the scores tied. Across both grids each mode scored more
in two pairs and tied in two. No one retired early or needed a rescue:
48/48 starts finished strictly in 12 races, not 48 independent tests.

Times are seconds for the two learners in increasing slot order. Points
and pair-contact ticks are Truth / Zero. Contact ticks include all four
karts; they do not assign fault to one team.

| Seed | Grid | Truth times | Zero times | Team points | Contacts |
|---|---|---|---|---:|---:|
| 11 | A | 103.504, 104.720 | 103.232, 104.896 | 14 / 12 | 188 / 235 |
| 11 | B | 103.216, 105.040 | 103.488, 104.128 | 12 / 18 | 200 / 174 |
| 21 | A | 105.872, 105.248 | 104.832, 103.328 | 18 / 16 | 123 / 121 |
| 21 | B | 104.128, 104.832 | 107.072, 104.224 | 16 / 16 | 121 / 177 |
| 31 | A | 105.488, 104.848 | 105.280, 104.128 | 10 / 12 | 186 / 194 |
| 31 | B | 103.040, 104.224 | 103.040, 104.240 | 16 / 16 | 210 / 210 |

Field contact ticks fell from 550 to 497 on A and 561 to 531 on B.
Leaving out one seed at a time keeps the reduction on A (6–55 ticks),
but on B removing seed 21 reverses it to 26 extra ticks.
Learner blue uses fell from 128 to 124 and 120 to 118 respectively. Those
changes alone do not show cooperation: A seed 21 earned more points even
though **both** learners took longer. Rank also depends on the opponents.
Keep the gap intervention separate from a training comparison or a test of
shared boost physics. The result does not establish a reliable team benefit.

All six Truth controls matched the R4 records. The study used 58.96 CPU
seconds including children (cap 300 s). Local summary SHA256:
`100330bc6ff71dc1ca786bc84ce157fd9b8f5bec42e592f4268f25d92a8be6dd`.

## Reproduce offline

Requires the prepared Home workspace, original Expert and local R4 shared-gauge
radio checkpoints and summaries for all three seeds. Use a fresh directory.

```bash
just team-gap-control --out runs/team-gap-control-local
just test tests/test_team_gap_control.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
