# Which karts made contact after the coast?

[Evaluation](../learn/evaluation.md) · [96-decision comparison](rival-coast-horizon.md) · [Rival selection](grid-rival-lift.md)

**R102 · 2026-12-27.** All 52 records matched. Only one of the three
delayed first impacts involved the selected rival on both branches. Two
long contacts explain 40 of the 42 impact ticks on eight-kart slot 1.
The attribution check passed. The four-step coast remains rejected.

## Passive measurement

R102 repeats all 13 selected approaches and four branches on familiar
`village_R01`: seed-41 Set with Home expert rivals, practice karts, reset
999, JS `6c631c8`, collisions and slipstream on, catchup off. Keep the
R101 Normal/Lift and Live/Coast interventions unchanged. No training,
upstream refresh, reserved layouts or new policy inputs.

In a temporary build only, log each simulator pair response at its source
with the two seat indices and whether each side had positive strength.
One **contact** counts if either direction produces a response. An
**impact** requires positive strength on the focal side, matching R101.
After each two-tick decision compare the field contact increment and every
seat's impact increment to the trace. Require exact R101 record equality:
opening and prefix hashes, commands, proposals, recorded frames and outcomes.
These checks cover the recorded state, not every internal physics variable.

Use 192 ticks of 16 ms per branch, numbered from 1 in the R101 window.
Count distinct focal ticks, pair-ticks (two partners can share a tick),
consecutive runs of each pair and approaches with any contact separately.
One absent tick breaks a run. The first positive focal impact identifies
the partner for the delay comparison. Multiple simultaneous first partners
or missing evidence leave identity unknown. Seat numbers start at zero.

## Which partner was hit first under Lift?

Each cell gives partner slot at relative physics tick (decision). None of
these first impacts was ambiguous.

| Karts / focal | Selected rival | Live | Coast | Interpretation |
|---|---:|---|---|---|
| 3 / 0 | 2 | 2 at 51 (26) | 1 at 130 (65) | Different partner. Live also hit 1 later, at 145. Coast never hit 2. |
| 8 / 1 | 0 | 0 at 57 (29) | 0 at 88 (44) | Same rival. Coast later hit 7 as well. |
| 8 / 2 | 1 | 6 at 37 (19) | 6 at 80 (40) | Same third kart. Coast later hit the selected rival at 131. |

Eight-kart slot 1 accounts for **42/60 Lift Coast ticks (70%)** but only
**4/19 bouts (21%)** and **1/9 affected approaches**. Against slot 0 the
intervals were 88 and 98–124 (1 + 27 ticks); against slot 7 they were 156
and 158–170 (1 + 13). The long intervals alone account for 40/42 ticks
(432 and 208 ms of sampled contact). A one-tick gap splits the last two
intervals. This definition cannot measure damage or impact severity.

## Focal results

Each decision's reconstructed field count and every seat's impact count
matched R101 across 4,992 decisions (9,984 measured ticks). All focal
contact intervals here also had positive focal strength, with no overlapping
partners on the same tick. Thus focal ticks equal focal pair-ticks in this
sample. The two target columns count approaches touching the selected
rival or another kart; an approach may count in both.

| Branch | Ticks | Bouts | Approaches / 13 | Selected | Other |
|---|---:|---:|---:|---:|---:|
| Normal Live | 31 | 7 | 3 | 2 | 1 |
| Normal Coast | 6 | 6 | 4 | 0 | 4 |
| Lift Live | 32 | 22 | 9 | 8 | 3 |
| Lift Coast | 60 | 19 | 9 | 7 | 5 |

Under Lift, selected-rival ticks rose from 26 to 36 and third-kart ticks
from 6 to 24. The apparent increase in ticks depends heavily on one start.
The following cells show **ticks / bouts**, with a dash for no contact.

| Karts | Focal | Rival | Normal Live | Normal Coast | Lift Live | Lift Coast |
|---|---|---|---|---|---|---|
| 3 | 0 | 2 | – | 1/1 | 2/2 | 1/1 |
| 3 | 2 | 1 | 14/3 | – | 2/2 | 2/2 |
| 5 | 0 | 2 | – | – | – | 1/1 |
| 5 | 2 | 4 | – | 1/1 | 1/1 | 1/1 |
| 5 | 3 | 2 | 1/1 | – | 15/5 | 1/1 |
| 5 | 4 | 1 | – | – | – | – |
| 8 | 0 | 7 | – | – | – | – |
| 8 | 1 | 0 | – | 1/1 | 2/2 | 42/4 |
| 8 | 2 | 1 | 16/3 | – | 4/4 | 2/2 |
| 8 | 3 | 5 | – | 3/3 | 3/3 | 8/5 |
| 8 | 4 | 7 | – | – | 2/2 | – |
| 8 | 6 | 4 | – | – | 1/1 | 2/2 |
| 8 | 7 | 5 | – | – | – | – |

These dependent starts cover one road and adapter. The telemetry identifies
the partner, not fault or tactical intent. Next, test one neutral decision
at the same offset against Live and four on all 13 Normal/Lift pairs. Require
fewer Lift approaches with selected-rival contact, no new third-kart or
Normal contacts, no extra rescues and no mean progress loss at each size.
Report durations and the result excluding eight-kart slot 1 separately.

## Reproduce locally

Requires the [original archives](rival-coast-control.md#reproduce-locally),
the prepared pinned workspace and `runs/rival-coast-horizon-r101` with the
exact R101 report, plan and 52 branch files. Use a fresh output directory.

```bash
just rival-contact-pairs --archive "$ARCHIVE" --out runs/rival-contact-pairs-r102
just test tests/test_rival_contact_pairs.py
```

Each branch file stores the R101 digest and one list per tick. Rows are
`[lower slot, higher slot, lower positive, higher positive]`. The summary
retains inclusive intervals for every focal partner. Raw per-grid JSONL
includes the reset-to-window prefixes; these do not enter the counts.

38.78 CPU seconds including children (180 s cap), 34.38 s elapsed. Report
SHA256 including timing: `33012bec4396172adee7468021f964ba58f0a97135bc36befb25f568251d1be3`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
