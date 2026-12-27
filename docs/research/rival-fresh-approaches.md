# Does the original driver respond on different approaches?

[Evaluation](../learn/evaluation.md) · [Original screen](grid-rival-lift.md) · [Pair telemetry](rival-contact-pairs.md)

**R106 · 2026-12-27 · Coverage gate passed.** The focal command stayed
unchanged during the rival intervention on all 16 usable approaches. One
approach diverged later, beginning with Exceed at offset 46. This is a
late command difference, with no evidence yet of deliberate avoidance.

## Frozen before screening

R106 uses two previously exposed [development roads](driving-panel.md),
`china_R07` then `wkc_R04`. On each, run grids of 3, 5 and 8, each with
R13 Single 141 then Eight 142 as all nonfocal drivers. Use focal slots
0, floor(n/2), n−1 in order. These 36 starts are the full budget. No
replacement, threshold adjustment or second encounter within a start.
Keep the seed-41 Set focal driver with frozen Home expert, JS `6c631c8`,
practice karts, deterministic reset 999, collisions and slipstream on,
catchup off. Local inputs only; no training, upstream refresh or reserve.

Use the first qualifying pre-action observation at decisions 128–1023,
stopping the screen if any seat retires. Search nearest first for a kart
4–15 m ahead within 2.5 m laterally and 1.5 m vertically, closing at least
0.5 m/s. Resolve the opposing seat by unique reciprocal distance within
1 mm. Compare each pre-action SHA256 over joint commands and packets with
the original 13 R101 openings and prior accepted starts. Also reject repeat
128-decision histories among accepted starts. The track and opponent
digests must differ from Home and its expert. Unique histories need not be
statistically independent; the same drivers and roads recur.

Run the original policy on both branches. Match the opening and first
approach exactly. At offsets 0–15 only replace the selected rival's
Forward proposals with Neutral under Lift. Verify the first edit affects
only that seat. Require an actual edit and lower mean rival forward speed
on observations 1–15. Report ineffective pairs too. This speed check can
include contact, so it is a manipulation check, not an independent label.

Use **96 decisions including the trigger** (0–95). Compare focal actions
after the first edit, excluding the first decision containing contact,
rescue or retirement for either the focal or target in either branch and
everything later. Report offsets through 15 separately. The gate is sample
coverage: at least two distinct effective approaches per grid size with at
least one common decision. An event contributes at most once per head.
The full-window contact and progress comparison retains all paired starts,
including cases without a common decision. Measure signed route metres
from the trigger; stop on focal or target retirement and mark truncation.

## Screen and paired outcomes

All 36 initial hashes at decision 128 were distinct. No prior or within-run
opening matched. Nineteen screens reached the cap without an approach; none
ended in retirement. All 17 pairs matched through the trigger. Lift changed
234 Forward proposals; every pair had lower mean rival forward speed.
Ten common windows stopped at contact, including one with no eligible
decision. Seven lasted to the horizon. All 34 race continuations completed
96 decisions with no rescues or retirements.

**Pairs** are qualifying, edited and slower starts. **Usable** adds the
nonempty common-window requirement. **Changed** counts usable starts with
any pre-contact difference. **T**, **O** and **Any** count paired starts
with focal contact against the target, a third kart or either over all 96
decisions, Normal → Lift. Categories overlap. Δm is mean focal progress
under Lift minus Normal among all pairs. Groupings below reuse the same
starts. The 16 usable pairs alone averaged −3.094 m.

| Group | Starts | Pairs | Usable | Changed | T | O | Any | Δm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 36 | 17 | 16 | 1 | 1→4 | 3→5 | 4→7 | −4.327 |
| china_R07 | 18 | 10 | 10 | 0 | 1→3 | 1→2 | 2→4 | −5.672 |
| wkc_R04 | 18 | 7 | 6 | 1 | 0→1 | 2→3 | 2→3 | −2.405 |
| 3 karts | 12 | 3 | 3 | 0 | 0→1 | 0→0 | 0→1 | −12.274 |
| 5 karts | 12 | 7 | 7 | 1 | 0→2 | 0→1 | 0→2 | −2.338 |
| 8 karts | 12 | 7 | 6 | 0 | 1→1 | 3→4 | 4→4 | −2.910 |
| Single 141 | 18 | 4 | 3 | 0 | 1→3 | 0→2 | 1→3 | −9.712 |
| Eight 142 | 18 | 13 | 13 | 1 | 0→1 | 3→3 | 3→4 | −2.670 |

### Crossed screen denominators

Every cell below has **three scheduled starts**. Counts are paired / usable.
The missing slot IDs in the event table are the capped misses.

| Road | Opponent | 3 karts | 5 karts | 8 karts |
|---|---|---:|---:|---:|
| china_R07 | Single 141 | 0 / 0 | 1 / 1 | 1 / 1 |
| china_R07 | Eight 142 | 2 / 2 | 3 / 3 | 3 / 3 |
| wkc_R04 | Single 141 | 0 / 0 | 1 / 1 | 1 / 0 |
| wkc_R04 | Eight 142 | 1 / 1 | 2 / 2 | 2 / 2 |

### Individual first approaches

C = china_R07, W = wkc_R04, S = Single 141, E = Eight 142. Grid/slot and
target use zero-based seat IDs. Cut is the decision number from reset.
Edits counts changed target commands; Δv is the target's mean forward
speed change (m/s); N is common decision count. A dash means no focal
contact. Only W/E 5/4 had any focal command changes in its common window.

| Road / rival | Grid / slot | Cut | Target | Edits | Δv | N | Normal | Lift | Δm |
|---|---|---:|---:|---:|---:|---:|---|---|---:|
| C/E | 3/0 | 338 | 1 | 16 | −4.682 | 7 | – | T | −36.823 |
| C/E | 3/1 | 771 | 2 | 16 | −5.005 | 14 | – | – | 0.000 |
| C/S | 5/2 | 398 | 0 | 16 | −3.720 | 11 | – | T | −23.587 |
| C/E | 5/0 | 166 | 1 | 11 | −2.526 | 94 | – | – | 0.000 |
| C/E | 5/2 | 160 | 0 | 12 | −2.558 | 90 | – | – | 0.000 |
| C/E | 5/4 | 128 | 1 | 16 | −4.707 | 95 | – | – | 0.000 |
| C/S | 8/4 | 128 | 5 | 14 | −2.247 | 1 | T | TO | +3.686 |
| C/E | 8/0 | 877 | 5 | 16 | −4.518 | 95 | – | – | 0.000 |
| C/E | 8/4 | 128 | 5 | 14 | −4.312 | 95 | – | – | 0.000 |
| C/E | 8/7 | 525 | 1 | 16 | −5.156 | 34 | O | O | 0.000 |
| W/E | 3/0 | 128 | 1 | 16 | −5.191 | 95 | – | – | 0.000 |
| W/S | 5/2 | 134 | 1 | 13 | −2.930 | 4 | – | TO | +5.108 |
| W/E | 5/0 | 518 | 1 | 16 | −7.519 | 95 | – | – | 0.000 |
| W/E | 5/4 | 503 | 2 | 8 | −1.595 | 95 | – | – | +2.110 |
| W/S | 8/0 | 482 | 2 | 3 | −0.150 | 0 | – | – | −24.053 |
| W/E | 8/0 | 511 | 4 | 16 | −5.351 | 15 | O | O | 0.000 |
| W/E | 8/4 | 526 | 2 | 15 | −4.582 | 5 | O | O | 0.000 |

### What changed before contact?

During offsets 0–15, **0/16** usable events differed on acceleration or
any other head (187 common decisions). Through 95, **1/16** differed on
acceleration and **1/16** on other heads, the same W/E 5/4 event. Of 845
dependent decisions, 40 differed, all in this single event. The first
differences were Exceed at 46, drift 47, steering 48, acceleration 49
(Neutral → Forward) and booster 51. Acceleration differed at seven offsets.
Neither focal nor target touched another kart during that window. Other
karts did touch each other. No override was applied to the focal driver.

In W/S 8/0 the target contacted seat 5 at offset 7, before its first
editable Forward at 13. The speed check passed but no clean comparison
remained. This event stays in contact and progress denominators only.
Single contributed just 16 common decisions in total versus 829 for Eight;
the unequal exposure precludes a driver ranking. The pooled coverage test
does not guarantee coverage within each crossed cell.

### Did new focal contact always accompany less progress?

**No.** We chose this question, the filters and the test for a strictly
negative Δm after seeing the event table. Contact and progress use all 96
decisions (offsets 0–95). Requiring `N > 0` simply selects pairs with at
least one common decision after the first edit and before either branch's
first focal or target event. The case reused in [R111](rival-exceed-echo.md)
was W/E 5/4 at cut 503.

Each fraction counts pairs with contact under Lift among those without
that type of contact under Normal. The three O→O pairs qualify for the
target denominator only. TO counts once in each category.

| Pairs selected | Count | New contact (Any) | New target contact (T) |
|---|---:|---:|---:|
| All | 17 | 3/13 | 3/16 |
| Excluding the R111 case | 16 | 3/12 | 3/15 |
| `N > 0` | 16 | 3/12 | 3/15 |
| `N > 0`, excluding the R111 case | 15 | 3/11 | 3/14 |

Both definitions picked out the same three pairs in every row. The focal
progress differences (Lift minus Normal) were −36.823 m on C/E 3/0,
−23.587 m on C/S 5/2 and **+5.108 m on W/S 5/2** (–→TO). The last pair
disproves a universal loss. Lift changed rival commands, so these windows
cannot isolate the effect of contact or establish whether the focal driver
would finish a full race without rescue. We used only the published table,
without rerunning races or independently verifying the recorded prefixes.

## Next diagnostic

Freeze the 16 usable windows. At both ego anchors, exchange only the peer
measurements under matching masks and check the first differing decision
against zeroed measurements and the solo actor. Require identical factual
commands before scoring. This tests whether the late Exceed change depends
on rival observations or can be reproduced by the focal state alone.
One positive case would still need replication on independent starts.

## Reproduce locally

Use the pinned workspace with both roads prepared, the original private
[R100 inputs](rival-coast-control.md#reproduce-locally) and both R13 actors
under `r13-fresh-a/out/study/{single,eight}/actor.pt`. Keep the original
R101 report and Normal Live records in `runs/rival-coast-horizon-r101`.
The output must be fresh. The plan records hashes, schedule and rules.

```bash
just rival-fresh-approaches --archive "$ARCHIVE" --out runs/rival-fresh-approaches-r106
just test tests/test_rival_fresh_approaches.py
```

35,562 world decisions including screening, 49.80 CPU seconds with children
(180 s cap), 43.15 s elapsed. Report SHA256 including timing:
`1f3bc148f9a124bb009d7360e72f2daa16d79e114bc63425a8bb77aafc7fd392`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
