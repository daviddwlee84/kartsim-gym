# Does releasing every key for eight decisions simply delay the start?

[Recovery](../learn/recovery.md) · [Stall warning limits](r85-neutral-ranking.md)

**The recorded start did more than shift by eight decisions.** On the
previously exposed `village_R02` start with Student 281, the driver gained
0.760 m in its first eight decisions after regaining control. The baseline
gained 1.846 m in its first eight decisions from reset.

## When did control return?

The intervention replaced all eight proposals at decisions 0–7 with all
keys released. At decisions 8–15 the simulator received the driver's current
proposal each time. A baseline recorded later used the same model and road
with the same simulator settings (JS `6c631c8`). It accepted all 16 proposals
from reset. Neither recording reached a race outcome.

Boundary `k` follows `k` completed decisions. Comparing the runs at the
same `k` gives **17 boundaries**, including reset. The observations matched
at reset and differed at every later boundary. The intervention recorded
zero progress through boundary 8. Here are three points on that clock:

| Boundary | Intervention (m) | Baseline (m) | Different fields /82 |
| --- | ---: | ---: | ---: |
| 0 | 0.000000 | 0.000000 | 0 |
| 8 | 0.000000 | 1.846191 | 49 |
| 16 | 0.759827 | 7.288695 | 48 |

## What if the clock starts at handoff?

Compare intervention boundary `8+j` with baseline boundary `j`. Subtract
each run's progress at its own starting boundary (8 or 0). At `j=0` the
driver has yet to send its first command after handoff. Across the next
eight decisions, **none of the eight complete commands matched** the
corresponding baseline command. Progress differed at every `j` from 1 to 8.

The last column counts unequal observation fields using exact numeric
comparisons. Start with all 82 fields, omit the five previous-key fields
to leave 77, then omit `race_start` to leave 76. All three comparisons
retain `start_boost_phase`.

| j | Since handoff (m) | Since baseline reset (m) | Differences (82 / 77 / 76 fields) |
| ---: | ---: | ---: | ---: |
| 0 | 0.000000 | 0.000000 | 2/2/1 |
| 1 | 0.012695 | 0.030457 | 41/40/39 |
| 2 | 0.048828 | 0.118042 | 45/43/42 |
| 3 | 0.108398 | 0.262573 | 44/42/41 |
| 4 | 0.191650 | 0.464478 | 50/47/47 |
| 5 | 0.298584 | 0.723694 | 49/47/47 |
| 6 | 0.428955 | 1.040405 | 49/47/47 |
| 7 | 0.582764 | 1.414612 | 49/47/47 |
| 8 | 0.759827 | 1.846191 | 48/46/46 |

## Two start signals answer different questions

`race_start` marks the first 100 ms after START at an official start. It
was set only at boundaries 0–3 in both runs. `start_boost_phase` reports
whether the simulator's physics state equals 1. It was off at reset in both
runs. At boundaries 1–16 it stayed off in the intervention and on in the
baseline.

Even at the shifted starting boundary, one field differed after excluding
previous keys and `race_start`, while both boost phase flags were off.
This single comparison cannot isolate the effect of starting boost. The
planned six runs were never carried out. These short recordings cannot
establish finish outcomes or a false-alarm rate for stall warnings.
