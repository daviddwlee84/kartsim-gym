# Does an early lead after wall contact last to the finish?

[Recovery](../learn/recovery.md) · [Fixed steering controls](contact-direction-control.md) · [Steering transfer](contact-direction-transfer.md)

**Left and Right had the same strict finish status on 18 of 22 starts.**
Only four starts across three road groups could tell us whether the steering
choice that went farther soon after contact also finished when the other
failed. The two rankings agreed three times and reversed once. In the
reversal, Left led over the measurement window but only Right finished
without a rescue. A short-term lead can give the wrong ordering.

## Which starts count?

Use the 51 official starts from the [R98 development panel](contact-direction-control.md).
Each start pairs one road direction with one frozen R28 width-256 Student.
The original runs used JS `6c631c8`, practice kart 0 and reset seed 999.
Live leaves the Student in control. Left and Right each force steering once
for eight decisions at the first pre-action wall-contact flag, then return
control. The other four outputs remain under the Student's control.

Check each pulse against Live in the order below. Count only the first
reason for exclusion. A no-op means none of the eight commands changed.

| Pulse | No contact | No-op | Window cut short | Rescue before window end | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left | 12 | 7 | 0 | 0 | 32 |
| Right | 12 | 10 | 1 | 0 | 28 |

All three comparisons use the **same 22 starts** eligible for both pulses.
They span 13 directions and 11 road groups, with 7, 10 and 5 starts for
model seeds 281, 282 and 283 respectively. The other 29 starts are excluded
from every table. They contribute no ties.

## Measure all three runs at the same decisions

Let `c` be the decision index at the first contact flag, before acting.
`P[k]` is progress in metres after `k` decisions, starting at `P[0] = 0`.
Take **16 samples from `P[c+81]` through `P[c+96]`**, inclusive, for each
run. Keep the window fixed even if the first changed command comes later
than `c`. The flag identifies a decision boundary; the exact collision time
is unknown.

For each pulse, subtract Live's progress at each sample and average those
16 differences. Subtract Right's mean gain from Left's for the main table.
The two supplementary tables use each pulse's mean gain directly.

Score a strict finish as 1 if the run finished with no rescues over the
entire race, and 0 otherwise. Subtract the scores in the same order as
progress. Compare signs only when both differences are nonzero, using exact
zero with no tolerance. Every window was complete and no progress difference
was zero.

## Left versus Right

Each cell counts starts. The middle column includes any pair with the same
binary outcome, regardless of finish time.

| Mean progress | Only Right finished strictly | Same status | Only Left finished strictly |
| --- | ---: | ---: | ---: |
| Right ahead | 1 | 5 | 0 |
| Equal | 0 | 0 | 0 |
| Left ahead | 1 | 13 | 2 |

The middle column accounts for **5 + 13 = 18** starts. Of the four remaining
starts, two share a model seed and road group across opposite directions.
One gave agreement and the other gave the reversal.

## Left versus Live

| Mean progress | Only Live finished strictly | Same status | Only Left finished strictly |
| --- | ---: | ---: | ---: |
| Live ahead | 2 | 9 | 0 |
| Equal | 0 | 0 | 0 |
| Left ahead | 0 | 10 | 1 |

## Right versus Live

| Mean progress | Only Live finished strictly | Same status | Only Right finished strictly |
| --- | ---: | ---: | ---: |
| Live ahead | 2 | 13 | 0 |
| Equal | 0 | 0 | 0 |
| Right ahead | 0 | 6 | 1 |

Each comparison with Live has 19 ties and three agreements. Both pulses
finished strictly on the same start where Live failed.
That start adds one tie to the main table. The four losses against Live
account for all four differences in the main table. Across all three tables,
**only five distinct starts in four road groups** show any finish difference.
Adding the counts would double-count every one of those starts.

## What if we knew all three mean progress values?

Eligibility requires an edit in each pulse. The [paired counts](contact-direction-control.md#what-can-the-first-steering-proposal-distinguish)
show exactly 22 such starts, so all 22 qualified. On 17, all three arms
finished strictly. Only five distinguish the choices below.

| Choice | Strict on the five | Strict on all 22 |
|---|---:|---:|
| Live | 4 | 21 |
| [Locked selector](contact-direction-transfer.md#which-choices-mattered) | 3 | 20 |
| Highest observed mean progress over offsets 81–96 | 5 | 22 |

On each of the four clean starts with a loss, the failing pulse trailed
Live. On `village_R14` seed 282, both pulses led Live and finished strictly.
The selector stayed with Live there. Its other failure here was `china_R02`
seed 282: it predicted Right ahead of both alternatives, but Right trailed
both and alone failed. That was a prediction error. The selector's loss on
the reverse direction falls outside this subset because Left made no edit.

The progress target itself can also mislead. Outside the subset,
[R87](wall-steering.md#why-the-short-term-label-can-miss-a-recovery) measured
Right **6.13 m behind Live** over the same window on `village_R14` seed 281.
Left matched Live. The selector again predicted a Right lead. Here that
incorrect prediction picked the only arm that finished strictly.

The [22 training pairs](contact-direction-transfer.md#what-the-selector-could-learn)
excluded these evaluation road groups. The panel outcomes were already
public when the selector was designed. Choosing by observed progress uses
future information on selected starts and gives no deployment estimate,
causal explanation or general bound on finishes.

## What the reconstruction establishes

Replaying the archived commands for 22 starts under three conditions yielded
66 runs, 324,189 decisions and 648,341 physics ticks. The windows contain
1,056 progress samples. Even the shortest remaining run continued for 65
decisions after its window. Decision counts, final progress and outcomes
matched the historical records. An independent calculation reproduced the
three tables from the reconstructed windows and archived outcomes.

Only one start had all three original progress series available. All 17,797
values matched, including the initial states. For the other 63 runs, the
intermediate progress comes from reconstruction. **All four decisive
Left–Right comparisons rely on reconstructed progress.** Full Right contact
flags also come from reconstruction. Checking the intermediate values
requires the archived commands and simulator inputs.

The finish outcomes were already known. No model was trained or tuned, and
no new roads were tested. Three agreements among four selected starts cannot
estimate prediction accuracy, explain the reversal or establish how a rule
would perform on unseen roads. Keep Live as the default.
