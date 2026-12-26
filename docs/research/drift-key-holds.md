# A 163-decision drift-key hold and a 151-decision stall

[Recovery](../learn/recovery.md) · [Early progress and strict finishes](contact-window-order.md) · [Steering controls](contact-direction-control.md)

On `china_R02_rvs`, Student 282 made more progress with Left than with Right
in the early window after contact. Of those two runs, only Right finished
without a rescue. Later, Left held the drift key for **163 consecutive
decisions**. During the **final 151 decisions** of that hold, reconstructed
course progress increased by just 0.028 m. The run ended on the simulator's
`noProgress` rule. The record shows which keys were pressed. Whether the
kart was physically drifting throughout remains unknown.

## What stopped the run?

This is the reversal in the [22-start comparison](contact-window-order.md).
Each start pairs a road direction with a model seed. Under the
[R98 controls](contact-direction-control.md#what-changes-at-contact), Live
leaves the driver in control. Left and Right force steering for eight
decisions at first contact, then return control to the driver.

The drift key was up at command `k=3879` and down continuously from 3880
through 4042 inclusive (163 commands). The hold began 12 decisions before
the stall window, which covers commands 3892 through 4042 inclusive.

Let `P[k]` be progress after `k` decisions. In this rescue-free run the
simulator updates its progress reference only when progress exceeds that
reference by **more than one metre**. After checking for an update it tests
whether more than 150 decisions have passed since the last one.

- The final update came at `P[3892]`. The highest subsequent reading, at
  `P[4005]`, was only 0.262 m above that reference. Small gains did occur.
- At `P[4042]` the reference was 150 decisions old. At `P[4043]` it was 151
  decisions old and the run ended. The interval lasted 4.832 seconds. The
  separate check every 300 decisions had passed at 3900 and was due at 4200.
- Over those same decision indices Live gained 215.878 m and Right gained
  282.383 m. They entered the interval at different progress values. Matching
  the clock does not place the three karts at the same location.

## Which signal was visible before a steering change?

Left issued commands 3892 through 4042 inclusive with drift pressed on all
151 and acceleration pressed on 146. It steered left 79 times and right 72
times, with no neutral steering. Count only adjacent commands inside the
interval. That leaves **150 pairs** and excludes the transition into it.

The flag visible before command `i` combines collision signals from the two
physics ticks of command `i−1`. Compare steering at `i−1` and `i`, grouping
the pair by that already visible flag.

| Previous command's collision flag | Reversed steering | Kept direction | Pairs |
| --- | ---: | ---: | ---: |
| Set | 18 | 1 | 19 |
| Clear | 1 | 130 | 131 |

The flag set during command 3892 was visible before 3893, when the driver
continued steering left. The first reversal came at 3915 with the prior flag clear.
All 18 later reversals had the prior flag set. The signal after command
4042 is missing. The final pair still has its pre-command flag.

These adjacent observations come from one run. A flag can persist or have
different sources. Counting 19 flagged pairs cannot establish 19 separate
wall strikes, a side of impact or what prompted a steering change.

## How long were holds on the other starts?

Exclude **all three runs** of the case above. The remaining 21 starts cover
12 road directions and 63 runs. Across 307,234 original commands, **no run
reached 151 consecutive drift presses**. We chose 151 after seeing the case.
It is a post hoc comparison threshold. The simulator's timeout measures time
since a progress update, regardless of key state.

Scan each entire run for uninterrupted stretches with the drift key down.
Other keys may change. Select the longest stretch before joining progress
and outcomes, taking the earliest in the eight runs with ties. The table
shows decisions per selected hold, with inclusive linear interpolation for
quartiles.

| Runs | Holds | Minimum | Q1 | Median | Q3 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Live | 21 | 3 | 19 | 26 | 37 | 150 |
| Left | 21 | 3 | 19 | 19 | 33 | 144 |
| Right | 21 | 3 | 19 | 20 | 37 | 147 |
| All | 63 | 3 | 19 | 20 | 37 | 150 |
| After removing exact repeats | 56 | 3 | 19 | 20 | 35.5 | 150 |

Count a repeat once only when the start, interval and entire command history
through the last selected command match. Progress within the interval, tick
counts and rescue records also matched. **The 56 holds still share parts of
their histories and roads.** They cannot be treated as independent trials.
Keep each run's own outcome: 20 Live, 20 Left and 19 Right runs finished
strictly. None of the 63 runs had a rescue.

## Each control reached its maximum on a different start

Ranking the 63 runs by their longest hold gives **Live 150, Right 147,
Live 146** in the first three places. The 146-decision hold came from
`beach_R03` with seed 281. **Left 144 ranked fourth overall.** The table
shows one maximum per control.

| Longest in | Direction | Seed | Decisions | Seconds | Net progress (m) | Run outcome |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Live | `village_R14` | 282 | 150 | 4.800 | −1.195 | `noProgress` |
| Left | `beach_R03` | 282 | 144 | 4.608 | +370.511 | Finished |
| Right | `beach_R03` | 283 | 147 | 4.704 | +371.527 | Finished |

The two beach runs in the table used different models. These maxima cannot compare the
effects of the three controls on a common start. For commands from `s` up
to but excluding `e`, count `e−s` presses and compute `P[e]−P[s]`. The Live
hold ran to termination: its 151 progress readings span only 150 commands.
Elapsed time uses actual physics ticks at 16 ms each. Course progress per
second can differ from physical speed.

## What the records support

The commands and outcomes come from [R88](steering-retention.md) for Live
and Right and [R98](contact-direction-control.md) for Left. Live and Left
collision flags matched archived flags. Right flags and intermediate progress
come from replaying fixed commands. Only the three `village_R14` runs for
seed 282 had complete original progress series for a point-by-point check;
all three matched. The stall case relies on reconstructed intermediate values.

The historical outcomes were known before this analysis. No experiment
released the drift key to test what would change. The records cannot tell
us whether holding it caused the stall or releasing it would have helped.
