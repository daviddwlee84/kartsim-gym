# Can a 64-decision takeover help after a wall hit?

**Neither takeover produced a recovery.** On `village_R01_rvs`, both races
ended 4.832 seconds after the first wall signal. On `village_R12`, the race
with assistance ended 10.464 seconds earlier than its control. We stopped
testing this combination after one pair on each track.

## What changed at the wall?

The [earlier experiment](wall-recovery.md) assigned a single neutral command
16 decisions after the first wall signal. Here the intervention began with
the very next decision and lasted 64 decisions.

The control used deterministic PPO throughout. The assisted run replayed
the control up to the first wall signal after reset while the kart was still
in the race and had received no rescue. Actions, observations, poses and
clocks matched through that state in each pair. The controller then issued
16 straight-back commands followed by 48 forward commands with steering
chosen from the bearing to a route gate. PPO resumed after decision 258 on
`village_R01_rvs` and 187 on `village_R12`. A back command alone cannot
establish whether the kart moved backwards.

All four races used official starts, two laps, action repeat 2, seed 999,
a fixed JavaScript random value of 0.5 and the same PPO weights (checkpoint
SHA-256 prefix `21699ee94408`). The study used kartsim-gym `49d14f60f7b3`
and KartSim `6c631c8ca1c8`. Each race had a limit of 9,375 decisions.
The four starts used **1,563 decisions** in total, with no retries.

## How recovery was scored

Both runs in a pair used the same 64-decision boundary after the wall signal.
Only the following decisions counted toward [recovery](../learn/recovery.md).
The first eligible window ended 128 decisions after the signal. Each rolling
window had to end within 12.000 seconds of the signal, excluding the terminal
failure packet, and meet all three conditions:

- No wall signal or rescue in the last 64 decisions.
- At least 10 m of progress in each 32-decision half.
- At least 20 m of net progress since the first wall signal.

Recovery would start two follow-up checks: another stop (96 decisions or
a terminal stall) and sustained recovery (30 seconds). A rescue-free finish
was scored separately. Expansion required a gain in sustained recovery.
If neither run recovered or finished, earlier failure with assistance also
vetoed expansion.

## What happened in each pair?

Times use the simulator clock from the first wall packet to the final
`noProgress` packet. Each decision spanned 32 ms.

| Track | Driver | First wall step | Total decisions | Decisions after wall | Time to `noProgress` |
|---|---|---:|---:|---:|---:|
| `village_R01_rvs` | PPO | 194 | 345 | 151 | 4.832 s |
| `village_R01_rvs` | Takeover | 194 | 345 | 151 | 4.832 s |
| `village_R12` | PPO | 123 | 600 | 477 | 15.264 s |
| `village_R12` | Takeover | 123 | 273 | 150 | 4.800 s |

Every eligible window contained a wall signal. All four races ended in
`noProgress` without recovery, rescue, truncation or a finish. **There was
no observation period for another stop** because no race reached recovery.
The 30-second follow-up never began either.

The `village_R12` control missed the recovery deadline at step 498
(12.000 s) and continued until step 600 (15.264 s). The assisted race
ended at step 273 (4.800 s). That difference of **327 decisions, or
10.464 seconds**, triggered the regression rule. The lack of any gain in
sustained recovery was already sufficient to stop.

## Which `noProgress` conditions matched?

A separate packet review counted a new best only when route progress exceeded
the previous recorded best by more than 1 m. Both `village_R01_rvs` runs
last set a best at the wall signal (step 194), then went 151 decisions without
another through step 345. The assisted `village_R12` run also matched the
151-decision limit, but its last best was at step 122. The wall packet at
step 123 already counted as the first miss. At step 273, **151 decisions
had elapsed since the last best and 150 since the wall signal**.

The `village_R12` PPO control matched a different condition. It gained only
2.108 m over the second fixed 300-decision window (step 300 to 600), below
the 20 m minimum. The packets did not label the termination condition.
They cannot resolve the order of events or brief threshold crossings within
a packet, or establish that wall contact or the takeover caused termination.

## What the review established

An independent reviewer used separate code to recalculate the results from
1,567 recorded state packets, including the four initial states. The review
checked the matched starts, takeover commands and handoff boundaries without
running the original scorer, model or simulator. It did not rerun the races,
verify PPO inference at each decision or resolve events within a packet.
These two pairs cannot establish the effect on other tracks or separate
the contributions of the two phases of assistance.

## How early would a warning have appeared?

We retrospectively checked 947 records, including resets, from the two
original PPO controls on these development tracks. Starting at reset, we
took the first matching packet before any wall flag, rescue or termination.
Only the current packet counted: normalized forward speed at least 0.25,
no drop flags on the left, forward or right rays (−25°, 0°, +25°), and
forward clearance above 0 m and at most 15 m. The longer side ray had to
exceed both the forward ray and the other side ray by at least 5 m.

| Track | Warning step | First wall flag | Lead | Next 32 steps (1,024 ms) | Flagged packets |
|---|---:|---:|---:|---:|---:|
| `village_R01_rvs` | 165 | 194 | 29 steps (928 ms) | 166–197 | 1 |
| `village_R12` | 120 | 123 | 3 steps (96 ms) | 121–152 | 1 |

In both runs the next packet echoed a left key. Steering once toward the
longer side ray would have substituted a right key. Neither run applied
that change. No separate PPO proposal was recorded, and we cannot verify
that the rule was fixed before anyone examined the packets. These two
observations establish neither a physical steering angle nor whether the
change would prevent contact or generalize to other runs.

An independent reviewer recalculated input timing from the original PPO
records without rerunning the races. Counting from the packet after each
warning, the first right input on `village_R01_rvs` appeared at step 171,
23 steps (736 ms) before the first wall flag at step 194. On `village_R12`,
step 123 echoed the first right input and carried the first wall flag.
We cannot tell whether the kart responded before contact within that step.
In both runs the first right input lasted one step; the next packet echoed
left. These echoes cannot reveal the steering angle, what PPO proposed or
whether an earlier correction would have helped.

In both runs the warning conditions initially held for just one packet.
Counting from the first warning up to but excluding the first wall flag,
we found five matches on `village_R01_rvs` (5/29 packets): right at steps
165 and 181, then left at 189–191. Seven packets failed to match between
181 and 189, so the two directions never appeared in adjacent packets. On
`village_R12` only step 120 matched (1/3 packets), pointing right.

These directions describe what the rule would suggest. The input echoes
record the steering commands actually applied. Only the first match could
trigger a warning. This non-blind review of two existing runs cannot establish
whether acting on a warning would prevent wall contact.

## Would a late stall warning leave time to measure recovery?

Consider a different warning: 135 decisions since the last best in the
packet review. These steps refer only to the final stretch of each run.
The driver could first respond on the next decision. At action repeat 2,
without a new best or an earlier ending, the stall limit is crossed on
decision 16 after the warning (135 + 16 = 151). That failure packet is
excluded, leaving at most 15 decisions for scoring. A timely new best
could extend the run without meeting the recovery criteria.

| Run | Last best | Warning after step | Earliest response | First 64 decisions from response | Original deadline |
|---|---:|---:|---:|---:|---:|
| `village_R01_rvs`, both | 194 | 329 | 330 | 330–393 | 569 |
| `village_R12`, takeover | 122 | 257 | 258 | 258–321 | 498 |

The rolling window at the first response would include 63 earlier decisions.
The full windows above would require surviving past the recorded failures.
Excluding a further 64 decisions for a takeover before scoring would push
the earliest window ends to 457 and 385, respectively. The deadline stays
375 decisions (12 seconds) after the first wall signal.

For `village_R12` PPO, survival through step 599 puts the last best as of
that step at 449 or later. A last best at 449–464 would put this warning at
584–599, already past 498; a later best leaves no such warning before
failure in that stretch. Step 600 could itself set a best. The 2.108 m
gain meets the fixed-window failure condition but cannot tell us whether
the shorter stall check fired first.

This timing analysis uses the existing runs only. We tested no new response,
drew no conclusion about its benefit and kept the takeover study closed.
