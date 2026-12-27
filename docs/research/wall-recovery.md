# Does one neutral command after a wall hit help the driver keep going?

[Recovery](../learn/recovery.md) · [Releasing every key at the start](start-handoff.md)

**Neutral gained no additional finishes or long continuations in three pairs
of official starts (six races).** Both assignments succeeded only on the home
track. On `village_R12`, the neutral run failed 176 decisions earlier.

## What counted as improvement?

Each track contributed one equally weighted pair. The control left the driver
in charge. The intervention assigned one all-keys-released command 16 decisions
(512 nominal ms) after the first observed wall signal. This command does not
request a rescue. Within each pair, the first wall step and the recorded
trigger fields (step, lap, section, progress and rescue count) matched.

Any rescue during the race disqualified both measures for that run:

- **Long continuation (L):** finish, or complete at least 938 decisions
  from the trigger (at least 30 nominal seconds) **and** gain at least
  1,000 m in net progress from the trigger to the end of the run.
- **Finish (F):** finish within the race budget of 9,375 decisions.

Improvement required at least one paired L win for neutral, no L losses
and no F losses. A broader finishing benefit also required an F win on a
development track. Neither condition was met.

## Where did the runs end?

Each cell with two values gives **control / neutral**. Count decisions from
immediately before the trigger command, including that command. Nominal time
uses 32 ms per decision. Net gain is terminal progress minus trigger progress.

| Track | Decisions | Nominal seconds | Net gain (m) | Outcome in both runs |
| --- | ---: | ---: | ---: | --- |
| `village_R01` | 1,791 / 1,764 | 57.312 / 56.448 | 3,867.206 / 3,867.331 | Finished |
| `village_R01_rvs` | 135 / 135 | 4.320 / 4.320 | 2.689 / 2.657 | `noProgress` |
| `village_R12` | 461 / 285 | 14.752 / 9.120 | 8.053 / 7.021 | `noProgress` |

All six races ended without rescue or truncation. On R12, neutral reached
`noProgress` **5.632 nominal seconds earlier** than control (14.752 − 9.120).
Neither run gained even 9 m. The four failures have no recorded finish time.
Even for a finish, the last decision can be partial: on R01 the neutral
race clock recorded 108.656 s from the start versus 108.672 s by step count.

For **each** measure, control and neutral scored **1/3 overall** and **0/2
on the development tracks** (`village_R01_rvs` and `village_R12`). Neutral
had zero wins, zero losses and three ties overall, including two development
ties. Both rate differences were zero percentage points in both groups.

## Can continuation predict a finish?

L includes F by construction. Both races on R01 also cleared the time and
distance thresholds independently. Neither assignment had an L without F
(0/3 overall, 0/2 in development). All four failures occurred before 30
seconds, leaving no late comparison among nonfinishers. Terminal gain tells
us neither the distance at 30 seconds nor whether driving stayed stable.
These pairs cannot establish predictive value or recovery speed.

This retrospective comparison used one checkpoint and one event per track.
Some outcomes were already known. Later adaptation on the reverse track and
repeated inspection of R12 make both development tracks; this classification
does not establish which tracks the checkpoint trained on. With no independent
repeats, ties cannot establish equivalence or a benefit on unseen tracks.

An independent reviewer recalculated the results from archived summaries
without rerunning the races. The generating software version, model weights
and step-by-step action and state histories before the trigger remain
unverified. The summaries cannot pinpoint physical contact or show whether
the control also chose neutral at the trigger. We can compare assignments
but cannot isolate the effect of changing an action. Measuring recovery time
would require matched histories and a definition of sustained driving fixed
before collecting step-by-step progress, speed, contact and rescue events.
