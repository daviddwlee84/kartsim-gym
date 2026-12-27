# Center-ray timing before the first wall flag

[Live Ray trigger](live-approach.md#trigger-from-current-observations) · [Research log](../index.md)

At the first offline confirmation, the center-ray distance divided by forward speed was **1.435002 s shorter** than the wait for the first wall flag on `village_R01_rvs` and **0.026316 s longer** on `village_R12`. Each track contributed one original PPO control run. We knew beforehand that both runs contained a wall flag. This retrospective comparison describes those two runs separately.

## Timing at confirmation

Indices start at zero. Timing starts at the **second** of the first two consecutive qualifying observations in the original sequence. The endpoint F is the first post-reset wall flag before termination or rescue. Neither window was censored.

| Track | First of pair → confirmation | F | Center distance d (m) | Forward speed v (m/s) | d/v (s) | Wait to F (s) | Signed difference (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `village_R01_rvs` | 118 → 119 | 194 | 41.300449 | 42.798489 | 0.964998 | 2.400 | −1.435002 |
| `village_R12` | 97 → 98 | 123 | 48.696632 | 58.932213 | 0.826316 | 0.800 | +0.026316 |

For each valid observation i, the signed difference is `d/v − (nowMs[F] − nowMs[i])/1000`, using the pose clock. Positive values mean the ratio exceeded the observed wait. Values are rounded for display. Both times in the table are measured from the second observation. Subtracting another 32 ms would reverse the sign on `village_R12`.

## Coverage before the flag

The denominator includes reset and every subsequent observation up to, but excluding, F. Valid observations require positive forward speed, a center distance strictly between 0 and 80 m, no center drop, and a nonzero horizontal projection of the kart’s forward direction. The 80 m cap cannot distinguish a miss from a hit at the limit. Low positive speed and a nonzero airborne signal alone did not exclude observations.

| Track | Valid / all | Nonpositive speed only | Capped only | Drop only | Nonpositive and capped | Positive / zero / negative differences |
|---|---:|---:|---:|---:|---:|---:|
| `village_R01_rvs` | 99 / 194 | 1 | 92 | 2 | 0 | 30 / 0 / 69 |
| `village_R12` | 28 / 123 | 0 | 94 | 0 | 1 | 22 / 0 / 6 |

Exclusions are mutually exclusive here. All other combinations, zero distances and degenerate projections had zero counts. Adjacent observations are dependent.

## What the marker means

The public Ray rule requires both observations to have v ≥ 40 m/s, 0 < d < 80 m, d/v ≤ 1 s, and zero center-drop, airborne and wall signals. At confirmation it starts a one-time acceleration override to Back. Our offline marker adds the horizontal projection check. **Neither original PPO run used the override.**

The derivation of a 968 ms upper bound for the second ratio assumes exact synchronized measurements 32 ms apart, the same stationary intersection, and straight motion without turning or sideslip at constant horizontal speed v along the ray. Under those assumptions the second ratio equals the first minus 32 ms. We did not use this bound to filter observations. The ray can start behind the front bumper, and additional response delays are unknown. Without boundary identifiers or contact timestamps for each physics tick, we cannot establish a common wall or actual collision timing. These runs cannot establish any intervention effect.

### Does the center-ray countdown decrease steadily?

On both previously examined traces, estimated time remaining sometimes increased. This post hoc check starts at the first offline confirmation and excludes the first wall-flag row. We inferred flag times from the tabulated time to flag. Each step joins consecutive valid rows 32 ms apart in the original sequence; an 80 m reading breaks the sequence.

| Trace | Row indices (inclusive) | Valid rows | Steps | Saturated indices |
|---|---|---:|---:|---|
| `village_R01_rvs` | 119–193 | 74/75 | 72 | 167 |
| `village_R12` | 98–122 | 20/25 | 15 | 109, 111, 116, 119, 122 |

With distance `d` in metres and speed `v` in m/s, estimated time remaining is `R = 1000d/v` ms. Estimated arrival time is `E = now_ms + R`, so `ΔE = 32 ms + ΔR`. A positive ΔE means a later estimate, even if R fell by less than 32 ms. Counts are positive/negative/zero. Peaks retain the sign of the largest absolute step for each measure.

| Trace | ΔE counts | ΔR counts | Peak step for both | ΔE (ms) | ΔR (ms) |
|---|---:|---:|---|---:|---:|
| `village_R01_rvs` | 55/17/0 | 12/60/0 | 165→166 | +1546.194 | +1514.194 |
| `village_R12` | 7/8/0 | 7/8/0 | 103→104 | −660.886 | −692.886 |

We advanced the clock, updated distance at the old speed, then updated speed at the new distance. Reversing the last two updates redistributes their contributions and leaves the total unchanged. Signs and peaks use unrounded values; peaks are shown to 0.001 ms. These traces establish neither wall identity nor a steering effect or physical collision.

### Did the center-ray signal persist?

On both tracks, the next observation after confirmation (32 ms later) remained valid but failed to qualify solely because center-ray distance divided by forward speed exceeded one second. We counted 16 consecutive pre-decision observations **including confirmation**, the second observation in the first qualifying pair. Invalid observations kept their place and broke consecutive pairs.

| Track | 16 observations (zero-based, inclusive) | Valid / all | Qualifying / all | Qualifying / valid |
|---|---:|---:|---:|---:|
| `village_R01_rvs` | 119–134 | 16/16 | 1/16 | 1/16 |
| `village_R12` | 98–113 | 14/16 | 12/16 | 12/14 |

Looking through the last observation before the first wall flag, the first new consecutive qualifying pair ended at index **148** on `village_R01_rvs` (outside the 16 observations) and **101** on `village_R12` (inside).

This retrospective check used one previously reviewed PPO control run per track. We applied the public Ray criteria offline with an extra check for a nonzero horizontal heading projection. Neither run used an override. Later qualifying pairs cannot establish retriggering, what the kart would have observed after an override, or any intervention effect.

### Which change crossed the one-second threshold?

The margin `M = d − v × 1 s` uses center-ray distance `d` and forward speed `v`. A positive margin exceeds the threshold; zero passes. From the first offline confirmation to the next sample (32 ms later), substituting the new distance alone crossed the threshold on both traces. Substituting the new speed alone left both within it. Each substitution holds the other input at its confirmation value.

| Trace and row indices | New distance only: M (m) | New speed only: M (m) |
|---|---:|---:|
| `village_R01_rvs` 119→120 | +9.482738 | −0.521698 |
| `village_R12` 98→99 | +15.785347 | −10.219322 |

The rounding check used the first qualifying pair and the next sample on each trace: rows **118–120** on `village_R01_rvs` and **97–99** on `village_R12`. These six observations include the first row of each pair. The 16-observation windows above start at confirmation, at rows 119 and 98 respectively.

Rounding each input separately to 0, 1, 2 or 3 decimal places preserved all 40 threshold decisions (six observed rows and four substitutions at each precision). The conservative ±1 m bound for integer rounding alone could not resolve two `village_R01_rvs` cases: row 118 and the speed-only substitution. Both gave −1 m with the actual rounded inputs. These algebraic substitutions establish neither wall identity nor physical causation.

### Which changes were sufficient to cross one second?

In each original PPO run, we counted consecutive observations from reset up to the first wall flag, excluding the flag itself. We compared only pairs with two valid readings and never bridged a gap. The margin is **d − v × 1 s** in metres, where d is center-ray distance and v is forward speed. A positive margin means d/v exceeds one second. For each crossing, we took the earlier reading and substituted the later distance or speed separately.

| Track and pair selection (zero-based) | Both valid / all adjacent pairs | Crossed above 1 s | Returned to ≤1 s |
|---|---:|---:|---:|
| `village_R01_rvs`, all | 89/193 | 5 | 5 |
| Excluding 119→120 | 88/192 | 4 | 5 |
| `village_R12`, all | 19/122 | 2 | 3 |
| Excluding 98→99 | 18/121 | 1 | 3 |

For every upward crossing, replacing distance alone was sufficient and replacing speed alone was insufficient. This held after removing the two previously known pairs while retaining their neighbors. The same pattern held for four of five returns on `village_R01_rvs` and all three on `village_R12`.

The exception was `village_R01_rvs` at **142→143**. Changing only distance left the margin positive (**+0.860219 m**); changing only speed brought it below zero (**−0.576437 m**). Both forward speeds (37.226 and 38.405 m/s) were below the 40 m/s minimum. Only the ratio returned within one second; neither observation qualified for the full Ray rule. This retrospective arithmetic comparison cannot establish causation. Removing known pairs from the same runs provides no independent replication.

### When did offline eligibility change?

We counted one-second crossings only on steps with two valid readings. We counted changes in full single-row eligibility on all adjacent steps. Using the full windows above, including the two previously known steps:

- On `village_R01_rvs`, the ratio crossed one second on **10/89** steps with two valid readings. Eligibility changed on **9/193** steps. Both happened on five steps.
- On `village_R12`, the ratio crossed one second on **5/19** steps with two valid readings. Eligibility changed on **16/122** steps. Both happened on five steps.

Of the 15 one-second crossings, 10 coincided with a change in eligibility. Both rows remained ineligible at all five crossings involving forward speed below 40 m/s. Across all 315 adjacent steps before the first wall flag, eligibility changed 25 times: 10 at one-second crossings, two when only the speed test changed, and 13 at an 80 m saturation boundary. At saturation the time test was unknown, so we did not count it as a failed test.

| Trace | Steps | Entries / initially ineligible | Exits / initially eligible | Saturation switches / all switches | Switches / steps touching saturation |
|---|---:|---:|---:|---:|---:|
| `village_R01_rvs` | 193 | 5/163 | 4/30 | 2/9 | 2/100 |
| `village_R12` | 122 | 8/102 | 8/20 | 11/16 | 11/103 |

Among the 108 steps with two valid readings, only `R01_rvs` 122→123 changed two tests: the time test began to pass as the speed test began to fail. Outside those 108 steps, two more steps changed two comparable tests. Both started at saturation, where the time test was unknown. At `R01_rvs` 167→168 validity returned and speed fell below 40 m/s; at `R12` 91→92 validity returned and `airborne` reached zero. Eligibility stayed false on all three steps. These offline labels cannot establish an override, a retrigger, wall identity, a collision or a causal effect of control inputs.

## Independent review

The independent review reproduced the reported values using the exported rules. The original analysis note was unavailable for a verbatim check.
