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

### What did the neighboring rays report when the center reached 80 m?

For each archived C trace (KartSim `6c631c8c`, Gym `49d14f60`), we counted every row from reset up to but excluding the first wall flag. Where the center reading reached its 80 m cap, we checked the same row’s nominal left (−12°) and right (+12°) rays. A side counted if its distance was strictly between 0 and 80 m and its `drop` bit was zero.

| Trace | Center at cap / all rows | Neither | Left only | Right only | Both | At least one side / center at cap |
|---|---:|---:|---:|---:|---:|---:|
| `village_R01_rvs` | 92/194 | 47 | 26 | 11 | 8 | 45/92 (48.91%) |
| `village_R12` | 95/123 | 52 | 14 | 22 | 7 | 43/95 (45.26%) |

The 95 capped rows on `village_R12` include 94 excluded only because the center ray reached its cap and one that also had nonpositive forward speed.

“Neither” can still carry edge information. Of those 47 rows on `village_R01_rvs`, 31 had a positive reading below 80 m with `drop=1` on one side. Both sides reached the cap on the remaining 16 and on all 52 such rows on `village_R12`.

Consecutive rows are dependent. These counts describe simultaneous readings only. They cannot identify a shared wall, a safe or passable direction, time to collision or the causal effect of a control input.

### Did the same side count on consecutive rows?

We grouped consecutive rows with the center at 80 m into stretches. Each stretch of L rows contributed L−1 adjacent pairs, 32 ms apart. **Both tests selected exactly the same pairs** in these two traces: whenever at least one side counted on each row, at least one side counted on both. Neither trace had a left-only to right-only switch or the reverse within a stretch.

| Trace | All stretches | Stretches with a match / stretches with ≥2 rows | Matching pairs / all pairs | First match: second row (zero-based) |
|---|---:|---:|---:|---:|
| `village_R01_rvs` | 8 | 2/5 | 32/84 | 9 (288 ms after reset) |
| `village_R12` | 10 | 3/3 | 25/85 | 10 (320 ms after reset) |

One long stretch accounted for most matches on each track: rows 8–71 on `village_R01_rvs` contributed 28 of 32, and rows 0–83 starting at reset on `village_R12` contributed 23 of 25. On `village_R12`, row 122 was a single capped row at the end of the observation window. Whether the cap persisted into the first wall flag is unknown.

Overlapping pairs share observations. The same side means the same angle relative to the kart. It cannot identify a common wall or establish a benefit from any control action.

**Same-side coverage at ≥40 m/s.** This post hoc check included rows with the center reading at 80 m and forward speed ≥40 m/s. A row had coverage if either neighboring ray read strictly between 0 and 80 m with `drop=0`. We paired consecutive rows 32 ms apart only when both met the center and speed conditions. A pair had coverage if the left ray met the side criterion on both rows, the right ray did, or both did. Each pair counted once.

| Trace | Either side / rows checked | Same side / pairs checked | Long center-saturated run | Share of pairs checked from that run |
|---|---:|---:|---|---:|
| `village_R01_rvs` | 28/75 | 15/67 | 8–71 | 46/67 |
| `village_R12` | 36/71 | 19/61 | 0–83 | 59/61 |

`R01_rvs` started below the center cap, so coverage for a saturated run starting at reset is NA (empty denominator). On `R12`, that run started at reset; same-side coverage was 17/59 within it and 2/2 outside it. These two long stretches supplied most of the pairs checked on their respective traces. Pairs can share a row, so the observations are dependent. These results cannot be extrapolated beyond the two traces or used to infer a speed effect or control benefit.

### Would steering toward the covered side help? (Proposed, not run)

The PPO already observes both neighboring rays. This proposal tests an extra steering rule. Freeze the original PPO (P), starts, road families, seeds, time limit and decision rules before evaluation. Separately verify that logging triggers while passing P’s commands through reproduces P at every step.

Before the first wall flag, rescue or termination, look for two consecutive rows 32 ms apart, both with center distance 80 m and forward speed ≥40 m/s. Exactly one side must count on both rows under the coverage rule above. At the first such pair ending with neutral PPO steering, S steers toward that side for one decision. L and R steer left and right respectively at that same decision. Change only steering, then resume P. Without a trigger, follow P.

**Primary comparison.** Compare S with P for total benefit and with **both** L and R for direction choice. Optional U steers once toward the sole covered side at its first neutral decision meeting the center and speed conditions on the current row alone. It skips two-sided coverage. S versus U compares whole policies; timing and frequency can differ, obscuring the contribution of history.

**Decision rule.** Average paired S-minus-comparator differences over all prespecified starts within each family, including failures and nontriggers, then weight families equally. Require higher rescue-free completion by the deadline and no decrease in any safeguard: furthest legal progress fraction before rescue or timeout, no-rescue rate and no-fall rate. Apply all four tests per comparator.

Use observed means only to describe the fixed set. For G independent families sampled representatively, family differences lie in [−1,1]. Prespecify G, α and K one-sided tests including safeguards (12 primary; 16 with U). For cross-family inference apply the same decision rule to simultaneous Hoeffding lower bounds: each mean minus `h = √(2 ln(K/α)/G)`.

**When can a claim be ruled out early?** Given P’s score z in [0,1], bound each start’s possible improvement before running branches:

| Verified relationship | Upper bound |
|---|---:|
| S and comparator necessarily follow the same trajectory | 0 |
| Only S follows P | z |
| Only the comparator follows P | 1 − z |
| Neither is constrained to P and paths may differ | 1 |

Sharing a trajectory requires deterministic reproduction of the full initial state, prefix, controller and environment states, random streams, applied commands and subsequent control. One matching pass-through run is insufficient. For unknowns, use the widest compatible bound or mark verification incomplete.

Average the ceilings with the same weights. Require **> h** for completion and **≥ h** for safeguards (h=0 for fixed-set description). With zero rescues and falls under P, S can at best tie those rates. A tie suffices descriptively but cannot clear these finite-G safety bounds. Stop only the affected claim: any required P/L/R failure blocks the joint primary claim; U alone cannot block it. Keep starts, denominators and bounds fixed. A reachable threshold does not establish benefit. Untested effects remain unknown.

### What can an offline check of synthetic records verify?

We checked the scoring rules offline on 27 variations of two synthetic records. No policy or simulator ran. Every original steering proposal was non-neutral, so these cases did not test the proposed neutral-steering trigger. We kept all 27 cases and scored three questions separately, with one prerequisite for handoff.

| Question | Cases scored | Yes (Y) | No (N) | Unverified (U) | Inapplicable |
|---|---:|---:|---:|---:|---:|
| Did the input echo match? | 27 | 18 | 6 | 3 | 0 |
| Did PPO resume control? | 14 | 3 | 4 | 7 | 13 |
| Was the finish on time and rescue-free? | 27 | 20 | 3 | 4 | 0 |

**Input.** Compare all five echoed controls with the command sent. Use `obs` on an ordinary step and `final_obs` at termination or truncation. Even a final decision lasting one physics tick can have a matching echo. An explicitly wrong source counts as N even if the values match. This identifies a record mismatch. Missing evidence counts as U; a reset observation cannot fill a missing terminal observation.

**Handoff.** The 13 terminal cases had no next decision. In the other 14, the intervention echo must match first; otherwise handoff is U. Then check whether the record shows P receiving that observation, its next proposal sent unchanged and a matching echo. Judging the next decision alone would move four cases from U to Y (7 Y, 4 N, 3 U).

**Finish.** Require a recorded finish with `0 < race_ms ≤ 300000` and a complete counter showing zero automatic rescues. A rescue on the last tick disqualifies a finish. Missing timing or an invalid counter leaves it unverified. A qualifying finish alone establishes neither a verified intervention nor a benefit.

An independent reviewer recalculated the labels without rerunning the program. After applying the authors’ source and handoff rules, all 27 classifications matched the expected labels, including failures and unknowns. The review could not independently establish when the expectations were fixed. The check assumes trustworthy controller and observation labels, proposals, sent commands and extracted values. It cannot detect a reset observation falsely labelled as terminal if the values match. It did not verify live packets, controller identity, rescue event sources or sustained control after handoff.

### Did the neutral-steering rule change only steering?

The 27 cases above had no neutral steering proposals. A separate offline check used nine synthetic sequences, each evaluated under U and S (18 branches). Each rule triggered in 5/9 sequences. Of 48 commands, 10 changed only neutral steering and 38 were unchanged. S required neutral steering only on the second row. In one case both sides counted there: U skipped the row, while S selected the only side shared with the preceding row.

After all 10 edits, the checker encoded the **next recorded proposal** unchanged. Only 9/10 followed 32 ms later. In the remaining U case, synthetic time jumped from 64 to 128 ms. S rejected that spacing for pairing. This synthetic gap cannot establish a missed live decision.

The checker inserted expected echoes into fabricated ordinary replies. For 7/10 edits the following command was the last in its sequence, so the checker inserted that command’s echo into an otherwise zero-filled observation. U and S rejected the same deliberately wrong steering echo. This tested encoding and parsing against supplied values. No server, policy or simulator ran, and terminal replies were untested.

**Reading real replies.** In both JavaScript and native KartSim, the five previous-input fields reflect the decision after the finish drift guard, which Gym disables by default. When enabled, it can clear drift. Compare the expected post-guard echo with `obs` on ordinary steps and `final_obs` on termination or truncation, when `obs` already belongs to the reset episode. An echo cannot establish the physical effect on each tick.

Within the same slot and episode, with no reset and a nonterminal preceding step, a `steps` increment of one identifies the next decision. At `repeat=2` a full decision takes 32 ms; a final decision can last just 16 ms and still count once. Neither `steps` nor `race_ms` alone establishes tick count. For live handoff, first verify the edited command’s echo, then trace the original PPO’s identity and state, its receipt of that successor observation, its fresh proposal delivered unchanged and the matching post-guard echo. A terminal edit leaves no next decision. One verified return cannot establish sustained control or a driving benefit.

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

### Did the largest timing shift coincide with the largest heading change?

Yes on `village_R01_rvs`. On `village_R12`, the heading change at the largest timing shift ranked **10th of 15**. We compared the unsigned angle between consecutive horizontal kart headings with the absolute change |ΔE| in estimated arrival time. Here E = t + d/v, where t is the observation time in seconds, d is center-ray distance in metres and v is forward speed in m/s.

| Track | Valid pairs / all pairs | Spearman ρ | Pair with largest timing shift | Heading change and rank (largest first) | ρ after removing that pair (pairs left) |
|---|---:|---:|---:|---:|---:|
| `village_R01_rvs` | 72/74 | 0.249084 | 165→166 | 3.388877° (1/72) | 0.216901 (71) |
| `village_R12` | 15/24 | 0.089286 | 103→104 | 0.180346° (10/15) | 0.142857 (14) |

We counted consecutive observations from first confirmation up to, but excluding, the first wall flag. Both readings had to be valid. We never bridged gaps. After removing each track’s largest shift, we reranked both measures and retained neighboring pairs. Indices start at zero.

This retrospective comparison describes one original PPO run per track. Overlapping pairs share observations, so we did not treat the pairs as independent samples. Heading can differ from the direction of travel and does not reveal steering input. The results cannot establish whether successive rays hit the same wall or whether heading changes caused the timing shifts.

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

## Would a warning at reset score just as well?

**Two recorded PPO runs.** Yes, if any lead of at least 16 decisions counts. The first offline confirmations above led the first wall flags by 75 and 25 decisions. Always warning at reset (index 0) would score the same 2/2 with leads of 194 and 123. Both runs were selected knowing they had a flag. With zero complete flag-free runs, the false alarm rate is undefined.

For illustration, require **16–32 decisions inclusive**. This post hoc example gives the offline marker 1/2 and reset 0/2. We did not optimize the interval or test a driving benefit.

For a new comparison, fix the starts, horizon and rules in advance. Score all rules on the same unchanged drives. Use only observations available so far and keep only the first alert before the first flag. Use the future flag only for scoring.

- **Hit rate:** among all runs with an observed first flag F, count alerts at t with 16 ≤ F − t ≤ 32. Early, late and absent alerts all miss. A first signal at F counts as absent. A later alert cannot repair an early one.
- **False alarm rate:** among all complete flag-free runs, count runs with any alert, even near the end. Report runs cut short by missing data or rescue before a flag separately as unknown for both rates. A zero denominator gives no rate.

These denominators stay fixed across rules. The share of alerts followed by 32 flag-free decisions depends on which alerts have enough follow-up, so we would not rank rules by it.

### Synthetic scoring check: 16 invented runs

These alerts are hand-set, independent of the Ray measurements. In order A–I, first flags were `5, 6, 20, 21, 37, 38, 45, 24, 16` and first signals were `5, 5, 5, 5, 5, 5, 5, 25, 0`. J–L completed 64 decisions without a flag; J alerted at 8, K never, L at 60. Missing data (M, O) or rescue (N, P) cut off four runs before any observed flag.

Each cell counts paired runs. “Yes” means a hit in the first two rows and a false alarm in the last two.

| Outcome | Baseline | Both yes | Hand-set only | Baseline only | Neither |
|---|---|---:|---:|---:|---:|
| Hit (9) | Alert at reset | 2 | 1 | 2 | 4 |
| Hit (9) | Never alert | 0 | 3 | 0 | 6 |
| False alarm (3) | Alert at reset | 2 | 0 | 1 | 0 |
| False alarm (3) | Never alert | 0 | 2 | 0 | 1 |
