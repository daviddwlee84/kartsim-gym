# Can a first-contact steering rule transfer across road groups?

[Recovery](../learn/recovery.md) · [Fixed steering controls](contact-direction-control.md) · [Research queue](research-queue.md)

**The selector missed both requirements on the historical panel.** A rule
trained to predict short-term progress gained one rescue-free finish on
`village_R14` and lost two on opposite directions of `china_R02`. It finished
**47/51** starts strictly, one fewer than uninterrupted driving (Live). The
fixed requirement was to preserve **all 48** clean finishes **and** convert
**all three** original failures. Retire this selector and keep Live as the default.

## Compare the same 51 starts

This is a retrospective evaluation on the [R98 development panel](contact-direction-control.md).
The fixed-arm outcomes were already public and known when the rule was
designed. The 17 directions span 15 road groups. Each direction has one
official start per frozen width-256 Student (model seeds 281, 282 and 283).
All used reset seed 999, practice kart 0, deterministic inference and JS
`6c631c8`. The three original failures share one road group. Neither the
three models nor the four methods supply independent road samples.

At the first pre-action wall contact, choose Live or force steering Left
or Right for eight decisions (256 ms). The other four action heads remain
live. Then return all control to the Student. There is no second choice.
For each prediction, take the complete archived outcome for that start and
arm. No trajectory was spliced, simulated again or removed for ending early.

A **strict** finish requires completion with zero automatic rescues. A
conversion also requires a changed command and at least one policy decision
after handoff. The four middle outcome counts below partition the same 51
starts in every row. Net change is conversions minus losses relative to Live.

| Method | Retained /48 | Lost /48 | Converted /3 | Still failed /3 | Strict /51 | Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Live | 48 | 0 | 0 | 3 | 48 | 0 |
| Fixed Left | 43 | 5 | 1 | 2 | 44 | −4 |
| Fixed Right | 45 | 3 | 3 | 0 | 48 | 0 |
| Selector | 46 | 2 | 1 | 2 | 47 | −1 |

Equal totals can hide different outcomes. Compared directly with fixed
Right, the selector gained one strict finish and lost two. They shared 46
strict finishes and two failures. Compared with fixed Left, the selector
gained six and lost three. They shared 41 strict finishes and one failure.

### Which choices mattered?

These five starts cover every original failure and every new loss. The other
46 remained strict under the selector. An edit counts a steering decision
that actually differed from the policy command.

| Direction | Model seed | First contact decision | Choice | Edits | Live → selector |
| --- | ---: | ---: | --- | ---: | --- |
| `village_R14` | 281 | 619 | Right | 8 | noProgress → strict (201.920 s) |
| `village_R14` | 282 | 1,349 | Live | 0 | noProgress → noProgress |
| `village_R14` | 283 | 1,921 | Left | 0 | stuck → stuck |
| `china_R02` | 282 | 354 | Right | 7 | strict → noProgress |
| `china_R02_rvs` | 281 | 713 | Right | 8 | strict → noProgress |

**Twelve starts never triggered** and all finished strictly under Live.
Of the 39 contacts, the selector abstained on 12 because neither predicted
gain cleared the minimum. It chose Left on five and Right on 22. Of 27
pulses, 21 changed a command (three Left and 18 Right) and six changed none.
For example, the driver
already steered Left throughout the pulse on the third original failure.
Every pulse returned control. All arms had zero rescues, assisted finishes,
falls and other terminal causes.

| Method | Changed / pulses | No change / pulses | noProgress /51 | Stuck /51 |
| --- | ---: | ---: | ---: | ---: |
| Live | — | — | 2 | 1 |
| Fixed Left | 32/39 | 7/39 | 5 | 2 |
| Fixed Right | 29/39 | 10/39 | 3 | 0 |
| Selector | 21/27 | 6/27 | 3 | 1 |

### Model and road denominators

Each seed has 16 clean starts and one original failure. Cells give retained
finishes out of 16 plus conversions out of one. Seed 281 broke even by
exchanging a clean finish for a conversion.

| Model seed | Live | Left | Right | Selector |
| --- | ---: | ---: | ---: | ---: |
| 281 | 16 + 0 | 14 + 0 | 15 + 1 | 15 + 1 |
| 282 | 16 + 0 | 14 + 1 | 15 + 1 | 15 + 0 |
| 283 | 16 + 0 | 15 + 0 | 15 + 1 | 16 + 0 |

Below, each direction contributes three starts. On `village_R14` the
counts are conversions out of three; elsewhere they are retentions out of
three. The other rate in each case has a zero denominator and is undefined.

| Direction | Live | Left | Right | Selector |
| --- | ---: | ---: | ---: | ---: |
| `village_R14` | 0 | 1 | 3 | 1 |
| `beach_R03` | 3 | 2 | 3 | 3 |
| `beach_R04` | 3 | 3 | 2 | 3 |
| `china_R02` | 3 | 3 | 2 | 2 |
| `china_R02_rvs` | 3 | 1 | 2 | 2 |
| `fairy_R03` | 3 | 2 | 3 | 3 |
| `wkc_R03` | 3 | 2 | 3 | 3 |
| Each of the ten directions below | 3 | 3 | 3 | 3 |

The ten unchanged directions are `desert_R04`, `forest_R07`, `park_R01`,
`village_I02`, `village_R02`, `village_R10`, `wkc_R01`, `wkc_R06`, `wkc_R07`
and `wkc_R12`. The two `china_R02` directions form one group: 6/6 for Live
and 4/6 for each alternative. `village_I02` and `village_R10` form another:
6/6 throughout. Each remaining group is a single direction with three starts.

## What the selector could learn

1. Start from 54 [R87 paired steering trials](wall-steering.md) using the
   [R85 first-contact states](wall-counterfactual.md). Exclude
   every evaluation road group, both directions and matching road hashes.
   Only forward `village_R14` overlapped, removing three starts. Of the 51
   remaining training candidates, 22 had both gain labels, six only Left,
   15 only Right and eight neither. Use only the 22 complete pairs. Each
   label is mean progress relative to Live at offsets 81–96 inclusive, in
   metres. Missing labels stay missing.
2. Exclude the evaluated model seed from each fit. That leaves 15, 14 and
   15 rows for seeds 281, 282 and 283 respectively, each from eight training
   groups. The folds reuse rows. Use 58 first-contact features: motion,
   steering and drift state, gates and rays. Exclude road and model IDs,
   clocks, lap, contact index and later outcomes.
3. For each fold, standardize using training means and population standard
   deviations floored at 0.00001, clip to ±8 and recenter on the clipped
   training means. Fit separate ridge regressions for Left and Right using
   the same rows, an intercept equal to mean gain and a penalty equal to
   the row count. Apply those training transforms to the [R95 contact
   observations](first-contact-abstention.md). Choose a pulse only when its
   unrounded prediction exceeds both zero and the other prediction by more
   than 1e−9 m. Otherwise keep Live.

## When does a missing gain mean zero?

All four [R87 finishes](wall-steering.md#one-road-three-different-contacts)
came on the excluded `village_R14`. Across the remaining 51 starts, Live,
Left and Right each had **zero finishes**, even counting assisted ones.
The regressions targeted short-term progress gains.
Their 22 complete training pairs are separate from the
[22 evaluation starts](contact-window-order.md#which-starts-count).

The original labels require a changed command. To measure the effect of
assigning a rule, consider a no-op opposite a valid measurement. The latter
establishes a complete Live window with no rescue through it. The no-op
must match Live's entire command tape, progress and terminal record,
including rescue events. Its gain is then exactly zero by construction.
Keep measured zeros distinct. Never fill a short or assisted window.

Excluding `village_R14` removes two of R87's 18 Left no-ops and leaves
all seven Right no-ops. The remaining 16 Left and seven Right no-ops
cannot coincide because the first proposal cannot
point both ways. At most eight of these 23 starts lack both labels, so at
least 15 have a valid opposite arm. At most 21 do (six Left-only plus 15
Right-only). Adding those zeros to the 22 pairs gives **37–43 complete
pairs** before excluding each seed. The counts do not identify the rows.

## Would adding a zero shrink the prediction?

Take a line with an unpenalized intercept. Minimize the sum of squared
errors plus λ times the squared slope, keeping the input scale fixed.
With points (−1, 3) and (1, 13) and λ = 2, the prediction at −3 is 1/2.
Add (−3, 0). The prediction becomes `16/3 − 52/(8 + λ)`: **2/15** with
the same total penalty coefficient, but **20/33** if λ rises to 3 with
the row count. In the second case the prediction moves farther from zero.

Two separate comparisons could test this. Keep folds, feature transforms,
total penalty coefficients and decision thresholds fixed in each:

- Start with the complete pairs. Independently include or omit the verified
  zeros and the opposite arms' existing measurements to separate their effects.
- Start with all valid measurements for each arm. Independently add or omit
  zeros for Left and Right to see which arm changes the choice.

These are proposed checks. No model was refitted or finish benefit established.

## Prediction lock and verification limits

The local record binds all 51 ordered choices, including the 12 misses with
no predicted gains, to a saved prediction digest. The recorded registration
precedes the scoring supervisor's start by about 110 seconds. The scoring
step joined those choices to [R88 Live and Right](steering-retention.md)
and R98 Left by model and direction. The stored IDs, choices and reasons
match the registered copy. Local timestamps cannot independently prove when
files were read, process isolation or an externally verified order of events.
The lock cannot make an already published panel blind.

The three offline stages used about 0.82 CPU seconds and 1.17 active elapsed
seconds in the supervisor logs, excluding waits for review. The protocol
allowed 60 CPU and 180 active elapsed seconds. The six linear solves required
no simulator resets or policy updates.

An independent offline check joined the locked choices to the archived
controls, checked 141 command records and reconstructed steering edits.
All 51 rows, the four methods' totals, the breakdowns by model, direction
and road group, and the decision against both requirements matched the
original scoring output. This check used the frozen predictions without
refitting the regressions or tuning the rule.

The table arithmetic is public. Reconstructing the fits, individual outcomes
and their ordering requires private observations, labels, branch records and
receipts. This retrospective comparison cannot establish performance on
unseen roads, other model seeds or naturally occurring failures.
