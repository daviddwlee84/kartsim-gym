# Recovery: did the teacher actually save the kart?

[Learning map](../learn/index.md) · Prerequisite: [DAgger](dagger.md)

The camera driver scrapes a wall. A teacher takes over and gets the kart moving.
Should we practise those steering corrections more often? Before changing the
training data, ask **what would have happened if the student had kept driving?**
A scrape on the way out of a bend can look alarming even when the kart is already
pointed down the next straight.

## Choose when to intervene

A *trigger* marks a moment to investigate. First wall contact is easy to detect
but catches harmless scrapes. Waiting until 32 decisions before a race ends
selects severe cases in hindsight. You cannot know that moment live. In the
[handoff audit](../research/recovery-experiments.md), three of four such late
cases had only `32 × 0.032 = 1.024` seconds left before `noProgress` ended the
race. A poor result there may reflect the deadline as much as the driver.

For training, the strict KartSim study used a separate set of steering
perturbations. After the disturbance and no earlier than decision 200, it looked
for signed forward speed below 45 km/h, or below 90 km/h while touching a wall.
That catches reverse motion too. These simulator signals guide data collection;
the camera student still has to recognise trouble from images alone.

## Give both drivers the same problem

Let the student continue. Then reset to the **original start** with the same seed
and replay every executed control, including forced steering. Check that the
image, simulator state, progress and clock match just before the chosen action.
Now hand control to the state-based teacher. Do not reposition the kart or
restart the stall timer at handoff. A standing restart would erase the momentum
that might be pinning the kart against the wall.

Score each branch on gaining 100 m from the handoff point or finishing within
12 seconds. Count a **save** only when the student fails and the teacher passes.
The reverse is a harm. If recording stops early without a game outcome or a
success, the result is unknown, not a failure.

**Try it on paper (illustrative).** Both drivers start at 840 m. Neither
finishes. Over 12 seconds the student peaks at 932 m and the teacher at 946 m.
The gains are 92 m and 106 m: a save. Change the student's peak to 941 m.
Both now pass. Keeping only teacher successes would have labelled both cases
as rescues.

## Does practising saves help?

In the [strict sampling experiment](../research/recovery-experiments.md), two
of twelve overrides changed no inputs. The teacher passed all ten remaining
cases, but the student passed eight. The two saves supplied **226 training
targets, not 226 independent rescues**. Future outcomes selected examples
offline. With the same training budget, giving those targets four times the
sampling weight improved forced-left progress but cut clean progress from
1,523 m to 734 m versus uniform sampling. Neither student finished.

[Ross, Gordon and Bagnell](https://proceedings.mlr.press/v15/ross11a.html)
explain why imitation learners need examples from states they visit. The paired
save test asks a further question: which examples deserve extra practice?
Next, compare [alternative teachers](teachers.md) and design an
[unassisted evaluation](evaluation.md) on fresh cases.

**Counterfactual:** compare [identical histories after a wall impact](../research/recovery-forks.md) with the input fault enabled and disabled.

**Keep the fault active:** does [predicting the queued input echo](../research/delay-recovery.md) change the result without removing latency?

Which part of the correction needs live state? Compare [feedback, a short pulse and a full tape](../research/contact-response.md).

The [Expert recovered](../research/camera-recovery.md), but the [camera students lost their clean finish](../research/camera-recovery-pilot.md). Why is the clean run an essential control before crediting a recovery intervention?

Does [rehearsing a clean Expert trajectory](../research/camera-retention.md) preserve the camera driver's own behavior? Compare the two policies' clean runs before interpreting the intervention results.

In the [camera opening audit](../research/camera-preservation.md), the first command changed long before the disturbance. Why are later differences at the same time index no longer comparisons on identical observations?

In the [Desert rescue audit](../research/desert-resets.md), what can the terminal label tell you without observing each reset request?

In the [Desert re-entry experiment](../research/desert-reentry.md), why must a finish after the first reset still be counted as assisted?

Contrast [acting before a reset](../research/desert-approach.md) with [acting after it](../research/desert-reentry.md). Which protocol can still yield a zero-rescue finish?

The [same student](../research/student-recovery-coverage.md) can yield a failed early handoff and a successful later one. Why is elapsed time not a measure of recoverability?

In the [direction comparison](../research/contact-direction-control.md), why can Left and Right together cover all starts in hindsight even though neither preserves every clean finish? Why was a Left-only success impossible on this particular panel?

Compare the [first-contact clearance rule](../research/first-contact-abstention.md) with waiting for a second contact. How can two rules retain 46 of 48 clean finishes yet lose different starts and preserve different recoveries?

In the [two-contact comparison](../research/steering-abstention.md), why did waiting fix three regressions but also prevent all three successful interventions? Does a brief contact necessarily mean that no correction is needed?

In the [Right retention test](../research/steering-retention.md), why separate the three original conversions from the 48 clean starts? What do missed triggers and unchanged commands tell you about the intervention?

In the [steering comparison](../research/wall-steering.md), all three Students finished `village_R14` after a short Right input. Why would a positive three-second progress label miss two of those recoveries?

In the [paired wall experiment](../research/wall-counterfactual.md), why compare actions from the same first-contact state? The [advantage model](../research/wall-advantage.md) chose eight interventions, but six lacked a valid label. How does that limit the meaning of the positive average?

The [learned warning](../research/rescue-warning.md) converted both targets, but missed both warning windows. How does [exchanging first alerts](../research/warning-clock-swap.md) test whether the timing was useful? Why is a clean road needed as well?

In the [timing check](../research/assisted-timing.md), why prefer the slower early `china_R09` finish to the faster late finish? What does a 256 ms shift test that an exact replay cannot?

In the [assisted finish search](../research/assisted-conversion.md), what does a rescue-free replay prove? Which piece of information would be missing if the driver had to decide when to intervene live?

In the [common-clock audit](../research/ray-common-clock.md), how do four extra rescues during shared race time become ten fewer over full races? Why does matching elapsed ticks still not match the hazards encountered?

In the [ray retention test](../research/ray-retention.md), why compare individual roads gained and lost instead of just counting finishes? Can a driver have fewer rescue events because it failed sooner?

In the [live ray test](../research/live-approach.md), which inputs are available to the trigger and which are reserved for scoring? Why can an early warning consume the only intervention before the driver needs it?

In the [neighboring timing test](../research/ice-approach-timing.md), the late branch crossed 224 m before the window ended. Why did it still fail? What would change if each branch started its own scoring clock?

In the [Ice approach test](../research/ice-approach.md), why did two unassisted crossings on the same start produce only one on-time clearance? Why is neither a strict finish?

In the [reverse maneuver test](../research/ice-stall-escape.md), why did a branch that gained 1,394 m fail the 30 m escape criterion? Compare the first rescue tick with the first qualifying progress sample.

In the [section 3 audit](../research/ice-section-stall.md), why keep the running progress record and rescue history from before entering the section? Why do three overlapping matches not count as three replications?

In the [Ice first-stall replay](../research/ice-stall-trace.md), how can nine drivers reach nearly identical terminal progress but stall first in two different sections? Why distinguish the onset of a stall from its confirmation?

In the [second road panel](../research/wall-response-replication.md), both interventions share one Live control. Why can the Live strict count still differ between the two comparisons? What is held out from the student but not from the researchers?

When [masking only the wall flag](../research/wall-flag-ablation.md), why compare both proposals on the same live state? How can two tapes differ long after the mask is removed?

In the [first-wall comparison](../research/transfer-wall-response.md), both arms use the same student after the hold. What does a Live-only strict finish tell us about response timing? Why does it not isolate the wall feature itself?

In the [input-hold comparison](../research/transfer-feedback.md), why compare live control and recorded commands at the same deadline before counting later finishes?

In the [held-input replication](../research/feedback-replication.md), why separate a driver that finishes late from a frozen action sequence that ends before the simulator terminates?

When [the hold doubles from 256 to 512 ms](../research/feedback-duration.md), why compare the same changed student–road pairs as well as the full panel?

In the [paired time audit](../research/recovery-time-cost.md), why do only 11 of 24 matched cases contribute a finish-time difference? How could measuring only those races hide a loss of coverage?

After [first contact with another kart](../research/pack-contact-feedback.md), live control reduces total impacts but advances farther on only two grids. What do identical traffic commands hold fixed? Why can trajectories still differ? Compare the two visibility modes without collisions before attributing their difference to contact.

After [correcting the warning odds](../research/wall-prior-control.md), can a fixed threshold trigger on time if an earlier score equals the highest score in the final 16 decisions? Explain why changing the class prior cannot reverse their order.

In the [live warning study](../research/live-wall-trigger.md), why score the alert against the unmodified student's wall time rather than the assisted run's wall time? How could an accurate alarm still lead to a worse race?

In the [pre-wall handoff study](../research/pre-wall-handoffs.md), what information would a live driver need to intervene before the first wall flag? Why is finishing after a short handoff different from both an autonomous finish and a full teacher takeover?

If a [later contact test](../research/mid-race-contact.md) has no qualifying hit for a grid, why is that different from avoiding contact through feedback? Check which commands the kart actually applies before the trigger.

In [post-contact PPO](../research/contact-rehearsal.md), one learner starts updating after a hit and another at a fixed decision. Which differences besides contact could affect their training? Why compare each with the unchanged parent on the same later hits?

After [one changed command](../research/peer-first-action.md), why can the next nearest-first command differ from the unmodified driver's command? What does matching a progress class tell you that matching the full trajectory would not?

When [driving both peer orders](../research/peer-order-driving.md), why must the first differing command agree with the fixed-history test, but not necessarily the second? Why can other karts move differently despite receiving identical commands?

In the [96-decision peer order test](../research/peer-order-window.md), why replay the original commands even if the reordered query suggests a different action? What would executing it change about later comparisons?

In the [peer order audit](../research/peer-order-audit.md), why must each presence mask move with its peer row? Can an unchanged command on the first decision rule out later differences in a race?

Compare [masking peers after impact](../research/contact-peer-control.md) with holding the previous command for 256 ms. Which comparison holds response time fixed? Why should the same impact not be counted as a new independent case?

When [repeating live impacts with new neighbours](../research/impact-orders.md), why freeze the first contact rule and evaluate each order separately? Explain how pooling could hide an order with too few qualifying cases.

In [matched recovery rehearsal](../research/recovery-rehearsal.md), what if the same hold changes a command for one student only? Why keep the race in the scheduled denominator but separate it from a paired recovery win?

In the [post-hold teacher bank](../research/held-teachers.md), why exclude the eight forced commands and any branch with no effective change? What bias remains if only teachers that finish without rescue supply labels?

On a [live approach to an impact](../research/live-impact-entry.md), how can repeating a command change every input in a hold but leave route gain unchanged? Compare command differences, route gains and impacts separately.

For [sustained forward motion](../research/recovery-settling.md), start a new clock when the hold ends. A kart may already be moving at release. What would a short time to the first qualifying streak tell you if the same kart later stalls? Compare the undisturbed run at the same decision before attributing motion to a correction.
