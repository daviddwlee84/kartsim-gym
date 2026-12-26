# Evaluation: which driver would you enter in a race?

[Learning map](../learn/index.md) · Before this: [Policies and episodes](fundamentals.md) · [Your first race](../guide/first-race.md)

One driver posts a 99-second time and crashes on four other attempts. Another finishes all five in 105 seconds each. The first set the fastest race time; the second finished more reliably in these trials. Decide **before testing** whether you want a record, reliable finishes or a driver that can handle a new track.

## Read the denominator

A policy assigns probabilities to controls. **Deterministic** driving takes the most likely choice for each control. **Sampled** driving draws from those probabilities. Even on a familiar start, one unlikely steering choice can send the driver into a corner it rarely sees. Repeating an identical deterministic race checks reproducibility, not robustness to those choices.

KartSim's `evaluate --sampled 4` runs one deterministic official race plus four sampled races. The summary pools all five for `finish_rate`, but computes time percentiles only from finishes. The v1 benchmark's `official` task instead pools one deterministic and **16** sampled races. Always name the protocol.

**Paper exercise (invented races).** The deterministic time is 102 s. The sampled outcomes are 100 s, timeout, 110 s and `stuck`. What goes in the report?

- Overall finish rate: `3/5 = 60%`. Sampled alone: `2/4 = 50%`.
- Pooled median finish time: 102 s, the middle of 100, 102 and 110.

Now turn the 110-second finish into a crash. The median improves to 101 s while completion falls to 40%. Dropping the slowest finisher can make a worse driver look faster. Keep failures in the finish denominator; never assign them imaginary finish times.

## Pair the tests, then check what changed

Compare two training methods using the same parent and budget within each seed pair. Match evaluation conditions too: v1 uses `task.seed + episode index`. Calculate differences within pairs before summarising. More races from one checkpoint cannot replace independently trained policies.

In the [three paired camera studies](../research/vision-followup.md), [DAgger](dagger.md) practised on states visited by the learner. Its comparison student got equally many additional labels from teacher driving. Starting weights matched **within** each pair but differed across studies. DAgger drove farther in all three clean comparisons, yet neither student finished in any pair. This supports better progress on this track, not dependable two-lap driving.

What about recovery? Forcing right when a driver already steers right is a **no-op**. Report it, but require changed inputs on both sides for a paired recovery comparison. Only one of three right tests qualified. Even there, the override changed 7/8 DAgger decisions versus 2/8 for its counterpart. The same request did not deliver the same disturbance.

## Protect the next test

A race timeout is a failure. A different question is how much training the first finish takes. **Illustration:** one seed succeeds at update 40; another has not succeeded by the budget of 64. The latter is **right-censored**: its eventual time is unknown. Report 1/2 hits and a capped mean of `(40 + 64) / 2 = 52` updates, not a claim that both succeeded.

Choosing a checkpoint after inspecting a track makes it development data. Keep reverse layouts and close variants together, and check parent training history before claiming [transfer](transfer.md). The [proposed transfer protocol](../research/transfer.md) explains how to seal a fresh test. For why small seed counts matter, see [Agarwal et al. (2021)](https://arxiv.org/abs/2108.13264).

**Case study:** [Which finishes belong in the denominator?](../research/camera-finish.md)

**Try two controls:** Why are eight extra [finishes under steering error](../research/driving-panel.md) not eight extra recoveries? Why swap the starting slots in a [two-driver race](../research/duel.md) if the policies are frozen?

**In traffic:** how many independent experiments are there when [eight seats share one policy](../research/pack.md) in the same world?

Test [the same weights on one to eight seats](../research/grid-sweep.md) without treating correlated drivers as independent races.

When [decomposing the winning margin](../research/rival-margin-source.md), why must all components use the same two actions? How can the solo contribution exceed 100%?

In the [residual scale test](../research/rival-residual-scale.md), why do two changed offsets in one slot count as one approach? Why check the normal branch too?

In the [closed-loop coast test](../research/rival-coast-control.md), could the number of impacts fall even as more approaches involve contact?

In the [96-decision follow-up](../research/rival-coast-horizon.md), why distinguish a delayed first impact from an additional impact on an already affected start?

In the [contact partner audit](../research/rival-contact-pairs.md), how could several positive impact reports describe one continuous encounter?

In the [one-decision test](../research/rival-single-coast.md), why count newly affected approaches even if the total number of contacts falls?

In the [feedback diagnostic](../research/rival-coast-feedback.md), why must the next observation contain the executed command even while replaying another trajectory's inputs?

In the [factorial comparison](../research/rival-feedback-heads.md), how can a steering effect change when the other four heads switch from live control to replay?

In the [fresh approach screen](../research/rival-fresh-approaches.md), why report failed screens and ineffective edits alongside the approaches with usable decision windows?

When [exchanging one rival's measurements](../research/rival-late-attribution.md), why identify the seat again on each history instead of using a fixed row index?

After [changing one Exceed decision](../research/rival-exceed-fork.md), how could the next policy action differ even when observed speed and route progress match?

In the [new-opponent replication](../research/rival-swap-replication.md), how many independent observations would repeated score changes within one approach justify counting?

In the [independent eight-kart screen](../research/rival-eight-coverage.md), why report how many windows reached offset 46 separately from the number of usable encounters?

In the [Exceed observation test](../research/rival-exceed-echo.md), what can identical vehicle trajectories tell us about physical effects, and which internal state remains unobserved?

In the [pre-impact logit probe](../research/rival-lift-logits.md), why subtract each head's mean before comparing scores? Does a measurable change in a score mean the selected command will change?

In the [rival lift experiment](../research/grid-rival-lift.md), why compare the effect of a throttle change twice, with and without rival measurements? Could an apparent response after contact be explained by the focal kart's own motion?

Why can [clearing the peer mask](../research/grid-visibility.md) and [keeping presence but hiding measurements](../research/grid-presence.md) give different answers? What can a set encoder still infer from valid zero rows?

In the [route-order audit](../research/grid-position-change.md), how can a driver gain more places without contact while the field records more contacts? Why are 164 pair records not 164 independent races?

In the [three-, five- and eight-kart comparison](../research/set-grid-transfer.md), what stays fixed when reversing the peer rows? What can change once a different adapter actually controls the focal kart?

Compare a [fixed inventory](../research/coverage-registry.md) with a [peer-permutation test](../research/set-opponents.md): which changes the population, and which changes the same observation?

In the [third-teacher comparison](../research/third-teacher-value.md), why average candidate gains rather than select the best teacher after seeing the scores? Could one student reproduce the union of three teachers' successes?

Why do all four legacy test roads share one code? Inspect [difficulty and grouped validation](../research/difficulty.md) before extrapolating.

Compare [peer visibility and slipstream](../research/traffic-transfer.md) with the [teammate-only intervention](../research/team-transfer.md). Why not count every burst or teammate-sensitive action as a success?

[Reading regional names](../names.md): why can two different kart IDs have the same model string?

Compare [following per opportunity](../research/racecraft-probe.md) with a [count-preserving teammate placebo](../research/partner-placebo.md). What remains uncontrolled?

Why [train and test with the same grid size](../research/matched-duels.md)? Distinguish learning without a signal from losing it only at evaluation.

Compare [reflected inference](../research/mirror-probe.md) on an exposed panel with the original first-visit result. Which differences are paired, and which were selected after looking at the data?

Why is a [warning near a fall terminal](../research/fall-warning.md) not necessarily useful to a live driver? Compare the windowed result with the first alert.

How informative is zero success if a [separately frozen positive control](../research/pass-positive-control.md) also fails most of the same opportunities?

[Swap one command in both directions](../research/exposure-drift.md). Is a change that breaks a successful run sufficient to repair a failed one?

A [forced-reset ledger](../research/reset-cause.md) shows why a terminal label can conflate different causes. What should a recovery benchmark count separately?

Compare [standard and rescue-free finish rates](../research/rescue-free.md). Why keep nonfinishers in both denominators? A [training-only passing calibration](../research/calibrate-passes.md) illustrates a separate problem: a test where positive and negative controls tie.

When [four successful interventions share one prefix](../research/pass-feasibility.md), should the unit of analysis be the intervention or the opportunity? Compare that choice with [keeping all starts in a rescue-free coverage audit](../research/rescue-coverage.md).

Compare [counting rescues after steering disruption](../research/recovery-rescues.md) with [charging for them during learning](../research/rescue-signal.md). Which would demonstrate a policy improvement? Why do [two selected passing controls](../research/pass-demonstrations.md) not measure the pass rate?

Choose an endpoint before comparing [rescue costs](../research/rescue-incentive.md). Contrast [observed contact histories](../research/contact-branches.md) with [pre-cut passing geometry](../research/pass-geometry.md): which parts of a trajectory can you use to select a fair comparison?

Why can a [positive control pass](../research/pass-geometry.md) while [both peer conditions fail](../research/peer-substitution.md)? Consider which driver generated the approach and which took over.

Check the [unadapted handoff](../research/handoff-control.md) before attributing an interruption to the opponent encoder. Which kart missed the progress threshold?

How does the [same-base visibility test](../research/same-base-passes.md) avoid switching the underlying driver, and why are the 69 pairs not independent?

In the [non-training rival test](../research/same-base-transfer.md), why require improvement in each slot of each rival rather than only in the pooled count?

Why is [a gain in all three seeds](../research/strict-retention.md) different from a finish shared by all three? In the [interruption audit](../research/pass-interruptions.md), why would dropping the interrupted branches change the question?

Can [nine finishes in nine starts](../research/strict-stability.md) coexist with a failed transfer criterion? Compare the difference between outcomes and paired effects to the difference between a [pre-cut prediction and a completed pass](../research/pass-gap.md).

[Paired passing milestones](../research/pass-milestones.md) can reveal whether a driver closes the gap or holds a lead. Why measure both over all branches, including interruptions?

In [mixed-kart training](../research/kart-diversity.md), which quantities must stay fixed to separate vehicle diversity from additional road exposure? Why report the practice kart separately?

Why can a [three-kart intersection](../research/kart-consistency.md) grow while the union shrinks? Compare seed 243 before pooling any training seeds.

A [single-driver passing control](../research/same-base-opponent.md) keeps the same policy before and after the approach. What else would you need to show that an opponent observation helped?

Why is a [verified training record](../research/scratch-lineage.md) necessary but insufficient for certifying a genuinely unseen route? Use the [exposure inventory](../research/exposure-inventory.md) to distinguish eight candidate training roads, 36 earlier project IDs and 59 development directions. Why not add all three numbers?

The [slot diagnosis](../research/pass-slot-diagnosis.md) distinguishes finding an opportunity, reaching the other driver and sustaining a lead. Which denominator answers each question?

In the [terminal cluster audit](../research/shared-dnf-clusters.md), why can six endpoints in a narrow interval fail the cross-family test? Why is the final route distance insufficient to locate the first driving error?

In the [nine-driver coverage audit](../research/coverage-complement.md), how can a family have more strict finishes but fewer distinct roads covered? Why would choosing a different successful driver after each race overstate deployable performance?

In the [59-direction student evaluation](../research/student-development-coverage.md), why can the raw finish rate differ from the mean over 51 proxy groups? What does the weakest fold reveal that the overall rate hides?

In the [two-panel audit](../research/panel-shift.md), why does omitting fold 1 reverse both PPO comparisons but not the Student comparison? How would you distinguish a change in road mix from a change in model quality?

Compare [the same frozen students outside training](../research/width-transfer.md) with [their source tests](../research/source-width.md). What would an independent sealed benchmark require beyond the proxy checks?

In [paired rival visibility](../research/pass-spacing.md), how do you separate holding a lead from passing within eight metres, without rewarding a risky approach?

In the [cross-rival contact analysis](../research/peer-contact-tail.md), why leave out all seeds from the same approach together? Compare the number of branches with contact to the total number of contact ticks.

In the [transfer replay](../research/transfer-lead.md), why must the original branch outcomes be reproduced before interpreting held lead separately from crossing and contact?

When [a rival triggers the first interruption](../research/transfer-interruptions.md), which additional observations would distinguish a voluntary slowdown from forced contact?

In the [transfer timing replay](../research/transfer-motion-timing.md), can contact and low progress recorded in the same decision be ordered? What would establish causation rather than timing?

In the [following comparison](../research/transfer-following.md), why can two drivers remain close for a sustained interval without either learning to cooperate?

In the [rival speed comparison](../research/following-response.md), what do the unmodified controls tell us that simply measuring time behind another kart cannot?

Why require both an [absolute advantage on new approaches](../research/absolute-following.md) and a larger change relative to each mode’s unmodified run?

The [eight-car spectator replay](../research/pack-replay.md) shows eight finish times. Why does it still represent only one shared race, and why would combining solo recordings not reproduce it?

In a [test of holding the lead](../research/lead-defence.md), why is a race without a closing rival neither a defensive win nor a loss? Count the starts, triggered histories and paired continuations separately.

In [the teammate gap control](../research/team-gap-control.md), which inputs still tell a driver where its partner is? Why does setting one number to zero not test the effect of removing all teammate awareness?

Why add the [adaptation-only control](../research/adapt-transfer.md) before attributing a change on other roads to the anchor term? Compare the same seed and direction, not just aggregate totals.

For [anchored students on different roads](../research/anchor-transfer.md), why keep the seed that failed on the training target? What would selecting only the two six-road finishers change about the claim? Distinguish unseen by the model from unseen by the researcher.

In the [mixed grid](../research/pack-mixed-grid.md), compare the same starting slot with and without peer information. Can a driver finish faster but rank lower? Check both finish counts before comparing mean ranks: a DNF drops out of the mean. A contact between two other karts also changes the race total without touching the driver you are scoring.
