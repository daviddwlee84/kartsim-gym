# Racing AI research log

**Research snapshot · 2026-12-27.** The [2,910-episode stress matrix](research/driving-panel.md#full-stress-matrix) is complete. Under official-start disturbances the eight-track driver finished 267/495 vs 157/495 for the expert, but both failed every run on two layouts. These are development results, not a sealed-road benchmark.

**[Research priorities](research/research-queue.md)** · [How experiments advance](research/research-loop.md)

- **[How closely did center-ray timing match the wait for a wall flag?](research/center-ray-timing.md)** At first confirmation, the estimate was 1.435002 s shorter on `village_R01_rvs` and 0.026316 s longer on `village_R12`. Each track contributed one PPO run without an override.

- **Consecutive sharp turns outside KartSim:** With [two steps of preview](research/synthetic-double-preview.md), the learned policies completed 274/320 synthetic runs. That was 35.625 percentage points above the one-step upper bound and 51.25 points above the learned one-step policies.

- **Synthetic control outside KartSim:** With [one step of preview](research/synthetic-lane-preview.md), a tabular learner completed 84/100 evaluations versus 0/100 without preview. Five seeds shared ten pairs of routes with a sharp bend at the same step.

- **Can a [64-decision takeover after a wall hit](research/wall-takeover.md) restore progress?** None of the four races recovered. On `village_R01_rvs`, both runs ended after 4.832 seconds from the first wall signal. On `village_R12`, the assisted run ended after 4.800 seconds versus 15.264 for PPO alone, triggering the stopping rule.

- **Does one neutral command after a wall hit help?** In [three pairs of official starts](research/wall-recovery.md) (six races), control and neutral each recorded one long continuation and one rescue-free finish, both on `village_R01`. Neither met either measure on the two development tracks. On `village_R12`, neutral failed 5.632 nominal seconds earlier.

- **Does releasing every key simply delay the start?** On one previously exposed `village_R02` start, Student 281 gained 0.760 m in [eight decisions after handoff](research/start-handoff.md) versus 1.846 m in the later baseline's first eight decisions. The observations still differed after aligning the starts. The comparison cannot isolate the effect of starting boost.

- **Can neutral steering warn of a stall?** [Two comparisons of R85 runs](research/r85-neutral-ranking.md) used different controls. Time alone won every within-run pair and tied every same-time pair. At matched times, neutral steering gave five wins, five ties and four losses across 14 pairs. Two reused control windows accounted for four wins. The scores cannot establish an improvement in warning performance.

- **Reverse China R03:** Three Students' [first stalls](research/r03-steering.md) spanned 0.435 m of recorded progress. All three left steering neutral at 24/32 offsets before the stall and 31/32 during confirmation. Only the latter exceeded the earlier range of 0–28 per 32 decisions. Identifying the stall required the next 1.024 seconds of progress, so this comparison gives no advance warning.

- **Which roads had finishes both ways?** [Matching R69 records by family and seed label](research/paired-direction.md) gave 12 of 63 pairs under both strict and ordinary finish counts. The only finish with a recorded rescue was Sixteen 152 on `china_R01` forward. That label did not finish in reverse. Seven of 14 directions had no finishes. Only two of seven previously exposed roads had finishes both ways: `china_R02` and `village_I02`.

- **How long was the drift key held?** In [one late stall](research/drift-key-holds.md), the key was up at command 3879, then held for 163 decisions (3880–4042). Reconstructed progress increased by 0.028 m during the final 151 decisions (3892–4042). None of the 63 runs on the other 21 starts reached the post hoc threshold of 151 consecutive presses. Key presses alone cannot establish physical drifting. Releasing the key remains untested.

- **Does an early lead last?** In the [first-contact reconstruction](research/contact-window-order.md), Left and Right had the same strict finish status on 18 of 22 starts. Of the four remaining starts across three road groups, one reversed the early ranking. Including both comparisons with Live gives only five distinct starts across four groups with any finish difference. These historical counts cannot estimate prediction accuracy.

- **First wall contact:** the [steering selector](research/contact-direction-transfer.md) retained 46/48 clean finishes and converted 1/3 failures on the historical development panel. Independent offline scoring confirmed 47/51 strict finishes. Both losses came from the same road group. Keep Live as the default.

- **Can a flying start replace a replayed prefix?** [Single-kart comparison](research/prefix-replay.md): five pairings on `forest_R02` matched route, speed and nitro inventory, but none matched the boost gauge within 0.10. The first PPO update was reproducible in a separate capture; learning gains remain unproven.

- **R112: independent checks passed; mechanism evidence remains insufficient.** [Locked Exceed gaps](research/rival-locked-lift.md) yielded 14 triggers, 13 slower targets and seven starts with a common window. The sole near case (0/1 flips) also contributed to the far comparison (0/7, two more unexposed).

- **Execution or observation?** [Crossing Exceed with its recorded input](research/rival-exceed-echo.md) made drift and acceleration follow the observation in the single R108 case. With that observation fixed, the measured vehicle trajectories matched for both executed values.

- **Independent eight-kart screen:** [Eight 141](research/rival-eight-coverage.md) yielded four usable approaches, all on `china_R07`. Exceed flipped on 0/4. Only one window reached offset 46; R109 remains below its own coverage threshold.

- **Did the Exceed switch recur?** [Eight 143 opponents](research/rival-swap-replication.md) yielded seven usable approaches from 18 screens. Scores moved but no command flipped. Eight-kart coverage fell short at one usable approach.

- **Did Exceed change the next actions?** [Flipping one Exceed command](research/rival-exceed-fork.md) reversed the acceleration choice three decisions later on both backgrounds. Exceed on gained 2.873 m over 96 decisions in this single approach. Neither choice produced focal contact.

- **Which input changed the command?** [Swapping the selected rival alone](research/rival-late-attribution.md) flipped Exceed both ways at the first late divergence. No acceleration choice followed the swap across 16 approaches.

- **New opponents and roads:** [36 fixed starts](research/rival-fresh-approaches.md) yielded 17 slower rivals and 16 usable pre-contact comparisons. None changed focal commands during the lift; one changed later, starting with Exceed at offset 46.

- **Which feedback channel helped?** [Replaying steering or the other four heads separately](research/rival-feedback-heads.md) lost mean progress in both rival conditions, including after removing eight-kart slot 1. Close replay tuning on this panel.

- **Does restoring commands help?** [Seven replayed commands after a coast](research/rival-coast-feedback.md) lost 2.79 m on Normal and gained 0.32 m on Lift versus immediate control. Excluding one eight-kart start reversed the Lift gain.

- **Is one step enough?** [One neutral decision](research/rival-single-coast.md) left Lift target contacts at 8/13 and increased Normal contacts from 3/13 to 6/13. Progress fell in all six grid–condition means.

- **Who made contact?** [Tick-level partner records](research/rival-contact-pairs.md) show one delayed first impact with the same selected rival, one with the same third kart and one with a different kart. Two sustained contacts explain 40 of 42 impact ticks on eight-kart slot 1.

- **Did the benefit last?** [Through 96 decisions](research/rival-coast-horizon.md), all three early Lift avoidances became contacts. Both arms hit on 9/13 approaches; Coast lost 10.58 m on average.

- **Does coasting help?** [Four decisions of coasting](research/rival-coast-control.md) reduced contact-positive approaches from 8/13 to 5/13 when the rival lifted but increased them from 1/13 to 2/13 on normal runs. Mean progress fell in both conditions.

- **Can amplification change acceleration?** [Scaling rival scores](research/rival-residual-scale.md) kept Forward on all 13 paired approaches. At 8×, other commands changed on 137/184 normal offsets for the full adapter and 48/184 for measurements alone.

- **Does turning the other way protect finishes?** [Left versus Right at first contact](research/contact-direction-control.md) spared the three clean starts lost by Right but lost five others. Left converted one of the three original failures; Right converted all three. Neither fixed turn is a safe default.
- **Why did acceleration stay unchanged?** [The frozen solo actor](research/rival-margin-source.md) supplied more than half the acceleration margin at 184/184 pre-impact offsets, with Forward always selected. The full adapter did change the solo steering choice at 15 offsets.
- **Scores moved, actions did not.** [Swapping rival measurements](research/rival-lift-logits.md) changed all five action heads in all 13 approaches, but no greedy choice changed across 184 pre-impact offsets. The acceleration margin was much larger than the score change.
- **Steer toward more room?** [Choosing Right by first-contact clearance](research/first-contact-abstention.md) kept 46/48 clean finishes and 2/3 recoveries. This was better than waiting on recoveries, but still lost two clean starts.
- **Does the driver respond when a rival coasts?** [Changing the rival's throttle](research/grid-rival-lift.md) produced no pre-impact command changes on 13 eligible approaches. The three later changes also occurred with rival measurements hidden.
- **Does waiting protect previous finishes?** [Two consecutive wall flags](research/steering-abstention.md) retained 46/48 clean starts but missed all three `village_R14` recoveries. Brief contact alone cannot tell us when to abstain.
- **Can the driver use rival geometry?** In five-kart races [full visibility versus a blank mask](research/grid-visibility.md) yielded six clean gains versus one. [Keeping presence but hiding measurements](research/grid-presence.md) yielded seven. These controls do not establish deliberate passing.
- **Does the Right rule preserve existing finishes?** [45 of 48 clean starts survived](research/steering-retention.md). All three `village_R14` conversions reproduced, but each seed lost a different clean finish. The default driver is unchanged.
- **Unseen-road review:** the [unsigned evidence worksheet](research/exposure-inventory.md#unsigned-evidence-worksheet) reproduces the 95 recorded exposure IDs. All four independent checks remain open. No sealed directions were evaluated.
- **Gaining places without kart contact:** [164 focal/rival comparisons](research/grid-position-change.md) showed more clean gains for Set in five-kart races but fewer in three- and eight-kart races. Field contacts were higher at all three sizes.
- **Three rescue-free finishes on `village_R14`:** [Right for 256 ms at first wall contact](research/wall-steering.md) worked for all three Students, but not on the other 17 directions. One winner lost short-term progress; another had no complete comparison window.
- **Should the driver back up after a wall hit?** [First-contact Back](research/wall-counterfactual.md) lost 21.02 m on average over 44 comparable windows. [Selecting by predicted gain](research/wall-advantage.md) gained 0.30 m over Live, but only one seed improved and neither action produced a finish on any of the 54 starts.
- **Did the driver predict trouble?** [A learned warning](research/rescue-warning.md) converted both China targets but fired thousands of decisions early and on all nine clean controls. [Swapping the clocks](research/warning-clock-swap.md) produced five other assignments with the same two rescue-free finishes.
- **How precise must the intervention be?** [Shifting Back by 256 ms](research/assisted-timing.md) preserved both rescue-free demonstrations when early but only `china_R01` when late. The late `china_R09` run still finished, with assistance.
- **Two new rescue-free demonstrations:** [briefly applying Back](research/assisted-conversion.md) converted assisted finishes on `china_R01` and `china_R09`, but three other starts ended in falls. The timing used a future rescue from the control race, not a live detector.
- **Do stable commands win more races?** [Deep Sets across three grid sizes](research/set-grid-transfer.md) changed no commands under either reversal over 52,213 decisions. Compared with Flat it placed higher five times, lower nine times and tied twice. Both focal drivers finished 16/16 without rescue.
- **Who adds coverage as a third teacher?** [Adding one more driver](research/third-teacher-value.md) to an Eight and a Sixteen added 2.22 directions on average for PPO versus 1.33 for Student on 39 development directions. This is a demonstration pool, not one driver.
- **Fewer rescues or shorter races?** [Counting only shared race time](research/ray-common-clock.md) reversed the result: Ray used 24 rescues versus 20 for Live. The apparent ten-event saving came from unequal time after one driver stopped.
- **Does the ray rule transfer?** [Across 60 paired starts](research/ray-retention.md), it added four rescue-free finishes but lost three, all on seed 153. Every pair with fewer Ray rescues also ended in an earlier Ray DNF. Keep the unmodified driver as the default.
- **Braking without a distance schedule:** [a live center-ray trigger](research/live-approach.md) retained the one unassisted local clearance on Eight 151, but two students triggered at just 17.285 m. No driver finished the race.
- **How sensitive is the approach?** [Moving the same Back pulse](research/ice-approach-timing.md) from 140 m to 130 m preserved Eight 151's on-time clearance. At 150 m it crossed too late on the common clock. No other driver cleared on time without rescue, and none finished.
- **Changing acceleration before the stall:** [one of 27 interventions](research/ice-approach.md) cleared the Ice reverse bottleneck on time without rescue. The same driver cleared later with a different input. Both eventually fell; no driver finished.
- **Can the kart back out?** [Three short reverse maneuvers](research/ice-stall-escape.md) produced no unassisted escapes in 27 attempts on Ice I01 reverse. One kart later advanced 1,394 m, but only after an automatic rescue.
- **A later bottleneck:** [all nine Ice reverse drivers stalled in section 3](research/ice-section-stall.md), including the three that first stalled earlier. Three overlapping six-driver groups met the location and heading criteria without rescue. This retrospective match does not establish a cause.
- **Where failures begin:** [four of 18 all-DNF roads](research/shared-dnf-clusters.md) had cross-family endpoint clusters. On Ice I01 reverse all nine stopped near 194 m, but [the first sustained stalls](research/ice-stall-trace.md) split between 44 m and 192 m. No balanced six-driver group shared a first stall.
- **Where all nine drivers struggle:** [the full coverage comparison](research/coverage-complement.md) found 23/59 directions without a rescue-free finish. Five had only assisted finishes and 18 had no finish at all. The 36 directions covered by at least one driver are not the coverage of a single policy.
- **All 59 development directions:** [three frozen students](research/student-development-coverage.md) finished 66/177 starts without rescue. All three succeeded on 16 directions; none succeeded strictly on 33. These are exposed development roads, not the sealed reserve.
- **How much does the road mix matter?** [Nine frozen drivers on two panels](research/panel-shift.md) showed lower strict totals on the second panel in all three families. Removing fold 1 reversed both PPO comparisons, while Student still fell from 11/24 to 6/24.
- **A second development panel:** [the same frozen students](research/wall-response-replication.md) finished without rescue in 6/30 starts versus 17/30 on the first panel. Five of the six finishes came from two directions. No seed passed either wall-response test. Neither panel was a sealed evaluation.
- **What the wall flag contributes:** [hiding only `wall_contact`](research/wall-flag-ablation.md) changed commands in 22 of 28 eligible starts. Two rescue-free finishes became `noProgress`: one after a drift change and one after an acceleration change. Only one of three seeds passed both the finish and rescue criteria.
- **After wall contact on development roads:** [immediate student control](research/transfer-wall-response.md) gave 14/27 rescue-free finishes versus 12/27 after holding the previous command for 256 ms. Two seeds benefited and one tied. Neither arm used a teacher.
- **One changed command:** [returning to nearest-first immediately](research/peer-first-action.md) reproduced the focal impact count in 12/12 windows, but only 10/12 matched the progress class of sustained reversal. Two matches were no-ops. Both exceptions became ties against the original driver.
- **Driving after kart contact:** [executing both peer orders](research/peer-order-driving.md) produced 375 different commands over 1,152 decisions. Nearest-first gained ground in four windows, lost ground in two and tied six. One extra impact tick in order 3 kept it from passing both orders.
- **Generalist memory:** [adding a snapshot from 128 ms earlier](research/short-road-history.md) tied duplicated current inputs at 16/30 strict development finishes, below the 82-input baseline at 17/30. No seed beat both controls.
- **Peer order over time:** [reversing peer rows for 96 decisions](research/peer-order-window.md) changed 40 of 1,152 commands across 10 of 12 matched windows, despite identical first commands. Only the original commands were executed, so race outcomes were not compared.
- **Generalist training:** [weighting roads by past imitation loss](research/adaptive-road-loss.md) raised strict source finishes from 14/18 to 15/18 but reduced strict development finishes from 17/30 to 15/30. Two seeds lost `mine_R02`.
- **After kart contact:** [reversing peer rows](research/peer-order-audit.md) left the first greedy command unchanged in 12/12 matched states. Four starts had no qualifying hit. This does not establish a tactical benefit.
- **When warning earlier helps:** [adjusting the warning odds](research/wall-prior-control.md) gave four timely alarms, one early alarm and 13 misses. Assisted strict finishes rose to 15/18 versus 14/18 unassisted. All three `village_R03` alarms were timely, but only the same single student finished.
- **Live wall warnings:** [all 18 first alarms](research/live-wall-trigger.md) came too early for the 512 ms horizon. Predictive assistance gained one rescue-free finish on `village_R03` but lost two on `village_R04`. The student-only baseline finished strictly in 14/18 starts versus 13/18 with assistance.
- **Before the first wall flag:** [one of 45 bounded handoffs](research/pre-wall-handoffs.md) led to a rescue-free finish. The student resumed before the flag and drove the remaining 4,016 decisions. No timing worked for two seeds, and the trigger depended on a recorded future event.
- **Does one teacher command help?** [Replaying 18 student histories](research/teacher-action-forks.md) found one avoided rescue after a wall-flagged disagreement and no new finishes. That student finished 1.984 s faster despite advancing less in the first 3.072 s. The original rescue was 92.8 s after the cut.
- **Learning from student visits:** [teachers proposed different commands on 34.69% of retained states](research/student-state-labels.md). After [one round of training on student visits](research/student-state-rehearsal.md), strict development finishes were 13/30 versus 14/30 for ordinary rehearsal and 17/30 for the unchanged parent.
- **Should gates share an encoder?** [Two ways to allocate 220 extra parameters](research/shared-gate-encoder.md) reached 13/30 strict development finishes with shared weights and 14/30 with separate weights. The original model scored 17/30. Only seed 283 improved against Separate, not against Original.
- **Keeping all 82 inputs:** [adding eight relative gate directions or eight duplicate values](research/gate-appendix.md) gave the same 14/30 rescue-free development finishes in both 90-input models. The original 82-input model scored 17/30. No seed passed the paired test.
- **Reading the next turn:** [expressing each gate direction relative to the previous one](research/gate-turns.md) raised strict training finishes from 14/18 to 15/18 but reduced development finishes without rescue from 17/30 to 14/30. No seed passed both checks.
- **Keeping every original draw:** [adding 60 examples from four more roads](research/expanded-dose.md) instead of 60 more from the original six raised strict development finishes from 13/30 to 15/30, but rescue events rose from 10 to 18. Only seed 283 gained coverage while preserving every original strict finish.
- **More practice roads, less transfer:** [four new demonstration roads](research/expanded-teachers.md) supplied 19,871 examples. With the same total training draws, [ten-road students](research/expanded-student.md) improved from 3/12 to 8/12 strict finishes on the additions but fell from 17/30 to 12/30 on development roads. All three seeds lost coverage there.
- **Training after kart contact:** [six PPO fits on eight shared races](research/contact-rehearsal.md) were tested on 12 later impacts in two different traffic orders. Only one seed–order combination beat both controls, and one of its gains over the parent was just 1.71 mm. No seed passed both orders.
- **Longer team training:** [all six fits reached rank events on both grids](research/balanced-rank-exposure.md). Adding the points bonus reduced learner scores from 190 to 180 and raised field contact ticks from 2,055 to 2,348. None of the four opponent–grid comparisons passed.
- **Team rewards against other opponents:** [24 paired-panel races](research/team-reward-transfer.md) produced 96 rescue-free finishes. Only one of four rival–grid combinations passed. All three individual score gains came with more field contact ticks.
- **Paying for team points:** [six paired PPO fits](research/team-reward-pilot.md) reached two rank events each. Team scores changed from 44 to 42 on one grid and 38 to 44 on the other. Contacts increased on both, despite 48 rescue-free starts.
- **Which roads count as exposed?** [The checked records cover 95 direction IDs](research/exposure-inventory.md), including eight training roads for Eight 143. This is an inventory for review, not clearance to use the reserve.
- **After impact, does seeing peers help?** [Masking peers on the same 12 live impacts](research/contact-peer-control.md) changed commands in every pair. Distance split four gains, four losses, four ties; no pair changed its focal impact count.
- **Do new neighbours change the result?** [Two new eight-driver orders](research/impact-orders.md) supplied 12 eligible impacts. Immediate feedback gained distance in 5/7 cases in one order but registered four extra impacts. In the other it gained distance in 2/5 cases.
- **Keep every real label:** [reflection consistency](research/reflection-consistency.md) retained all strict source wins. Development stayed at 17/30 with two gains and two losses. Only one of three seeds passed.
- **Practising recovery:** [12 verified teacher responses](research/held-teachers.md) supplied 1,152 labels. In [108 student races](research/recovery-rehearsal.md), strict finishes rose from 19 to 20 on 23 matched holds but fell from 15/18 to 13/18 on clean starts. No seed passed both requirements.
- **Training on reflected examples:** [mirroring half the demonstrations](research/mirror-imitation.md) kept strict source coverage at 14/18 but reduced development coverage from 17/30 to 15/30. This is training-time augmentation, not averaging two predictions at inference.
- **Does reporting the teammate gap help?** [Twelve shared-gauge 2v2 races](research/team-gap-control.md) gave 48 rescue-free finishes. The explicit gap gained two team points on one grid but lost six on the other, despite fewer field contacts on both.
- **Does the anchor protect transfer?** [The missing adaptation-only control](research/adapt-transfer.md) finished strictly in 18/30 development runs versus 17/30 for the parent and 13/30 with anchoring. Neither adaptation preserved every parent success.
- **After a hit in a live race:** [three of eight starts](research/live-impact-entry.md) supplied eligible later impacts. Immediate control beat a 256 ms hold on distance once, tied twice and registered two more impacts. The [closest faster pursuer](research/lead-defence.md) produced no qualifying defensive approach in 32 starts.
- **The training gain did not transfer:** [testing the same three anchored students on ten other directions](research/anchor-transfer.md) reduced strict finishes from 17/30 to 13/30. One new success came with five losses. The models had not trained on these directions, but the research team had already evaluated them.
- **Preserving previous skills:** [anchoring adaptation to a frozen parent](research/retention-anchor.md) raised strict finishes from 14/18 to 16/18 on six training roads. Seeds 281 and 283 each finished all six; seed 282 lost a strict finish and still failed the target.
- **Holding a lead:** [the Home Expert closed in on 17/32 starts](research/lead-defence.md). Visible and Masked commands differed in 29/51 pairs, but neither held a lead. The training opponent produced no qualifying approaches.
- **Later kart contact:** [four of eight grids triggered](research/mid-race-contact.md). Live control advanced farther than the fixed tape in 3/4 and reduced impacts in all four. Explicit peer information split 2–2. All four hits were within the same 289–310 m stretch.
- **After first kart contact:** [live feedback advanced farther on 2/8 grids](research/pack-contact-feedback.md) over the next 3.072 s. Impacts dropped from 507 to 368, mostly on one grid. All contacts that triggered this test were in the opening 1.088 s.
- **One new finish, one lost road:** [projecting conflicting gradients](research/conflict-projection.md) let one of three students finish `village_R03` without rescue in 121.712 s. It lost `desert_R02`. Strict coverage stayed at 14/18 across six training roads; no seed passed the full test.
- **Eight different AI drivers:** [16 shared races on Village Highway](research/pack-mixed-grid.md) produced 128 rescue-free finishes. The adapter chose different actions with peer information on every grid but won 4/8 races in each mode. Its impact count rose from 344 to 473.
- **Forward motion is not recovery:** [all 24 model–road pairs](research/recovery-settling.md) sustained forward progress at both hold durations, but only 12/24 finished without rescue at each duration. The longer hold delayed confirmation in five pairs; the other 19 tied at the first measurable window (512 ms).
- **Watch eight AI drivers on Village Highway:** [record and watch a local 3D replay](research/pack-replay.md) from a single shared race. All eight finished without rescue in 102.528–106.992 s, with 261 pair-contact ticks and 67 draft bursts. Switch cars and inspect their inputs.
- **Time cost of longer input holds:** [11 of 24 matched cases](research/recovery-time-cost.md) finished strictly at both durations. The median race took 0.432 s longer at 512 ms than at 256 ms. This does not measure the time to regain control.

- **Longer input holds:** [doubling the hold from 256 to 512 ms](research/feedback-duration.md) reduced on-time strict live finishes from 8/24 to 4/24 on matched cases. Both durations reached 12/24 eventually, but not on identical roads. Only two of three seeds passed the longer-hold gate.
- **Following on different approaches:** [six histories excluded from R35](research/absolute-following.md) gave identical following outcomes with and without peer inputs. After the rival intervention both scored 0/9 in slot 0 and 2/9 in slot 1. The earlier relative advantage did not repeat.
- **Feedback replicated:** [both remaining students](research/feedback-replication.md) finished 3/9 changed holds without rescue by the original deadline versus 0/9 for frozen commands. Each reached 5/9 eventually. Three frozen tapes ended before termination. These are the same ten development directions, not a sealed test.
- **When the rival slowed:** [Visible lost one fewer qualifying follow per slot](research/following-response.md) than Masked, but both ended at 3/9 in each slot. The relative gate passed because Visible started lower, not because it followed more after the intervention.
- **Feedback beyond training:** [holding the last command for 256 ms](research/transfer-feedback.md) changed inputs on six of ten development directions. Live feedback finished 2/6 without rescue by the original deadline versus 0/6 on frozen commands. Both gains came from one fold. Three holds changed nothing and one start ended too early.
- **Matching recovery examples by progress:** [keeping the same 500 m bands](research/progress-matched-suffix.md) restored 3,669 missing early draws for seed 282. Both arms still scored 0/3 strict on `village_R03`; other-road coverage was 15/15 versus 14/15.
- **Following across rivals:** [the same weights with and without peer inputs](research/transfer-following.md) qualified in 48/180 and 46/180 windows. Only four pairs differed. Two of six rival/slot cells passed the following test; none passed the clean-pass test. This is not evidence of cooperation.
- **Missing early examples:** [replaying the exact training draws](research/suffix-coverage.md) found no target examples below 2,000 m for the 282 suffix arm, versus 3,669 for ordinary rehearsal. Equal sample counts did not mean equal coverage.
- **Contact and low progress:** [replaying 180 matched approaches](research/transfer-motion-timing.md) showed no new contact in 93 of 116 Visible and 93 of 118 Masked interrupted branches. Timing does not establish cause.
- **Driving after recovery imitation:** [replacing the ordinary target examples with other students’ recovery suffixes](research/suffix-imitation.md) produced one assisted target finish. Strict target finishes stayed at 0/3 in both arms, while the other five roads fell from 15/15 to 13/15. No teacher took over during evaluation.
- **Teacher takeover:** [Sixteen 151 finished 3/12 student-driven prefixes](research/student-recovery-coverage.md) without rescue, yielding 7,642 verified suffix examples. The three students still finished 0/3 on their own.
- **Who slowed first?** [Among 180 transfer pairs](research/transfer-interruptions.md), the rival first crossed the low-progress threshold in 69/116 Visible and 70/118 Masked interruptions. The first flag does not identify who caused the slowdown.
- **Holding a lead across rivals:** [replaying 180 pairs](research/transfer-lead.md) recovered nine held leads with peer inputs and eight without. Six in each mode included a motion interruption. Only one versus zero remained uninterrupted and contact-free. No rival/slot cell passed the original gate.
- **Partial auxiliary gradients:** [quarter-weight training](research/auxiliary-weight.md) lowered target KL in every pair, but neither arm finished `village_R03` (0/3 each). Both scored 14/15 strict on the other five roads, with a gain on `forest_R05` and a loss on `forest_R02` in different seeds.
- **Fixed target exposure:** [removing the other five roads’ gradients](research/matched-target-dose.md) improved imitation on `village_R03` in all three pairs. Strict target finishes rose from 0/3 to 1/3, but the other roads went from 14/15 to 1/15. These are fresh fits, not forgetting after fine-tuning.
- **Across three transfer rivals:** [Visible recorded 63 contact ticks versus 65 for Masked](research/peer-contact-tail.md) across 180 pairs. The small difference survived all 60 single-prefix omissions, but five of six unequal pairs came from one seed. No rival/slot cell passed the clean-pass gate. The original archive did not log held lead separately.
- **Beyond the training roads:** [the six frozen students](research/width-transfer.md) finished 18/30 development starts at each width. Without rescues the counts were 17/30 at 256 and 16/30 at 512. Only one pair improved without a loss. These ten directions are not a sealed test.
- **Before a Desert reset:** [all 12 steering interventions](research/desert-approach.md) changed the trajectory, but none cleared 2,850 m before a rescue. A later reset did not necessarily mean more progress.
- **Single-road imitation:** [two of three specialists](research/target-only-fit.md) finished `village_R03` without rescue versus none of three mixed students. The specialists saw six times as many target draws. This is a training road, not transfer.
- **Opponent visibility:** [the same 69 training-rival pairs](research/pass-spacing.md) yielded five clean passes with peer inputs and three without. Both crossed 39 times. Visible had fewer contact ticks but more branches with a contact.
- **Does more capacity help?** [Widening the state student from 256 to 512](research/source-width.md) lowered imitation loss in every pair. Strict finishes rose from 14/18 to 15/18 on six training roads. Neither width finished `village_R03`; only one pair passed the gate.
- **After a rescue:** [all 12 steering interventions](research/desert-reentry.md) brought the next rescue forward by 1–69 physics ticks. None got beyond 2,850 m. This is an external control, not learned recovery.
- **Passing distance:** [all seven approaches held a lead](research/pass-slot-diagnosis.md). Four missed only the 8 m physical crossing requirement. The original result remains three clean passes, all from one slot.
- **Opening versus later commands:** [substituting only the opening 32 decisions](research/button-window.md) retained the 122.832 s source finish for both buttons. Starting either swap at decision 32 instead gave `noProgress`.
- **Which roads count as new?** The [Eight 143 archive](research/scratch-lineage.md) accounts for eight training roads and 5,242,880 learner decisions. The separate review of 114 reserved directions is still open; no sealed result is reported.
- **Unassisted passing:** the [same driver from start to finish](research/same-base-opponent.md) made three clean passes in seven qualifying approaches from 16 starts. All three came from one starting slot. This driver does not observe opponents.
- **Live button swaps:** [replacing only booster or only exceed](research/button-swap.md) cost the donor its `village_R03` finish in both cases. The other five sources remained rescue-free. These are paired controls, not one six-road driver.
- **Desert resets:** [all 18 rescues](research/desert-resets.md) in six matched `desert_R01` runs followed reset-surface requests. The common terminal distance was the return point, not a measured fall location.
- **Teacher decisions:** [two frozen policies](research/teacher-disagreement.md) disagreed on 89.24% of complete commands but only 33.46% of steering decisions on 30,332 common states. This does not say which policy drove better.
- **Adding a sixth demonstration road:** [none of three students](research/gap-student.md) finished `village_R03` after training on its new example. Both arms finished 15/24 standard starts, but zero-rescue finishes fell from 15 to 14 because one student needed help on `forest_R05`.
- **Imitation versus driving:** [mean KL fell from 0.21458 to 0.07456](research/gap-fit.md), yet extended students still disagreed with the teacher on 7,634 of 11,517 full commands. These are three comparisons on one trajectory, not independent roads.
- **Source coverage:** [six more teachers](research/teacher-gaps.md) supplied one strict `village_R03` demonstration in 18 starts. The bank now spans six of eight training roads. The [paired student test](research/gap-student.md) checks each old road separately.
- **Camera retention:** [all four fine-tunes](research/camera-preservation.md) changed a clean command at decision 6 or 11, before the scheduled intervention at 216. The first difference alone does not explain the failure.
- **Steering agreement:** [the ranking reversed with the reference](research/source-agreement.md). Single students missed 4.22% vs 15.60% of Eight 141 steering choices. On the full bank, multi students missed 14.12% vs 21.15% for single, without improving autonomous development coverage.
- **State distillation:** [single- and multi-teacher students](research/source-distill.md) each finished 15/30 development starts without a rescue. The best student tied the best teacher at 6/10. On the eight source roads the strict counts were 14/24 versus 12/24.
- **Clean rehearsal:** [replacing half the recovery examples with ordinary Expert driving](research/camera-retention.md) did not preserve the clean M1 finish. Both recipes finished 0/2 clean starts. Four of ten steering windows were no-ops; no side was effective for all five policies.
- **Camera recovery:** the [state Expert](research/camera-recovery.md) recovered in all three effective training windows without a rescue. Both [camera-only fine-tunes](research/camera-recovery-pilot.md) lost M1’s clean finish and failed all three effective student interventions at a different offset. Keep M1.
- **Teacher coverage:** [14 replayed demonstrations](research/verified-teachers.md) provided 75,154 decisions on five of the eight training roads. Two teachers each already covered those same five.
- **Same driver, same road:** [zero-rescue finishes on all three karts](research/kart-consistency.md) rose from 6/45 to 8/45 seed–direction pairs. Both held-out karts stayed at 9/45, and no single actor covered more than 3/15 directions on all three.
- **Mixed-kart training:** [adding kart 354](research/kart-diversity.md) raised standard finishes on two held-out karts from 30/90 to 32/90, but zero-rescue finishes fell from 26/90 to 25/90. Only seed 242 passed.
- **Passing milestones:** on [14 fresh training-rival approaches](research/pass-milestones.md), the same 12/42 pairs reached crossing range in both modes. Visible held a lead in 2/42 vs 3/42 masked and passed cleanly in 0/42 vs 1/42.
- **Kart transfer:** [higher-cost drivers on China R04 reverse](research/strict-stability.md) finished 9/9 without rescues. On each new kart, two of three control drivers also finished. None of the three selected roads retained a repeated paired effect on both new karts.
- **Passing screen:** [projecting a lead from closing speed](research/pass-gap.md) missed all four training histories with clean adapter passes. Keep the full opportunity grid rather than selecting by this prediction.
- **Repeatability:** [higher rescue costs](research/strict-retention.md) increased the all-three-seed strict finish set from 17 to 21 directions, but shrank the union from 33 to 29. Only `china_R04_rvs` improved in every pair.
- **Who lost progress?** In [65 interrupted training-rival branches](research/pass-interruptions.md), the focal driver crossed the low-progress threshold first 40 times and the rival 25 times. Neither recorded a rescue. Even with uninterrupted motion in both modes, 30/34 pairs failed to convert in either mode.
- **Reset causes:** [all five `fell` outcomes in the eight-run China R09 pilot](research/reset-cause.md) came from the third rescue. The three finishers also used rescues. The outcome alone does not identify a physical fall.
- **Rescue-cost ablation:** [raising the cost from 2.5 to 10 metres](research/rescue-incentive.md) lowered zero-rescue coverage from 76/177 to 73/177. None of six assisted finishes became rescue-free. Keep the original charge.
- **After a wall hit and eight forced steering proposals:** [live feedback](research/contact-branches.md) finished 10/31 by the original deadline vs 0/31 fixed, and 23/31 eventually without a rescue. Two fixed runs exhausted their tapes.
- **Non-training rivals:** [same-base passes](research/same-base-transfer.md) were 1/180 visible vs 0/180 masked across 60 approaches. None of six rival/slot cells met both the conversion and contact criteria.
- **Training rival:** when [Eight 142 drove its own approaches](research/same-base-passes.md), visible made 5/69 clean passes vs 3/69 masked. Two additional passes came from distinct prefixes among 23 histories.
- **Driver handoff:** [Eight 142 without an adapter](research/handoff-control.md) also made 0/22 clean passes. Its own route progress fell below the threshold in 20 windows. Neither the rival nor automatic rescues triggered those interruptions.
- **Peer visibility:** on the [same 22 training opportunities](research/peer-substitution.md), three visible adapters and their masked versions both made 0/66 clean passes. Visible accumulated 107 contact ticks vs 73 masked.
- **Passing opportunities:** [pre-cut geometry](research/pass-geometry.md) identified 22 training histories. Expert passed cleanly in 5/12 and 4/10 across the two slots; matched yields were 0/22. The Expert has no peer input, so this calibrates opportunities, not tactical learning.
- **Changing-delay recovery:** [all 77 successful live interventions](research/recovery-rescues.md) reproduced without automatic section rescues. That is 72/72 after finishing donors but only 5/18 after failed donors. These are R17 replays, not new trials.
- **Training controls:** [a higher rescue cost](research/rescue-signal.md) changed the PPO update, not yet a demonstrated coverage gain. [Natural clean passes](research/pass-demonstrations.md) reproduced in two slot 0 races but none in slot 1. The solo driver had no peer input.
- **Eight vs sixteen training roads:** [the result depends on how finishes are counted](research/rescue-coverage.md). Standard finishes rose from 68/177 to 74/177, but zero-rescue finishes went from 64/177 to 62/177. Only one of three seeds improved under the stricter rule.
- **Passing feasibility:** [twelve steering interventions](research/pass-feasibility.md) enabled a clean pass from just one of eight training setups. Four successful pulses shared that one prefix; no fixed pulse worked in both starting slots.
- **Rescue audit:** the [292.112 s China R09 finish](research/rescue-free.md) used one automatic section rescue. On four difficult directions, zero-rescue finishes were 0/24 greedy and 4/192 sampled, versus 1/24 and 7/192 with standard assists.
- **Controls:** [brief vote handoffs](research/vote-trace.md) changed finish status on one of three roads, losing a finish. [Training-only passing calibration](research/calibrate-passes.md) found no clean conversions for the original driver, Expert or yielding control.
- **Opening sensitivity:** [swapping one command on China R09](research/exposure-drift.md) cost the shorter run its finish. The reverse swap did not rescue the longer-trained driver.
- **Passing positive control:** a [frozen solo Expert](research/pass-positive-control.md) converted 1/11 closing windows vs 0/11 for the original driver. Only one of three rivals yielded a clean pass.
- **R17 controls:** [live feedback](research/recovery-transfer.md) finished 72/72 effective overrides from finishing donors across three timings (42 by the donor deadline) vs 0/72 fixed, but only 5/18 after failed donors. [Wheel contact](research/ground-loss.md) did not identify a physical fall cause. [Doubling training](research/equal-exposure.md) reduced Sixteen coverage from 74/177 to 65/177. [Closing-gap training](research/challenge-training.md) improved visible wins from 1/18 to 5/18, but identical opportunities still yielded 0/33 clean passes.
- **Drop warning:** [replaying all 192 hard-road samples](research/fall-warning.md) found an early center-ray warning in 15/108 falls. Every successful run also alerted at some point. The rule is not a validated avoidance trigger.
- **Ensemble:** [three independent Eight actors](research/scratch-screen.md#independent-model-averaging) finished 25/59 when averaged, below the 28/59 individual reference.
- **Follow-ups:** [changing delay](research/scratch-recovery.md) yielded 43/54 finishes with or without continuous compensation. Holding observations briefly at either of two times rescued the same two starts. With [solo-pace matched rivals](research/pace-grid.md), peer masking changed 5,136 proposals but all three modes made 0/33 clean passes on matched prefixes. [Eight vs sixteen from scratch](research/source-scale.md#fixed-budget-results) improved from 68/177 to 74/177 at fixed worker layout. Sixteen finished one code 5 direction but still none at code 6.
- **Matched scratch replication:** [eight-road training beat single-road training on all three seed pairs](research/scratch-screen.md#matched-results), 75/177 vs 23/177 on the same 59 directions. These are model-held-out roads, not a fresh blind panel. [Scratch under lag](research/lag-rollout.md#post-hoc-independent-scratch-driver) still failed R12 every time.
- **R13:** [parent-free drivers](research/scratch-screen.md), [PPO rollouts under changing lag](research/lag-rollout.md) and [unrelated 1v1 opponents](research/independent-duels.md). The eight-road scratch driver finished 21/59 vs 6/59 on model-held-out directions. Training seeds differ. All duel arms won 12/12 against these slower opponents. Training under lag tied ordinary PPO at 27/40; post-contact feedback mattered in three paired runs.
- **Contact costs:** [144 paired duels](research/contact-duels.md) produced fewer contacts and one extra visible win, but the same-state test still found 1/15 clean passes with or without peer information. A [learned action lead](research/learned-delay.md#learning-the-correction-itself) did not beat echo forecasting.
- **New controls:** [GRU delay inference](research/learned-delay.md) tied both controls at 15/20 across switching panels. [One steering edit](research/first-action.md) rescued three of 50 starts; [local passage](research/section-transfer.md) did not guarantee completion. [No fresh catalog-admitted development roads remain](research/freshness-review.md). The independent reserve gate remains closed.
- **Reflected inference:** [17/59 and 19/59](research/mirror-probe.md) versus 14/59 for each original policy on **already exposed** roads. Fixed-delay completions rose from 20/45 to 27/45. Both still failed every [reverse direction](research/direction-gap.md). A single changed [Gold steering decision](research/anchor-disagreement.md) rescued two failures under external supervision.
- **Response and racing:** [brief steering release](research/long-recovery.md) hurt more runs than it saved. [Correct teammate markers](research/partner-rotation.md) did not beat either wrong rotation. [Relative progress](research/relative-duels.md) lost one win and added 202 contact ticks versus own progress in visible 1v1.
- **New development panel:** [59 first drives per driver](research/fold-drive.md) yielded 14/59 for both, with four gains and four losses. [Successful-state KL rehearsal](research/anchor-study.md) tied plain PPO at 13/48 on the prior panel. Neither recipe advances.
- **Follow-up controls:** [59 development directions](research/fold-audit.md) passed metadata screening only. [Village R05](research/donor-recovery.md) recovered locally in 9/9 effective interventions but finished only 3/9. [Braking](research/approach-probe.md) lost every previous local crossing on Village R13. [Identical passing opportunities](research/pass-forks.md) produced one clean pass in twenty under each peer condition.
- **Paired PPO updates:** [lower LR](research/road-updates.md) finished 6/16 and 3/16 versus 6/16 and 1/16 for controls. It finished Village R05 once, not consistently. Neither change passed both seeds.
- **Generalist:** [voting](research/road-vote.md) lost both parent finishes. Even [perfect whole-race selection](research/road-portfolio.md) covers only six of eleven layouts. [Home pace](research/selection-audit.md) did not identify the strongest driver. [Shared stopping points](research/road-clusters.md) did not imply [shared first stalls](research/stall-trace.md).
- **Duels:** [matched 1v1 training](research/matched-duels.md) yielded 18/24 wins with peer information vs 17/24 in each control, with higher contact counts. Do not promote this recipe.

**[Start with the model guide](models.md)** · There is no universal checkpoint yet.
Choose a task, check which inputs a driver sees, then follow the evidence.

**[Look up a track or kart ID](names.md)** · Taiwan import names, Chinese, Korean and English display labels, reverse layouts and regional IDs.

| If you are here to… | Start with |
|---|---|
| Run a driver or inspect a record | [Models and downloads](research/records.md) · [First race](guide/first-race.md) |
| Compare state with images | [What the sensors see](models.md#would-one-image-based-driver-be-easier-to-generalise) · [First verified camera finish](research/camera-finish.md#independent-finish-verification) |
| Design a generalisation study | [Difficulty and folds](research/difficulty.md) · [Training costs](research/training-clock.md) · [Transfer](research/transfer.md) |
| Understand the project | [Roadmap](roadmap.md) · [RL learning map](learn/index.md) · [Round two](research/round-two.md) |

**[Can four edits beat the expert?](research/tape-tree.md)** On stock 1398 the
101.328 s driver supplied a starting tape. The [tree-search study](learn/mcts.md)
and a separate subset check led to a 101.280 s local replay, not a new driver.

## Does the driver use what it sees?

- **New layouts:** on [11 first visits within development themes](research/first-visits.md), the frozen generalist finished two. Among six continuations the best individual result was four. No candidate finished every road.
- **After contact:** with 64 ms delay still active, [live feedback finished 5/7 vs 0/7 for fixed playback](research/contact-response.md). Hiding only the wall signal did not remove the ability to recover.
- **Traffic:** truthful peer geometry and presence alone each won [4/8 races](research/racecraft-probe.md). [Correct teammate flags](research/partner-placebo.md) did not beat deliberately misplaced flags. No stable tactical advantage was demonstrated.

## Earlier controls

- [Catalogue admission](research/support-audit.md): 33 of 114 reserved directions explicitly admitted, 59 with blockers, 22 unresolved. No reserved driving trials. [Doubling the training roads](research/road-diversity.md#seed-51-longer-progress-no-extra-finish) did not improve coverage. [Three paired seeds](research/road-diversity.md#paired-replications-seeds-6163) confirmed 2/5 development finishes per model with either default or 75% official starts.
- [Variable latency](research/adaptive-delay.md): all 21 observed changes were identified, but re-identification alone did not improve completion.
- [Opponent visibility](research/traffic-transfer.md): extra slipstream bursts did not translate to more wins. [Teammate flags](research/team-transfer.md) changed decisions but hurt paired scores.

## Generalist experiments

- [All-road coverage](research/coverage-registry.md): 114 reserved speed entries, not 114 verified playable routes. No frozen driver has passed the 100% gate.
- [Single-car team boost](research/solo-boost.md): distinguish a solo blue meter from team charge and the personal-only AI board.
- [PPO scaling](research/ppo-scaling.md) measures closed-loop driving, separately from [imitation loss](research/capacity.md).
- [Queue-aware feedback explained](learn/delay.md) · [Which delays can a GRU identify?](research/vehicle-memory.md)
- [Peer ordering](research/set-opponents.md) and [central critic](research/team-mappo.md): changing the representation is not a guaranteed win.

## Three questions under test

- **New roads:** after [0/3 on the first scout](research/road-scout.md), the same frozen generalist finished [2/6 further layouts](research/novel-roads.md) on its first attempt. These are exploratory tests, not a sealed family benchmark.
- **Recovery:** [removing the fault](research/recovery-forks.md) rescued three matched histories. With [64 ms delay retained](research/delay-recovery.md), a queue-aware wrapper improved 6/15 finishes to 8/15. [Separate practice from penalties](research/robust-training.md).
- **Competition:** [peer-aware PPO](research/pack.md) changed decisions but did not consistently win more than its masked version. The [team experiment](research/team-learning.md) tests a different signal: the live gap to a teammate.

[Which runs can go on the AI board?](research/ai-board.md) · [Local browser helper](research/board-browser.md) · [Gameplay HUD](research/records.md#overlay-the-same-run-on-your-own-gameplay-capture)

**How much model is enough?** [One frozen policy on one through eight seats](research/grid-sweep.md) and [24 supervised capacity and optimizer fits](research/capacity.md) test different bottlenecks. [Team blue boost](research/team-learning.md#shared-blue-boost-separate-environment-and-new-pilot) changes the physics, not just the observation.

## Start here

**[Learn reinforcement learning by racing](learn/index.md)** · Choose a question,
try a small exercise and follow the evidence back to its limitations.
Start with [the first decision](learn/fundamentals.md), [why DAgger changes the
training data](learn/dagger.md), or [when a reward fails to teach](learn/rewards.md).

- **New to KartRider?** [Follow one right-hand bend](guide/first-race.md) from the first turn to the exit boost.
- **Watching a replay?** 雙噴 means two drift-exit bursts. 雙重加速 means two phases of a single nitro burn. [Compare HUD names in four languages](techniques.md#hud-names-by-locale) or [look up the inputs and evidence](techniques.md).
- **Running experiments?** [Install the Gymnasium adapter](https://github.com/daviddwlee84/kartsim-gym/blob/main/README.md#quick-start), then [compare the three observation modes](vision.md#choose-an-input).

Our question: can one driver recover on unfamiliar roads, then specialise faster than a driver trained for one track from scratch? [Read the proposed transfer experiment](research/transfer.md).

**[Did the camera driver learn to race?](research/camera-finish.md)** A fast finish can come from recognising every image in a demonstration. Compare a lookup table, a neural policy and a forced steering intervention before deciding what counts as progress.

## Three different objectives

| Objective | What counts as success | What it does not prove |
|---|---|---|
| 1. General driver | Finish unseen tracks, recover after perturbations, resume from varied starts | A record time |
| 2. Track specialist | Improve time at a fixed adaptation budget while retaining reliability | Transfer to other tracks |
| 3. Record search | Reproduce a faster input sequence under fixed rules | Ability to respond to a changed state |

These are objectives, not a mandatory progression. A single-track feedback policy is a specialist, not necessarily a TAS. A fast video alone cannot distinguish a feedback policy from input playback. General pretraining may reduce the cost of finding a viable line but can also bias a driver away from shortcuts. Report the cost of pretraining separately from adaptation and search.

## What we measured

- **[Reverse driving and kart changes](research/reverse-driving.md):** one paper-box kart gained more route distance tail first in a matched standing launch. A fixed input tape failed on two unfamiliar karts where the feedback policy finished. Neither result proves a faster reverse lap.

- **Record search:** 102.640 s to 101.968 s on `village_R01` in one hour of local search. The improved sequence replayed in JS. [Protocol](https://github.com/daviddwlee84/kartsim-gym/blob/main/README.md#rl-vs-search)
- **C1–C2, transfer:** three paired training seeds, 2,097,152 decisions each. Four-track fine-tuning finished 31/108 held-out races vs 15/108 for single-track fine-tuning. Twelve of the sixteen additional finishes came from `wkc_R04`. [Results](https://github.com/daviddwlee84/kartsim-gym/blob/main/README.md#multi-track-ppo)
- **C3–C5, scale and diagnosis:** one training seed, 10,240,000 decisions per arm. Eight-track fine-tuning finished 18/36 vs 13/36 on four tracks. All 18 came from two tracks. The eight-track final checkpoint ran 109.536 s at home vs the initial 102.640 s. [Design and limitations](https://github.com/daviddwlee84/kartsim-gym/blob/main/README.md#larger-studies-and-failure-diagnostics)

### C6.1–C6.3: can the driver correct a mistake?

Starting model: the eight-track `last.pt` above. [Probe and controls](https://github.com/daviddwlee84/kartsim-gym/blob/main/README.md#recovery-probe-research-only).

- On `village_R01`, force steering for 256 ms at five fractions of the clean run in both directions. Feedback finished **9/10**; open-loop continuation finished **1/10**. These are ten interventions on one reference, not independent training seeds.
- On the final lap, one jittered start of each kind per valid practice section, seed `91 + section`. Below, **clear** means reaching 100 m or finishing, and **finish** means reaching the end of the remaining route. Automatic simulator assistance is unchanged.

| Track | Standing clear | Standing finish | Flying clear | Flying finish |
|---|---:|---:|---:|---:|
| `village_R01` | 59/61 | 58/61 | 60/61 | 59/61 |
| `village_R01_rvs` | 57/62 | 49/62 | 57/62 | 52/62 |
| `village_R12` | 56/60 | 8/60 | 56/60 | 9/60 |

A single external section rescue 512 ms after first contact kept the home run finishable (112.176 s) but did not rescue either failed track. This was not a learned reset action. A practice start is not a literal in-race respawn.

### C6.4: hard-section pilot

**Split change:** `village_R01_rvs` is now an adaptation track. Do not count it as unseen for these descendants. Treat `village_R12` as development data after repeated inspection. Freeze fresh, layout-disjoint test tracks before claiming new transfer results.

```bash
just section-study --init runs/scale/eight/last.pt --out runs/section-pilot
```

Training seed 7; 32 updates of 4,096 decisions per arm. Both use `polish` with a 25% official-start probability, moving practice starts and weak-spot sampling disabled. Only the practice section differs. Evaluate the final checkpoints, not the best home times. For each section, 16 native slots per start type, process seed `42000 + section`, 12 s limit. Only the first episode in each slot counts. A wall flag on the clearance step counts as contact.

| Policy | Clear from sections 4–6 | Clear from section 7 | Reverse official end | Original home time |
|---|---:|---:|---:|---:|
| Initial | 0/96 | 32/32 | 332.2 m | 109.536 s |
| Random sections | 0/96 | 32/32 | 323.1 m | 109.904 s |
| Section 4 only for practice | 0/96 | 32/32 | 334.1 m | 114.896 s |

No arm finished the reverse official race. This small test did not show a benefit from oversampling the approach. Section 7 is a downstream sanity check, not evidence that the policy passed the obstacle.

### C6.5: geometry baseline, not a trained recovery policy

```bash
just recovery-assist --checkpoint runs/scale/eight/last.pt --out runs/assist.json
```

After identical policy inputs up to 512 ms after the first wall contact, steer toward a route gate with throttle for 64 decisions (2.048 s), then resume PPO. No manual reset. Compare peak progress gain within 12 s of intervention or until termination, whichever comes first. One deterministic pair per track, original eight-track checkpoint.

| Track | PPO alone | Gate assist | Result |
|---|---:|---:|---|
| `village_R01` | 832.0 m | 32.8 m | A finish became `stuck` |
| `village_R01_rvs` | 3.0 m | 3.0 m | Both `noProgress` |
| `village_R12` | 7.6 m | 1.1 m | Both `noProgress` |

Do not enable this intervention by default. First contact is a poor proxy for being stuck. This is a discrete bearing heuristic, not a test of Autoware or an MPC implementation.

### C6.5 follow-up: is a slower approach enough?

`just clearance-probe --checkpoint runs/scale/eight/last.pt` compares the original
eight-track policy against a slower ray-guided gate controller. Four standing
and four flying starts per section use the same initial observations in both
arms (`42000 + section`, native). Only the first episode counts. A pass requires
100 m within 375 decisions (12 s), not merely finishing a shorter segment.

Both controllers failed all 24 trials across sections 4–6. On the downstream
section 7 the policy passed 8/8 and the slow controller 0/8. **The slow controller
failed the positive control**, so this does not rule out a better braking strategy.
Before changing rewards, check the gate bearing against a known drivable path.

### V3/V6: matched student pilot

[Distilling a PPO teacher](research/distillation.md) compares one- and four-step
histories on the same three training races and one validation race. Only the
four-state student finished the undisturbed race (187.472 s vs 102.640 s for
the teacher). Neither RGB student finished. This single-track pilot separates
matching teacher actions from driving independently; it is not a transfer test.

### DAgger: whose trajectories should the teacher label?

[Matched data expansion](research/distillation.md#matched-data-expansion-dagger-vs-more-teacher-driving)
compares extra teacher-only demonstrations with progressively more student
control. Each arm receives 98,304 additional labels over three rounds on
`village_R01`. Across [three paired T4 studies](research/vision-followup.md#three-paired-t4-studies),
DAgger drove farther on all three clean starts (median 2,187 m vs 260 m),
but won only two of three left interventions and lost the only effective
right comparison. Neither arm finished. The initial student was shared within
each pair but differed across runs. See [camera recovery](research/vision-followup.md)
for the failure analysis, bounded teacher assistance and model comparisons.

### Recovery experiments

[Recovery studies](research/recovery-experiments.md) separate expert capability,
student observations, supervision and the training reward. A handoff is not an
autonomous finish, and progress over a short window is not a complete race.

## Next falsifiable tests

1. Before more PPO, verify a feasible line through the reverse bottleneck with a scripted or human reference. Compare road rays, gate direction and speed before impact, then train recovery on actual failure states. Keep automatic rescue, manual rescue and unassisted runs separate.
2. Compare scratch, single-track and general initialisations on fresh target layouts. Match target decisions, seed sets, reward schedules and search budgets. Log decisions to first finish, time to a fixed pace threshold, final finish rate, best verified time and regression on the original suite. Count timeouts as failures, not missing data.
3. Test third-person vision against the same checkpoints and perturbations. [Vision protocol](vision.md)

## Updating this log

For each material run, add the question, training and test split (including any promotion to development), parent checkpoint, seed set, budget, evaluation rule, commands, numbers and limitations in the same change. Retain per-run JSON and manifests locally under `runs/`; do not publish game resources or recordings. Link detailed tables instead of duplicating them. These are curated reports, not a live feed.

<!-- related-lessons:begin -->
## Related lessons

- [11 · Transfer](learn/transfer.md)
- [12 · TAS and search](learn/search.md)
<!-- related-lessons:end -->
