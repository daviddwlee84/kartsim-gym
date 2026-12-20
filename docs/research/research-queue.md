# Research priorities

## Research queue

Scores are planning estimates, **not** expected finish rates. Dependencies take precedence. See [decision rules](research-loop.md).

| ID | State | Score (adjustment) | Lane | Hypothesis or task | Advance only if |
|---|---|---:|---|---|---|
| `distill` | ready | 4.75 (+0) | colab | Distill complementary teachers into one driver | One deployable student beats the best teacher on new development folds. |
| `camera` | ready | 4.0 (+0) | colab | Use verified recoveries as camera imitation targets | Keep clean camera finishes and recover under effective perturbations across seeds. |
| `reserve` | review | 3.0 (+0) | review | Independent review of the final road reserve | Independent layout review and support audit; no silent denominator reductions. |
| `fork` | needs stall:pass | 12.5 (+0) | local | Trace the earliest loss of control before clustered DNFs | A short intervention rescues a matched prefix in multiple policies. |
| `scale` | needs updates:pass | 7.67 (+0) | colab | Replicate the winning update recipe on independent seeds | The coverage gain survives three fresh paired training seeds. |
| `curriculum` | needs fork:pass | 5.0 (+0) | colab | Weight failure sections without dropping rehearsal roads | New whole-race finishes, not just recovered sections, without regressions. |
| `sealed` | needs reserve:pass | 3.75 (+0) | review | Evaluate one frozen policy on eligible sealed roads | Finish every eligible layout; report unsupported and unresolved cases separately. |

## Reviewed evidence

- [kart-consistency](kart-consistency.md) (pass): All 315 archived starts reconciled. The three-kart strict intersection rose from 6 to 8 of 45 seed-direction cells, the union fell from 19 to 18, and the two held-out kart intersection stayed at 9. This passes the audit, not the training gate.
- [kart-diversity](kart-diversity.md) (negative): Mixed training changed held-out strict finishes from 26/90 to 25/90 despite standard finishes rising from 30/90 to 32/90. Kart 83 gained two strict finishes and 1398 lost three. Only seed 242 passed. Priority: kart-consistency +2.
- [pass-milestones](pass-milestones.md) (negative): On 14 fresh training histories, all 12 crossings were shared in 42 pairs. Visible held a lead twice vs three times masked and converted 0 vs 1 cleanly. No evidence of a visibility advantage.
- [pass-gap](pass-gap.md) (negative): The projection selected only two of 23 training histories and missed every clean adapter pass. Of 34 jointly moving pairs, 16 missed crossing in both modes and 12 crossed but failed to hold the lead in both. Priority: pass-milestones +1.
- [strict-stability](strict-stability.md) (negative): All 18 practice controls matched. China R04 reverse stayed 3/3 for the higher-cost arm, but controls improved to 2/3 on each new kart. No selected direction retained the repeated paired effect on both karts. Priority: kart-diversity +2.
- [pass-interruptions](pass-interruptions.md) (pass): All 69 paired training windows reproduced. Focal progress triggered 40 of 65 interruptions, rival progress 25, with zero rescues. In 30 of 34 jointly uninterrupted pairs neither mode passed. Priority: pass-gap +1.
- [strict-retention](strict-retention.md) (pass): Only China R04 reverse gained a strict finish in all three pairs. The shared finish set grew from 17 to 21 roads while the union fell from 33 to 29. This verifies the audit, not a better training recipe. Priority: strict-stability +2.
- [same-base-transfer](same-base-transfer.md) (negative): The three non-training rivals yielded 60 first approaches. Visible made 1/180 clean passes against 0/180 masked. The only improved cell had more contacts; no cell passed both criteria. Priority: pass-interruptions +1, strict-retention +2.
- [same-base-passes](same-base-passes.md) (pass): With Eight 142 driving the approach, visible converted 5/69 versus 3/69 masked on 23 histories, with 15 versus 26 contact ticks. Two visible-only passes on a training rival are not evidence of transfer. Priority: same-base-transfer +2.
- [rescue-incentive](rescue-incentive.md) (negative): Only seed 222 passed. Raising the rescue charge from 2.5 to 10 metres changed strict finishes from 76/177 to 73/177 and standard finishes from 82/177 to 80/177. No assisted finish became rescue-free.
- [handoff-control](handoff-control.md) (pass): All 22 Expert approaches reproduced. The unadapted base passed in 0/22; 20 interruptions involved only its own route progress. The diagnostic passed, not the driver. Priority: same-base-passes +2.
- [peer-substitution](peer-substitution.md) (negative): On 22 matched training histories across three seeds both visible and masked achieved 0/66 clean passes, with 107 versus 73 contact ticks. No independent opponent test. Priority: handoff-control +2.
- [contact-branches](contact-branches.md) (pass): After verified contact and an additional override, live finished 10/31 by deadline versus zero fixed and 23/31 eventually, with no rescue observed. Two fixed tapes were censored; only 3/10 live finishes after failed donors.
- [pass-geometry](pass-geometry.md) (pass): Pre-cut geometry yielded 5/12 and 4/10 natural clean passes on fresh training histories, with zero matched yield conversions. This calibrates a panel, not a learned peer advantage. Priority: peer-substitution +2.
- [rescue-signal](rescue-signal.md) (pass): The stock cost is already 2.5 m. All 100 extra charges matched direct counter changes across 65,536 paired JS decisions. Three events changed a PPO update, not yet a coverage result. Priority: rescue-incentive +3.
- [pass-demonstrations](pass-demonstrations.md) (negative): Two independent slot 0 training histories supplied natural positives and matched negative yields. Slot 1 had no clean pass across 21 eligible cuts; do not substitute drivers yet. Priority: pass-geometry +1.
- [recovery-rescues](recovery-rescues.md) (pass): All 18 donors and 77 completed live forks reproduced without rescues. Live success was 72/72 with successful donors but 5/18 after failed donors; the 13 live DNFs were not traced. Priority: contact-branches +2.
- [rescue-coverage](rescue-coverage.md) (pass): All 142 finishes reproduced, but the original direction-count advantage reversed from 68 vs 74 to 64 vs 62 without automatic rescues. Only seed 153 cleared the strict driving rule. Priority: rescue-incentive +3.
- [pass-feasibility](pass-feasibility.md) (negative): Twelve steering interventions and three controls on eight training windows produced one convertible setup in slot 1 and none in slot 0. Four pulse successes shared the same prefix. Priority: pass-demonstrations +2.
- [vote-trace](vote-trace.md) (negative): Six matched controls reproduced. An eight-decision handoff changed completion only on Mine R04 and cost the parent its finish. No failed run was rescued.
- [calibrate-passes](calibrate-passes.md) (negative): On eight windows from one training opponent the original, Expert and yielding controls each made zero clean passes. Do not use this panel to rank strategies. Priority: pass-feasibility +2.
- [rescue-free](rescue-free.md) (pass): Eight successful recordings reproduced. One greedy and three stochastic finishes used automatic rescues. Only four stochastic finishes were rescue-free; the audit passed, not a driving milestone. Priority: rescue-coverage +2.
- [reset-cause](reset-cause.md) (pass): All 20 resets on eight China R09 draws were traced: eight rail returns and twelve reset surfaces. Five fell outcomes came from the rescue limit; all three finishes also had rescues. Priority: rescue-free +2.
- [exposure-drift](exposure-drift.md) (pass): The first China R09 command differed on the same observation. Swapping it cost the short-trained policy its finish, but the reciprocal intervention did not rescue the long-trained policy. No general opening rule follows.
- [pass-positive-control](pass-positive-control.md) (negative): The frozen Home Expert converted only one of 11 closing histories versus zero for the original driver. No clean conversion against two rivals; this does not prove impossibility. Priority: calibrate-passes +2.
- [challenge-training](challenge-training.md) (negative): Visible wins improved to 5/18 but neither training nor observation changed 0/33 clean passes on common prefixes. Contacts rose against Eight 143. Priority: pass-positive-control +3.
- [equal-exposure](equal-exposure.md) (negative): Sixteen long completed 65/177 vs 74/177 for standard Sixteen. It lost China R09 at seed 153 and did not clear the per-seed gate. Priority: exposure-drift +2.
- [release-replication](recovery-transfer.md) (pass): At offsets 400 and 800 feedback beat fixed replay on each seed and side. Across all three timings it finished 72/72 from finishable donors but only 5/18 from failed donors.
- [release-recovery](recovery-transfer.md) (pass): With finishing donors, live feedback won 13/22 by the shared deadline and finished all 22 eventually vs 0 fixed. Only 1/7 with failed donors finished. Priority: release-replication +2.
- [ground-loss](ground-loss.md) (mixed): Wheel contact was aligned on 68,811 decisions. No low-height rescue qualified, so the actual departure time remains unresolved. Priority: reset-cause +2.
- [fall-analysis](fall-warning.md) (negative): All 192 runs reproduced. Only 15/108 falls showed a warning 64–96 decisions before termination, and all seven finishes triggered at some point. The first irreversible departure is not isolated. Priority: ground-loss +3.
- [scratch-diversity](source-scale.md) (pass): Sixteen won the three fixed-budget pairs at 74/177 vs 68/177, but lost 22 finishes, regressed on code 2 and completed no code 6. A separate 192-draw probe had 108 falls. Priority: equal-exposure +2, fall-analysis +3.
- [pace-learning](pace-grid.md) (negative): Visible peer features changed 5,136 proposals but yielded 1/18 wins and 0/33 clean passes from common prefixes. Prioritize challenge training. Priority: challenge-training +2.
- [scratch-blend](scratch-screen.md) (negative): The equal-logit driver fell to 25/59 vs 28/59 and lost weakest-fold coverage. Do not adopt the ensemble.
- [scratch-contact](scratch-recovery.md) (negative): Holding the observation at contact or 128 decisions earlier rescued exactly the same two starts. No contact-specific feedback advantage in these 19 forks.
- [scratch-recovery](scratch-recovery.md) (negative): Raw and continuous echo finished 43/54 each. Switching completion improved for only one seed, and R12 kart 83 failed all 18 starts.
- [pace-rivals](pace-grid.md) (negative): Three rivals fell within five percent in solo pace, but the blind focal driver lost 6/6. One rival yielded no clean pass exposure.
- [paired-scratch](scratch-screen.md) (pass): Eight beat Single on both criteria for seeds 141–143, 75/177 vs 23/177, but all eight-road policies failed codes 5 and 6. Do not select a driver by pooled wins. Priority: scratch-diversity +3.
- [cost-replicas](independent-duels.md) (negative): All four arms won every race against slower unrelated drivers. Visible contacts rose from 250 to 253 and clean passes stayed at 0/4. Priority: pace-rivals +2.
- [scratch-screen](scratch-screen.md) (pass): The eight-road scratch driver finished 21/59 vs 6/59, weakest fold 25% vs 0%. Training seed differed, so a paired replication is required. Priority: paired-scratch +3.
- [lag-forks](lag-rollout.md) (mixed): Both ordinary continuations finished 9/9 autonomous delayed starts. Freezing fresh observations cost three of 28 triggered finishes. Adding delay to training did not clear the paired recovery gate.
- [on-policy-delay](lag-rollout.md) (negative): Two paired seeds each used 524,288 decisions per arm. Dynamic-lag PPO tied ordinary PPO at 27/40 switching starts, with opposite seed effects. This tests online PPO reward, not privileged correction labels.
- [delay-policy](learned-delay.md) (negative): A lead actor trained on a clean trajectory finished 7/10 switching races versus 8/10 for continuous forecast. Train on the perturbed distribution next. Priority: on-policy-delay +2.
- [contact-cost](contact-duels.md) (pass): The visible arm reduced contact ticks by 168 and won one additional race. Clean passing on identical setups stayed 1/15 across conditions. Replication needed. Priority: cost-replicas +1.
- [delay-repeat](learned-delay.md) (negative): The same GRU finished 7/10 vs 8/10 on four-switch conditions. Across both panels all three methods finished 15/20. Priority: delay-policy +2.
- [delay](learned-delay.md) (pass): The GRU finished 8/10 switching starts vs 7/10 for both controls on the first panel. The recurrent component estimates lag, not driving actions.
- [unlisted](freshness-review.md) (negative): All 78 remaining unconfirmed IDs lacked a canonical entry at this pin despite a successful Home startup. Do not count them as DNFs.
- [section-transfer](section-transfer.md) (negative): R12 local clearance rose with reflection but remaining-lap finishes fell to zero. All three modes failed the early reverse sections.
- [first-action](first-action.md) (pass): All 50 original outcomes matched. A one-step steering override gained three finishes and lost none, but only ten commands changed and two gains repeated the discovery road.
- [relative](relative-duels.md) (negative): Relative visible won 18/24 versus 19/24 with own progress, with 202 extra contact ticks and no extra clean passes. Keep own progress as control. Priority: contact-cost +1.
- [reflection-jitter](mirror-probe.md) (negative): Under two changing delays the parent finished 16/30, reflection 15/30. All three losses were on home. Fixed-lag gains alone are insufficient. Priority: delay +2.
- [transfer-mirror](mirror-probe.md) (pass): Delayed completions rose from 20/45 to 27/45 at fixed lag. On post-contact forks, two saves cost one loss. Repeat on variable delays. Priority: reflection-jitter +2.
- [mirror](mirror-probe.md) (pass): Exposed panel coverage rose from 14 to 17 and 19 of 59. Earlier-road retention was mixed, and only one of eight effective steering trials finished. Priority: transfer-mirror +3.
- [team-rotation](partner-rotation.md) (negative): Correct teammate labels scored below both cyclic permutations even with all DNFs removed.
- [long-recovery](long-recovery.md) (mixed): All nine fell behind clean pace, including the three finishers. Releasing steering saved one and lost two. Do not enable this guard.
- [anchor-disagreement](anchor-disagreement.md) (negative): Neither failing Gold driver had three sustained disagreements. A short external teacher intervention changed only one steering decision and rescued both runs. Priority: first-action +2.
- [direction-gap](direction-gap.md) (mixed): Only two of fourteen reverse trials failed to reach 200 m. Most paired forward starts also failed to finish; a reverse-specific cause remains unproven.
- [new-panel](fold-drive.md) (negative): Parent and Control 101 each finished 14/59, with four gains offset by four losses. Both failed all seven reverse directions. Priority: direction-gap +3.
- [admission](fold-drive.md) (pass): All 59 directions reset. The original split was invalid; a new plan merged three near-identical directions, preserving the full denominator.
- [rehearsal](anchor-study.md) (negative): Anchor and Control tied at 13/48. Two anchored runs lost Gold despite replaying its demonstration. Diagnose action disagreement before scaling. Priority: anchor-disagreement +2.
- [pass-fork](pass-forks.md) (negative): All three peer conditions produced the same single clean conversion in twenty matched first opportunities. Test incentives separately. Priority: relative +2.
- [village-donor](donor-recovery.md) (pass): Effective perturbations on both sides yielded at least one finish; 9/9 passed locally but only 3/9 finished. Do not assume a robust teacher. Priority: long-recovery +2.
- [approach](approach-probe.md) (negative): A brake pulse reduced signed speed in six of seven, but lost all three existing local crossings. Do not apply it by default.
- [folds](fold-audit.md) (pass): Metadata only: 59 development directions in 52 proxy groups passed the inventory screen. This is not runtime admission. Priority: admission +3.
- [updates](road-updates.md) (mixed): Slow tied control on seed 91 and gained two finishes on 92. Quiet lost home. Neither cleared both seeds; prioritize preservation during training. Priority: rehearsal +3, village-donor +1.
- [stall](stall-trace.md) (negative): Only one of six China R06 clustered endpoints had a qualifying first stall. Village R13 had four similar entries, but a common wall was not established. Priority: approach +2.
- [theme-proxy](road-portfolio.md) (negative): Retention-first selection tied total completion at 18.06% equal-theme coverage. Worst theme stayed at zero. Priority: folds +1.
- [traffic](matched-duels.md) (mixed): Visible won 18/24 vs 17/24 for each control, but had more contacts. Match opportunities before changing the reward. Priority: relative -2, pass-fork +1.
- [selection](selection-audit.md) (negative): All continuations tied at 2/5; the fastest home driver finished only 1/11. Count gains and losses separately and test selection on broader grouped folds. Priority: folds +2, rehearsal +1.
- [vote](road-vote.md) (negative): Seven-way voting gained one layout but lost both parent finishes: 1/11. Prefer preserving proven behavior to more voting sweeps. Priority: rehearsal +2, distill -1.
- [clusters](road-clusters.md) (pass): Six of seven China R06 endpoints span less than 20 m across three arms. Verify where the failure begins before spending on a curriculum. Priority: stall +3.
- [leaveout](road-portfolio.md) (negative): Only three of six solvable omissions retain coverage across every tied triple. Test grouped validation before trusting selection. Priority: folds +2, distill -1.
- [portfolio](road-portfolio.md) (pass): An oracle can cover six instead of four roads with a pool of three. This is only an upper bound for whole-race selection. Priority: distill +2.
- [first](first-visits.md) (pass): Seven policies finished six distinct roads together but no single driver exceeded four. Treat this as development evidence only. Priority: portfolio +2, clusters +2, rehearsal +1.
