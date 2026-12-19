# Research priorities

## Research queue

Scores are planning estimates, **not** expected finish rates. Dependencies take precedence. See [decision rules](research-loop.md).

| ID | State | Score (adjustment) | Lane | Hypothesis or task | Advance only if |
|---|---|---:|---|---|---|
| `folds` | ready | 17.5 (+5) | local | Freeze family-grouped validation folds and a worst-group metric | Audit train overlap, difficulty distribution and all excluded layouts before driving. |
| `approach` | ready | 14.0 (+2) | local | Test whether Village R13 drivers enter the stall with excessive speed | Reduce approach speed at matched prefixes and improve progress without external resets. |
| `rehearsal` | ready | 13.67 (+7) | colab | Replay successful parent states during PPO with an actor KL anchor | Retain parent completions and add a road vs equal updates on three paired seeds. |
| `village-donor` | ready | 11.0 (+1) | local | Check the new Village R05 finish under steering disturbances | Recover on both sides before accepting this trajectory as a robust teacher. |
| `vote-trace` | ready | 8.0 (+0) | local | Locate sustained steering disagreement on the three vote flips | A matched, short controller swap changes a full-race outcome on at least two roads. |
| `pass-fork` | ready | 7.67 (+1) | local | Branch before identical passing opportunities with and without peer geometry | Raise clean conversions without more contact at matched exposures on several rivals. |
| `distill` | ready | 4.75 (+0) | colab | Distill complementary teachers into one driver | One deployable student beats the best teacher on new development folds. |
| `delay` | ready | 4.25 (+0) | colab | Train a recurrent delay compensator against fixed-lag and changing queues | Beat adaptive echo on fresh switches without reducing clean completion. |
| `camera` | ready | 4.0 (+0) | colab | Use verified recoveries as camera imitation targets | Keep clean camera finishes and recover under effective perturbations across seeds. |
| `reserve` | review | 3.0 (+0) | review | Independent review of the final road reserve | Independent layout review and support audit; no silent denominator reductions. |
| `fork` | needs stall:pass | 12.5 (+0) | local | Trace the earliest loss of control before clustered DNFs | A short intervention rescues a matched prefix in multiple policies. |
| `scale` | needs updates:pass | 7.67 (+0) | colab | Replicate the winning update recipe on independent seeds | The coverage gain survives three fresh paired training seeds. |
| `curriculum` | needs fork:pass | 5.0 (+0) | colab | Weight failure sections without dropping rehearsal roads | New whole-race finishes, not just recovered sections, without regressions. |
| `relative` | needs pass-fork | 4.67 (-2) | colab | Ablate relative progress reward in paired duels | More clean passes and wins, no additional DNFs or contact ticks. |
| `sealed` | needs reserve:pass, folds:pass | 3.75 (+0) | review | Evaluate one frozen policy on eligible sealed roads | Finish every eligible layout; report unsupported and unresolved cases separately. |

## Reviewed evidence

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
