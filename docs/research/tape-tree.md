# Can editing a finished run beat the driver?

[Model guide](../models.md) · [MCTS lesson](../learn/mcts.md) · [AI board rules](ai-board.md) · [Research log](../index.md)

**A fixed sequence finished in 101.280 s on stock kart 1398.** The starting
PPO driver took 101.328 s. The final four edits saved three 16 ms physics
ticks, without training or calling a policy during search. They did not teach
the driver anything. All results are local, not leaderboard submissions.

## Keep the vehicle fixed

Start from the [home expert's](records.md) deterministic `village_R01` actions
on stock [1398](../names.md#karts-in-the-experiments), two laps, default
personal rules, repeat 2 and evaluation seed 999 on KartSim `6c631c8`. Use
`evaluate --kart 1398 --actions ...` output, **not** the practice-kart tape,
a raw board JSON or KSV. The source has 3,167 decisions. Its first 3,166
last 32 ms each; the race ends 16 ms into the final decision.

The first experiment used the existing open-loop local search. Two native
workers with 16 slots each tried 4,096 candidates at seed 71 in 94.374 s.
Of these, 1,790 converged, 2,292 were abandoned, 14 reached a finish and six
edits were accepted, including equal-time tie breaks. Best: **101.312 s**.
JS replay, input format check and all 4,395 input events reproduced. This
search covers different edits and has a different budget from the tree below.

## Paired suffix experiment

Restart from **101.328**, not the improved local-search result. Freeze the
first 2,975 commands. Split the last 192 decisions into six 32-decision blocks.
Each block keeps the tape or shifts the first internal edge of steering,
throttle or drift by one decision in either direction, when present. The
menu sizes are 7 × 7 × 7 × 7 × 5 × 3 = **36,015 edit combinations**.
The prefix is replayed from an official reset for every candidate. No state
snapshot or policy tail is used. Native worker count: one. Budget: 48
candidate rollouts per row. Elapsed time: 50.276 s across all nine rows
including verification. Candidate counts, not elapsed time, are matched.

| Seed | Uniform random | UCT, time only | UCT, time + raw reward |
|---|---:|---:|---:|
| 71 | 101.328 (0) | 101.328 (1) | **101.296 (2)** |
| 72 | **101.296 (4)** | 101.328 (3) | 101.328 (2) |
| 73 | 101.328 (0) | 101.328 (0) | 101.328 (4) |

Seconds include the incumbent as a fallback. Parentheses count candidates
finishing by the tape horizon, **not** wins. Every other rollout was cut at
the original tape length; it is not known whether it would eventually finish.
Each row contained 48 distinct edits. All nine selected tapes reproduced on JS.
The two 101.296 s runs differ in their third block; both passed the standard
input check and replayed all 4,387 events. One success each for uniform and
reward-guided search is **not** evidence that UCT is superior.

## Remove edits before trusting the explanation

After seeing the results, take the reward-guided seed-71 winner and enumerate
all 64 keep/remove subsets of its six edits. This is a separate budget.
Twelve matched the original time, four finished in 101.312 s, eleven in
101.296 s and **one in 101.280 s**. The other 36 hit the horizon. Of the
six single edits, four tied and two hit the horizon. None alone was faster.

| Decision (zero-based) | Race clock | Flat ID | Difference at that decision |
|---:|---:|---|---|
| 2976 | 95.232 s | 40 → 39 | Left → neutral |
| 3045 | 97.440 s | 56 → 59 | Coast → accelerate |
| 3079 | 98.528 s | 56 → 59 | Coast → accelerate |
| 3104 | 99.328 s | 4 → 5 | Left → right |

These changes are relative to the same input trace, not general instructions
for a corner. The shorter run consumed 3,165 commands. The board-format
replay consumed 4,385 events over 6,330 ticks, with last input timestamp
101.264 s and finish at 101.280 s. Its compact JSON SHA256 is
`c024b1abcd7bedfff568685b5ce678ed176574c69efa5e0cf837f666f21f5182`.
This is the minimum **among these 64 subsets only**. No other uploaded run
was consulted. The browser helper remains locked to its earlier reviewed file.

## Reproduce locally

Prepare the native engine, JS reference and stock profile 1398 first. Use
fresh output paths and set `SOURCE` to the original actions JSON.

```bash
just tape-search "$SOURCE" --engine native --workers 2 --envs-per-worker 16 --seed 71 --budget-evals 4096 --budget-seconds 180 --out runs/open-1398
just tape-tree --source "$SOURCE" --out runs/tree-1398 --budget 48 --seeds 71 72 73
just tape-tree --source "$SOURCE" --out runs/subsets-1398 --subsets 2 4 3 4 2 1
```

The subset command enumerates a supplied menu tuple instead of running UCT.
Use `runs/subsets-1398/subsets-0.json` as `--stock-actions` in the [offline
input check](ai-board.md#reproduce-locally). Never post a local time as a
verified online result. This test only covers our own action data, not
arbitrary human inputs or edits at 8 ms granularity.

<!-- related-lessons:begin -->
## Related lessons

- [12 · TAS and search](../learn/search.md)
- [14 · Monte Carlo tree search](../learn/mcts.md)
<!-- related-lessons:end -->
