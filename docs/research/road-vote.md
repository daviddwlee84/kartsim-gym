# Can seven drivers vote their way to better coverage?

[Research log](../index.md) · [Transfer](../learn/transfer.md) · [First visits](first-visits.md) · [Reset study](road-diversity.md)

**Keep the parent.** The vote finished one of eleven development layouts.
It gained one finish but lost both parent finishes. It did not improve coverage
on the original five development roads either. The six roads finished by at
least one member in [R7](first-visits.md) describe a union, not the performance
of a controller that can choose its actions without knowing the results.

## One controller, fixed before scoring

Use the compact eight-track parent and both final checkpoints from each
[paired reset seed](road-diversity.md#paired-replications-seeds-6163) (61–63).
Each gets the **same current observation**, applies its own normalisation and
casts one greedy vote per action head. Choose the most votes independently
on each head. A plurality suffices: in a 3–3–1 split choose the parent's
option if it is tied for first, otherwise the lowest tied ID. This can produce
a joint command that no member proposed. No track ID, tuning, training,
per-layout selection or replay input enters the controller.

Freeze the seven hashes, R7 inputs, rule and panels before driving. Use JS
at `6c631c8`, stock kart 0, official starts and laps, default assistance,
evaluation seed 999. First require **exact equality** of all eleven local
parent rows to R7, including DNF progress and decision counts and the saved
action hashes on finishes. Count gained and lost finishes relative to the
parent on those eleven layouts. Check home retention and the earlier five
DEV layouts separately. All panels are exposed; no reserved roads were used.

## Finish coverage and retention

D denotes the default training reset schedule, H the 75% official schedule.
Gains and losses are layout counts, not time comparisons.

| Controller | R7 / 11 | Gained | Lost | Earlier DEV / 5 | Home (s) |
|---|---:|---:|---:|---:|---:|
| Parent | 2 | 0 | 0 | 2 | 109.536 |
| D61 | 2 | 2 | 2 | 2 | 122.272 |
| H61 | 1 | 1 | 2 | 2 | 115.904 |
| D62 | 2 | 1 | 1 | 2 | 116.096 |
| H62 | 4 | 3 | 1 | 2 | 118.048 |
| D63 | 3 | 2 | 1 | 2 | 119.888 |
| H63 | 1 | 1 | 2 | 2 | 119.504 |
| Vote | 1 | 1 | 2 | 2 | 113.408 |

The vote's sole R7 finish took 207.744 s, faster than the best member on
that layout (215.840 s). That gain does not offset ten DNFs: five
`noProgress`, three `stuck`, two `fell`. The vote kept the same two earlier
DEV finishes as the parent (one 1.184 s faster, one 3.712 s slower) and lost
3.872 s at home. These are paired deterministic observations, not independent
replicates or evidence of a general speed advantage.

## Reproduce offline

Use the pinned checkout, trusted parent and seed directories from
[first visits](first-visits.md#reproduce-offline), its prepared workspace with
prior tracks, and the local JS `summary.json` from the
[retention probe](road-diversity.md#can-blending-with-the-parent-restore-lost-finishes).
Use a fresh output directory. Keep weights, game resources and tapes local.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just road-vote --init "$GENERALIST" --studies runs/start-61 runs/start-62 runs/start-63 --visits runs/first-visits-b --retention runs/retention-r6-local/summary.json --out runs/road-vote-repeat
just test tests/test_road_vote.py -q
```

Plan SHA256 `193fcf5de6ff2f0fc040e8dbd4f48242d9bd06aaa00a75b574c7d003220ace2e`;
`vote.json` SHA256 `9a97cd8e37cb4f6e9a2b350a4f0abf51de3e316f1452dd41d549895452e10ebf`.
The parent matched 11/11. Across 45,226 vote decisions on 17 layouts, all
four finishes replayed with identical full commands, outcomes and times,
as did both parent control finishes. R7 stored no DNF tapes, so the control
cannot establish full command equality on DNFs.

**Budget and deviation.** One Torch thread, sequential races, 150 CPU-second
limit. The initial command saved the full controls and votes, then stopped
at the budget guard during redundant home/DEV baseline runs (109.31 s wall,
137.91 CPU seconds including child processes). The same-state disagreement
counters were not saved; replay agreement does not measure agreement between
drivers. The current command saves these counters before aggregation and
skips the redundant races. We used `--summarize-only` on the preserved files,
not a second vote run. All six secondary baseline layouts use the earlier
JS parent and child times, not partial reruns or mixture scores. Model and
track hashes matched; the probe's one JS/native discrepancy was outside
these six. That archive does not certify replay equality for those baselines.

**Follow-up:** [matched steering forks](vote-trace.md) tested the proposed handoff. The original question was to compare the first sustained
steering disagreements on parent losses and the gain using matched observations.
Check whether vote-only joint commands precede failures. Advance a replacement
only if it adds coverage without losing the parent's finishes on this panel;
then test on separately registered layouts.
