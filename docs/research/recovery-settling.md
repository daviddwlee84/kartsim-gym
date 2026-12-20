# How soon after an input hold does forward motion persist?

[Recovery](../learn/recovery.md) · [Hold duration](feedback-duration.md) · [Paired race times](recovery-time-cost.md)

## Protocol

R38 asks whether a longer hold delays the **first sustained forward progress**
after release. A positive paired median would indicate a longer wait on the
measured pairs. Check for a floor at the earliest possible confirmation before
using this measure to discriminate between holds. Do not tune it on these runs.

- **Cases.** Reuse all 24 actor–direction pairs changed at both durations in
  R36, not just the double finishes. The R28 width-256 actors (seeds 281,
  282, 283) ran on the ten R29 development directions. No new layouts,
  reserved roads, training, model inference or change of split.
- **Replay.** Validate the R34–R36 archive chain with the R37 audit. Replay
  the common donor once and each recorded live action tape once, from reset
  999 with kart 0 on JS `6c631c8`. Decision 399 was repeated for `[400,408)`
  or `[400,416)`. Require matching pre-hold histories, live release observation
  hashes, terminal results, final progress and rescue counters. The two live
  traces must agree through the shorter hold. No frozen tail or policy rollout
  substitutes for the inputs actually applied.
- **Clock.** For release index `r` = 408 or 416, start at the end of decision
  `r−1` on both the live and unmodified donor traces. Count only decisions
  from `r` onward. Each must add **at least 0.32 m** relative to the previous
  reported progress. A smaller signed increment resets the streak. Stop at
  the end of the first **16 consecutive** qualifying decisions, not the start
  of that window. Normally this takes at least 512 ms (two 16 ms ticks per
  decision); use actual ticks for a short terminal step.
- **Censoring.** Require no automatic rescue from reset through confirmation.
  If a rescue intervenes, censor at the start of its first recorded tick
  (zero wait if already rescued at release). Otherwise censor an unconfirmed
  trace at its terminal tick. Keep the reason, exposure and all rescue ticks,
  even after confirmation. A later failure or rescue does not erase a hit.
- **Comparisons.** Report hits, first-window hits and censors over all cases.
  Subtract short from long live waits only for two hits, and donor from live
  at each matched boundary only for two hits. Count signs and report medians
  in milliseconds. Keep eventual zero-rescue finishes and R37 race-time
  differences separate. Do not replace an unobserved wait with a finish time.
- **Budget.** Freeze this protocol before replay. One JS environment at a
  time, 72 tapes, 365 CPU seconds including children, no new race after 335 s.
  Reserve 35 s of the 400 s allocation for tests and overhead. Reject partial
  panels or any mismatch. Offline only; verify the local pin, not remote HEAD.

## Results

Each row uses 24 cases. The two donor rows use the **same** unmodified tapes,
measured from different decision boundaries. First-window hits are a subset
of hits. Medians use observed waits only. The two censor columns count missed
confirmations; the rescue column counts tapes with any automatic rescue,
including those after confirmation.

| Hold (ms) | Tape | Hits | First window | Median (ms) | Terminal censor | Rescue censor | Any rescue | Strict finish |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | donor | 24 | 23 | 512 | 0 | 0 | 4 | 14 |
| 256 | live | 24 | 24 | 512 | 0 | 0 | 4 | 12 |
| 512 | donor | 23 | 22 | 512 | 1 | 0 | 4 | 14 |
| 512 | live | 24 | 19 | 512 | 0 | 0 | 4 | 12 |

**The longer hold delayed confirmation in 5/24 live pairs; the other 19 tied
at the 512 ms floor.** None confirmed earlier. The median paired change was
0 ms. Every short live wait was 512 ms. The five longer waits were:

| Seed | Direction | Long live (ms) | Extra wait (ms) | Long live outcome |
|---|---|---:|---:|---|
| 281 | `beach_R03` | 1,920 | +1,408 | finished |
| 281 | `mine_R02` | 928 | +416 | noProgress |
| 282 | `mine_R02` | 1,760 | +1,248 | noProgress |
| 283 | `beach_R03` | 2,528 | +2,016 | finished |
| 283 | `mine_R06` | 1,504 | +992 | fell |

**Matched controls.** Live minus donor had median 0 ms at both boundaries.
At 408, live was earlier / tied / later in 1 / 23 / 0 pairs; at 416 it was
1 / 19 / 3 in 23 timed pairs. For `beach_R03` seed 281 the donor itself took
2,208 and 1,952 ms respectively. The longer live wait was thus 32 ms *shorter*
than its matching donor wait despite increasing by 1,408 ms across holds.
The `mine_R06` seed 283 donor confirmed at 408 but ended in `noProgress`
5,088 ms after the 416 boundary without confirming there. Keep that censor
out of the latter donor contrast, not out of the live comparison.

All recorded rescues were after confirmation. The four short live tapes with
rescues were `forest_R03` (281 and 283), `mine_R02` (282) and `mine_R06`
(282). At 512 ms, `mine_R06` (283) replaced `mine_R02` (282) on that list.
The four distinct rescued donors were `forest_R03` (281 and 283), `china_R13`
(282) and `mine_R02` (282). The two donor rows do not double that count.

**Finish is a separate endpoint.** At 256 ms the live records contain 13
finishes (one assisted), nine `noProgress` and two `fell`. At 512 ms there
are 12 finishes (none assisted), nine `noProgress` and three `fell`. Only 11
pairs finished strictly twice. Their median total race-time difference was
+432 ms in R37, not a post-release waiting time.

**Decision.** Keep this measure descriptive, not a recovery gate. Even the
`forest_R03` seed 283 live tapes confirmed immediately at both durations,
then had rescues and fell. Progress may already be sustained at release;
this test neither requires an earlier slowdown nor establishes regained
control, a specific cause, or durable motion. The two releases occur 256 ms
apart on the race clock. The floor hides differences within the first window,
and repeated directions across seeds are not independent samples.

## Reproduce offline

Use the prepared local JS checkout and compiler, the ten registered track files
in `runs/fold-screen-a/workspace`, and the private plans, summaries and actual
tapes under `runs/transfer-feedback-r34`, `runs/feedback-replication-r35` and
`runs/feedback-duration-r36`. No weights are needed. The R36 summary SHA256 is
`45bf5d5ac25880ebf6d76221c37ec47698e5ac4816e47e19d81a03dd95e374d5`.
Use an existing temporary directory and a fresh output directory. The recorded
panel test checks `recovery-settling-r38-resumed` when available.

A host reboot interrupted `recovery-settling-r38` before a summary was written.
Its CPU cost is unknown and is **not** included in the restart budget. Leave
that directory untouched. Before restarting from zero, we checked the original
plan against the protocol, pin, parent, actors, directions, pairs and budget.
The only changed plan field was the rebuilt probe digest: a byte comparison
found only the new output path in one source comment. No partial samples were
reused. Plan SHA256 before and after the reboot:

- `26851d9539d2df02573a4f2815de9e422c6c8f96f5b96b718a6a50c41bfa9657`
- `4a33c30337a83ef691855b09b57a201b81b0a358c9834cef8b4d2310cc9145f3`

The restart replayed 72 tapes (86,186 donor, 74,964 short live and 76,021
long live decisions; 237,171 total). The runner measured 159.43 CPU seconds
including children before serialization; the full recipe used 159.90 CPU
seconds and 131.75 s wall time. Preflight, bundle comparison and the 20-test
suite used another 4.56 CPU seconds. Summary SHA256:
`fc8ba4d56a47c60af57e62e3b116ca515d3bf5ae39bcde634c146edf3f697cc0`.
Timings and output paths affect hashes. The registered script precedes a
line wrap of the `KRL1Process` call; its arguments are unchanged.

```bash
export TMPDIR=$PWD/runs/r22-tmp UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just recovery-settling --out runs/recovery-settling-local
just test -p no:cacheprovider -q tests/test_recovery_settling.py tests/test_recovery_time_cost.py tests/test_feedback_duration.py::test_duration_comparison_uses_only_matched_effective_cases
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
