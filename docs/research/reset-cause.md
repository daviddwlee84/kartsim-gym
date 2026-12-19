# Reading the forced-reset ledger

[Wheel-contact pilot](ground-loss.md) · [Center-ray warning](fall-warning.md)

Use `just reset-cause` to answer two separate questions: which simulator
branch sent the kart back to its current section, and which branch ended the
episode? Neither is a timestamp for an irreversible physical fall.

## Reproduce the diagnostic

Use the existing offline JS workspace at KartSim `6c631c8`, Node 24.13.0
(with built-in TypeScript support), the locked Python environment with torch,
and the private `fold-screen-a`, `fold-drive-a`, `r15-scale-b`, `r15-hard`,
`ground-loss-d` and `ground-loss-recount` archives under `runs/`. The original
bundle and its profile link must still resolve. Run from the child checkout
with a fresh output name:

```bash
export UV_OFFLINE=1 UV_NO_SYNC=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_reset_cause.py tests/test_ground_loss.py
just reset-cause --out runs/reset-cause-local
```

There is no track or draw selector. Use only the final Sixteen scratch actor
(training seed 152, 5,242,880 decisions), official starts on development
direction `china_R09` and action seeds 7110–7117. There is no training,
split change, intervention or reserve evaluation. The one-worker CPU budget
is 180 seconds including children. The shared control checks 75 CPU seconds
before starting another draw; timing checks are not a scheduler hard cap.
The mode-aware run took 65.73 CPU seconds (70.99 s wall). An initial pass
without the mode fields took 68.83 CPU seconds. Both passes agreed on every
reset tick, caller, writer and terminal branch (134.56 CPU seconds total).

## Check alignment before reading the events

Keep `plan.json`, `hits-*.json` and `summary.json` private. Reject incomplete
runs. The script checks the actor, JS server, archived panel, pilot bundle
and recount digests. It reproduces each original terminal record and verifies
archived action sequences for finishes. Failed races have no saved action
stream: parity there is with the reconstructed JS control, not a recording.
The observed replay must match KRL1 float32 observations and progress at
reset and every decision, including final observations, the 16 ms clock,
outcomes and finish times. It also checks the pilot progress sequences and
recount rows, including rescue heights. Expect eight draws, 68,811 decisions
and 20 confirmed rescues.

## Interpret the fields

The in-process Node inspector watches the archived ground probe without a
debugging port, source edits or extra calls to the simulation. Breakpoint
coordinates are specific to that exact bundle; do not reuse them on a rebuild.
`tick` and `decision` start at one after spawn. A request write, the caller
of `resetFromCurrentSection` and a rescue counter increment are distinct
observations. Repeated identical writes within a tick count once. Missing,
stale or conflicting request writers give `unknown_request`; an unpaired
reset or a mismatched terminal branch invalidates the ledger.

- `rail_return`: the return timer expired and the rail transition requested
  a section rescue. Check `mode` and `has_route_check` at the write. Mode 4
  requests a reset unconditionally on that return; in mode 5 with a route
  check present, the write means the check did not succeed.
- `reset_surface`: the contact handler requested a reset on a designated
  surface. That is not the low-height branch, nor proof of a physical fall.
- `rescue_limit`: the RL wrapper ended the race on the third rescue. Check
  the executed terminal assignment, not just the exported outcome `fell`.
  The separate `engine_or_missing_ground` branch does not by itself resolve
  which of its two conditions was true.

For a regression check, all 20 resets used the request caller. Each draw
first had one mode-5 rail return with a route check present (8 failed route
associations). The other 12 requests came from reset surfaces. There were
no rail-geometry, low-height, stall or unknown resets. The three finishes
(7110, 7112, 7113) had one, one and zero surface resets respectively. Each
of the other five draws had two surface resets and hit `rescue_limit`, not
`engine_or_missing_ground`. Thus the five `fell` outcomes identify a rescue
budget being exhausted, not five observed physical falls.

Do not use body height, wheel contact, warning signals or the terminal code
as substitutes for these observations. This diagnostic cannot establish a
fall onset, a safe braking window or any effect of changing actions.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
