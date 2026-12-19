# Calibrating clean passes on a training opponent

[Closing-gap training](challenge-training.md) · [Earlier positive control](pass-positive-control.md) · [Passing metric](racecraft-probe.md)

Can the same closing setup distinguish a faster solo driver from a driver that
just coasts? **No clean pass separated the controls: each went 0/8.** Do not
use this panel to rank new policies or lock an independent evaluation protocol.

## Run the calibration

Use a prepared JS workspace at KartSim `6c631c8`, Village R01, two stock karts,
reset seed 999, collisions and slipstream on. The only rival is **Single 141**.
Use the original blind Eight 142 and Single 141 tensor exports (`focal.pt` and
`trainer.pt` in `runs/r17-challenge-a-send/`) and the frozen Home Expert
(`runs/r2-state-a-send/init.pt`). The script verifies all three SHA256 digests
before loading their respective weights with `weights_only=True`. It needs no
adapter, evaluation opponent, archived evaluation window or network access.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test -q tests/test_calibrate_passes.py tests/test_pass_positive_control.py tests/test_challenge_train.py
just calibrate-passes --out runs/calibrate-passes
```

Use a fresh output directory. `plan.json` fixes the input hashes, conditions,
budget and gate before driving. `histories.json` records every start condition
and the included and omitted setup indices before comparing drivers.
`summary.json` contains the paired outcomes, prefix hashes and CPU time. A
missing summary is not a negative result.

## Construct the panel without choosing outcomes

Use the nine signed R17 delays in both slots. A negative delay holds the rival
neutral; a positive delay holds Eight 142 neutral. Scout the first 3,600
pre-action frames per history, twice the R17 search horizon. Keep the first
three non-overlapping setups per history, including those followed by an
interruption. Allow up to 95 extra steps solely to finish the original
continuation of a late setup. No learning, search over policies or retries.

For 16 moving frames the focal kart must trail by 5–20 route metres, stay
within 22 physical metres and close by at least one route metre overall.
Replay from reset, checking both seats' observation and information packets at
every step. At the final setup frame, continue Eight 142, switch to the faster
Home Expert, or release all controls for the entire window. The rival keeps
acting on its own state. The original must also reproduce the recorded
commands and packets for its continuation.

Score **96 post-action frames**. Both karts must advance at least 0.32 route
metres per step without a rescue. Require a route gap within 2 m while within
8 physical metres at least once, a lead of at least 5 m throughout the final
16 frames and zero new pair-contact ticks after the fork. Interrupted and
short windows count as failures.

**Predeclared single-rival gate:** the Expert must convert cleanly in both
slots and beat the original clean count overall. Yield must convert zero.
Passing would still leave the [cross-rival requirement](research-queue.md)
untested.

## Read the denominators

All 18 histories reached 3,600 steps. The entries below are zero-based setup
starts, not fork times; add 15 to obtain the first branch action. A dash means
no setup. The cap excluded two later starts, both at zero delay in slot 0.

| Signed delay | Slot 0 | Slot 1 | Omitted |
|---:|---|---|---|
| −24 | 1844 | 1919, 2074 | — |
| −16 | — | — | — |
| −8 | — | — | — |
| −4 | — | 1500, 1612 | — |
| 0 | 172, 364, 476 | — | 675, 796 |
| 4 | — | — | — |
| 8 | — | — | — |
| 16 | — | — | — |
| 24 | — | — | — |

Four histories supplied all ten setups; fourteen supplied none. Eight windows
remained, four per slot. These are not eight independent races.

| Continuation | Clean passes | Interrupted | Short | Pair-contact ticks |
|---|---:|---:|---:|---:|
| Eight 142 | 0/8 | 4 | 0 | 0 |
| Home Expert | 0/8 | 4 | 0 | 4 |
| Yield | 0/8 | 7 | 0 | 0 |

Of the four uninterrupted Expert windows, two had contact and two missed the
pass without contact. Yield's zero satisfies only the negative control.
The result does not show that passing is impossible or that the drivers have
identical ability. A solo specialist taking over another driver's trajectory
is not a guaranteed positive control. Before any independent evaluation, a
new training-only protocol needs demonstrable clean positives and replication
across rivals, not a post hoc subset of these windows.

The run used 64,800 scouting steps, no tail steps, 30,243 prefix replay steps
and 2,304 branch steps. One inference thread and one JS worker used 43.66 CPU
seconds including the launcher (72.22 s elapsed; 160 CPU s budget, 74 s soft
limit each for Python and JS).

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
