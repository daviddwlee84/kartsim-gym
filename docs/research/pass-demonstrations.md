# R21: Can natural passes validate both starting slots?

[Passing metric](racecraft-probe.md) · [Calibration](calibrate-passes.md) · [Assisted passes](pass-feasibility.md)

**No.** The frozen Home Expert reproduced two clean passes from slot 0, and
neither matched yield passed. Slot 1 supplied no natural positive. The run
completed, but the two-slot gate failed. Stop before substituting drivers.

## Training-only design

Instead of handing a different driver's race to Expert at the cut, run Expert
from reset against **Single 141**. Both use deterministic solo policies on
live states. Start fresh on Village R01, two practice karts, JS `PackEnv`,
collisions and slipstream on, reset seed 999 (the official grid is deterministic).
No training updates, evaluation opponents, archived windows or other tracks.

Freeze the following in `plan.json` before driving. Cross slots 0 and 1 with
signed delays of −32, −24, −16, −12, −8, −4, −2, 0, 2, 4, 6, 8, 10, 12, 16,
20, 24, 32 and 48 decisions, in that order. Positive holds Expert neutral;
negative holds Single neutral. Stop at 3,000 steps or first retirement, with
no extra tail. Require a full setup after the delay.

Scan **every** eligible cut, including overlaps. A setup is 16 moving frames
trailing by 5–20 route metres, within 22 physical metres, closing at least one
route metre overall. Act at `cut = start + 15`. Keep `pass_forks.score`
unchanged: all 96 post-action frames must be moving (both advance at least
0.32 route metres per step without rescue). Require simultaneous proximity
within 2 route and 8 physical metres at least once, a lead of at least 5 route
metres throughout the final 16 frames, and zero new pair contact ticks from
cut through `cut + 96`. Short and interrupted windows cannot pass.

Select the first clean cut in each history, then the first two positive
histories per slot in delay order. Freeze this panel before any yield run.
Never replace a selection based on its control. For each pair:

1. Reset separately for each branch, replay both seats' commands up to the cut
   and check every observation and info packet byte for byte, including reset
   and the cut itself. Abort on divergence.
2. Resume Expert and Single live. Require exact agreement with the original
   commands, packets and score through all 96 steps.
3. From the same cut, set every Expert head to neutral for 96 steps. Single
   still reacts to the live race. Require a complete negative, not a short run.

**Gate:** at least one reproduced natural positive in each slot and zero
clean passes on all matched yields. An interrupted yield can be negative if
all 96 steps were observed.

## What the grid supplied

| Expert slot | Histories | With setup | With clean pass | Eligible cuts | Interrupted | Short | Clean cuts |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 19 | 8 | 2 | 55 | 0 | 0 | 24 |
| 1 | 19 | 3 | 0 | 21 | 6 | 0 | 0 |

All 38 histories reached 3,000 decisions (114,000 total). The 24 positive
cuts were just two runs of adjacent indices: 412–418 at delay +24 and
441–457 at +32. Only the first of each was replayed.

| Slot | Delay | Setup start | Cut | Live Expert | Matched yield |
|---|---:|---:|---:|---|---|
| 0 | +24 | 397 | 412 | Exact clean pass | Interrupted, no pass |
| 0 | +32 | 426 | 441 | Exact clean pass | Interrupted, no pass |

All four branches ran 96 steps without new contact. Slot 1 had **no matched
yield trials**, not evidence that yield failed there. At delay +2 all six
cuts were interrupted. At +20 and +48, respectively two and thirteen cuts
were scored without contact but did not pass. Contact alone does not explain
the missing positives.

This is **outcome-selected positive-control evidence**, not an unbiased pass
rate. Overlapping cuts share trajectories, starts are deterministic, and the
only rival was used for training. Neutral yield tests a weak alternative, not
skill relative to another driver. The [assisted slot 1 pass](pass-feasibility.md)
used a different prefix and steering intervention; it cannot complete this
panel. A new study would need its own frozen training grid and both controls
before testing substitutions. This result does not establish impossibility.

## Reproduce and verify

Use the existing prepared Home workspace and cached KartSim checkout at
`6c631c8ca1c8ad5986823602b1b5da181052a9e4`. The script checks local HEAD,
records the track hash and verifies these SHA256 digests before CPU loading
with `weights_only=True`:

- Home Expert, `runs/r2-state-a-send/init.pt`:
  `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`.
- Single 141, `runs/r17-challenge-a-send/trainer.pt`:
  `76be72ecc5db9417afec9e0d12045b34ea7deeee149d5ec75322a4160d945f2c`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export KARTSIM_GYM_MLFLOW=0 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
just test -p no:cacheprovider tests/test_pass_demonstrations.py
/usr/bin/time -p just pass-demonstrations --out runs/pass-demonstrations
```

Use a fresh output directory. Compare `history-NN.json` with `panel.json`,
which binds all histories and selected cases to the plan hash. `summary.json`
records the panel hash, both packet hashes and each two-seat action tape hash.
Check each `tape-NN.json` contains `cut + 96` command pairs. No summary means
no gate decision. Measured panel SHA256:
`c0834e4105c60fa86a69ab75fab63cb91d60744e252075ad08cebcc4fa2c13f0`.

Budget: 160 CPU seconds, one JS worker, one inference thread, 72 CPU seconds
per process with headroom for setup. The experiment used **47.23 CPU seconds**
including launcher (44.28 user + 2.95 system), 56.04 seconds elapsed.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
