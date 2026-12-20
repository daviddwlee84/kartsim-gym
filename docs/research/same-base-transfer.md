# Does the peer-visibility advantage transfer to other rivals?

[Training-rival calibration](same-base-passes.md) · [Pace grid](pace-grid.md) · [Driver handoff](handoff-control.md)

**The training-rival advantage did not transfer consistently.** Visible
made one clean pass in 180 paired attempts, masked none. The only cell with
a conversion also had one more contact tick with visibility. None of the six
cells cleared both requirements.

## Frozen comparison

Single 141 was the training rival. Keep the same Eight 142 approach driver and
three R17 visible adapters (seeds 161–163). Change only the opponent to Eight
141, Single 143 or Eight 143. All three were excluded from adapter training but
have appeared in development evaluations. This is not a blind road test.

For each rival, use 32 odd signed delays from −31 through +31 in each slot on
Village R01, JS `6c631c8`, practice karts, seed 999, contact and drafting on.
Negative delays hold the rival neutral; positive delays hold Eight neutral.
Register all 192 starts before scoring. Keep the first post-delay closing
setup through decision 2,400. Freeze at most one prefix per start. There is no
projected-lead filter, outcome selection, retraining or per-rival tuning.

Reproduce each base continuation and both seats' packets before comparing
visible and masked inputs to the **same** adapter over 96 steps. Score with the
[original clean-pass rule](racecraft-probe.md). Count interrupted attempts as
failures. Three seed pairs per prefix do not make three independent approaches.
No setup means no paired conversion denominator, not a failed pass.

Require more visible clean passes without more pair-contact ticks in **each
slot of each rival**. An empty cell cannot pass. Pooling the six cells is
descriptive only. Contact ticks are not counts of separate collisions.

## Results

Of 192 scheduled starts, 60 supplied a closing setup and 132 did not.
The unadapted Eight 142 base converted none of the 60. Each row below uses
three adapter seeds per setup. Paired columns are **visible / masked**.

| Rival | Slot | Setups / 32 | Pairs | Clean | Contact ticks | Interrupted |
|---|---:|---:|---:|---:|---:|---:|
| Eight 141 | 0 | 12 | 36 | 0 / 0 | 6 / 7 | 12 / 13 |
| Eight 141 | 1 | 9 | 27 | 0 / 0 | 18 / 18 | 27 / 27 |
| Single 143 | 0 | 9 | 27 | 0 / 0 | 7 / 7 | 21 / 21 |
| Single 143 | 1 | 13 | 39 | 0 / 0 | 5 / 5 | 30 / 30 |
| Eight 143 | 0 | 12 | 36 | 1 / 0 | 7 / 6 | 15 / 15 |
| Eight 143 | 1 | 5 | 15 | 0 / 0 | 20 / 22 | 11 / 12 |
| Total | | 60 | 180 | 1 / 0 | 63 / 65 | 116 / 118 |

The one visible-only conversion was seed 161 against Eight 143 in slot 0.
Both arms completed that window without contact. The additional contact tick
in that cell was elsewhere. In the other 179 pairs neither arm passed cleanly.
The [training-rival gains](same-base-passes.md) were instead from seeds 162
and 163. Do not infer that seeing peers is useless: the high interruption
counts and lack of natural base positives make this a weak test of tactics.
No claim about defense or cooperation follows from these windows.

The three runs took 552.58 CPU seconds in total. The offline recount matched
all six cells. Aggregate SHA256:
`f490435e6db2abf7034290d7982de31620cae4e8ac2c8c6cdf38c28706e8fee5`.

## Reproduce offline

Use the original private [pace-grid archives](pace-grid.md), [adapter inputs](peer-substitution.md)
and prepared JS Home workspace. Use a fresh output directory and one JS worker
at a time. Each rival has a 240 CPU-second allowance. The second command
recomputes the scores and checks the frozen plans, prefix grid and report
hashes without running the simulator again.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_same_base_passes.py tests/test_same_base_transfer.py
just same-base-transfer --out runs/same-base-transfer-local
just same-base-transfer --out runs/same-base-transfer-local --summarize-only
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
