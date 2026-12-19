# Can one swapped command reverse a finish?

[Equal exposure](equal-exposure.md) · [Source scale](source-scale.md) · [Live feedback vs replay](recovery-transfer.md)

Use `just exposure-drift` to test whether a command matters to a particular
**continuation policy**. On China R09, substituting R17's opening command cost
R15 its finish. Giving R17 the successful driver's opener did not rescue it.
These are different questions, even at exactly the same starting state.

## How to isolate the first difference

1. Reproduce both deterministic drivers from the official start. Use the final
   exported actors, not Home-selected checkpoints. R15 Sixteen (128 rounds,
   5,242,880 decisions) and R17 Sixteen Long (256 rounds, 10,485,760 decisions)
   trained **separately from scratch** on the same sixteen roads with seed 153.
   R17 did not resume R15. China R09 is a previously scored code-5 development
   road selected for this loss, not a new test or a training intervention.
2. Compare flat command IDs from index zero. Require byte-identical observations
   through the first disagreement and identical commands strictly before it.
   Here the first observation matched and the common command prefix was empty.
   R15 chose `39` (forward + exceed); R17 chose `14` (right + forward + drift).
   The commands are requests, not evidence that a boost or drift activated.
3. At that index, substitute the other driver's command for **one decision** in
   each direction. Check the donor's observation history through release, then
   give the recipient its own live observations, not its old action sequence.
   The primary test is a change in finish status relative to that recipient's
   autonomous control. A different failure label alone does not pass.
4. Repeat with the predeclared eight-decision window as a secondary check only.
   All eight original commands differed between drivers. Do not search for a
   better window after seeing the outcomes.

## Read the paired outcomes

Only the first two rows are autonomous scores. Progress is the simulator's
terminal progress in metres (rounded here), not peak distance or time.

| Live driver | Commands supplied | Outcome | Decisions | Progress (m) |
|---|---|---|---:|---:|
| R15 | None | Finished in 292.112 s | 9,129 | 14,308.174 |
| R17 | None | `noProgress` | 6,360 | 9,612.836 |
| R15 | R17 × 1 | `noProgress` | 7,380 | 11,346.034 |
| R17 | R15 × 1 | `stuck` | 6,354 | 9,559.797 |
| R15 | R17 × 8 | `noProgress` | 5,955 | 9,099.956 |
| R17 | R15 × 8 | `noProgress` | 6,272 | 9,612.836 |

The earliest possible disagreement was consequential **for R15**. The reverse
intervention changed R17's failure mode but not its finish status. Neither
window explains why the two training schedules produced different drivers.
The single command changes several heads together, and later feedback can
amplify the perturbation. Do not infer a bad steering head, a specific failure
corner, or a general effect of training longer from one selected pair. A test
of individual heads would need a new protocol; stop here rather than count
assisted attempts as additional driver scores.

## Reproduce offline

Use the existing Torch environment, local Node and KartSim checkout at
`6c631c8ca1c8ad5986823602b1b5da181052a9e4`. Required private inputs:

- `runs/fold-screen-a/workspace` (JS, `china_R09` only, practice kart, evaluation seed 999);
- `runs/r15-scale-a/out/seed-153` and `runs/r17-exposure-a/out/seed-153`;
- `runs/r15-score/seed-153` and `runs/r17-score/seed-153`, including R15's successful action file.

```bash
export UV_OFFLINE=1 UV_NO_SYNC=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_exposure_drift.py -q
just exposure-drift --out runs/exposure-drift-reproduction
```

Choose a fresh output directory. The script verifies pinned score summaries,
plans, rows, manifests, final checkpoint and actor hashes, the JS bundle and
local assets. It loads only the flat actors with `weights_only=True`.
`plan.json` is frozen before driving; `fork.json` records the observation hash
and commands before intervention. The measured plan SHA-256 was
`ecf342e6992a29ab21b809256957605ddf3efa14e4a60d36877ed1a3eddd5efd`.

Compare `summary.json` against both original outcomes, times (including null),
exact progress and decision counts. R15 also reproduced its archived file byte
for byte. R17 had no archived failure commands to compare. The only finish
replayed with all 9,129 commands and the same terminal values. The two controls,
four interventions and one replay used **23.42 CPU seconds** including child
processes (145 s cap), 23.84 s elapsed inside the runner, one JS worker at a
time. No training, additional roads or independent replications were involved.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
