# Does matching road progress make recovery examples more useful?

[Exposure audit](suffix-coverage.md) · [Original suffix comparison](suffix-imitation.md) · [Distribution shift](../learn/dagger.md)

## What changes

The [R33 suffix arm](suffix-imitation.md) replaced the entire target block.
For Quarter 282 that left no examples below 2,000 m. This comparison preserves
the ordinary arm's progress band for **every** draw. All six roads are training
sources. It does not test transfer to an unfamiliar layout.

1. Verify the R31 parent exports, the R32 teacher suffixes and the R33
   training and coverage reports. Replay the ordinary target demonstration
   and all three successful handoffs. Check pre-action state bytes and the
   progress histogram against the [archived audit](suffix-coverage.md).
2. Reconstruct the original draw matrix (Torch seed 33,000 plus parent seed)
   and match its digest. The first 200 draws per update are identical across
   arms, covering the other five roads. For each of the remaining 40 draws,
   look up the ordinary example's pre-action progress in the same left-closed
   500 m bands, retaining underflow and overflow.
3. Exclude the current student's own handoff. Within the requested band,
   sample uniformly with replacement from the pooled eligible rows of the
   other two suffixes (NumPy seed 34,000 plus parent seed). If the band is
   empty, keep the exact original example. Replace state and label together.
   This is not equal weighting of the two donors. Matching a 500 m band does
   not guarantee the same speed, lateral position or exact opening states.

## Driving test

For each [R31 quarter-weight student](auxiliary-weight.md), seeds 281–283,
clone the same width-256 actor and keep its normalization and critic fixed.
Use fresh Adam at 0.0001, the same quarter-weight loss, 256 updates and 240
examples per batch. Each fit uses 10,240 target draws and 51,200 other draws.
Require the ordinary arm to reproduce the R33 tensors and all 18 race records.

Freeze all six exports before autonomous greedy evaluation. Use JS `6c631c8`,
practice kart 0, reset 999 and official starts. No handoff or tape input is
available during evaluation. Verify actual rescue counts and stock-replay each
finish with matching commands, outcome, progress and time. A strict finish
requires zero rescues. To pass, **every** matched actor must gain a strict
`village_R03` finish over its ordinary control without losing a strict finish
on any of the other five roads.

## Results

**No pair passed.** All six target starts failed. On the other five roads,
ordinary rehearsal finished 15/15 without rescue and progress matching
finished 14/15. The loss was `village_R04` for seed 283.

| Seed | Target draws replaced | Original draws kept | Target outcome, ordinary → matched | Other roads strict /5 |
|---|---:|---:|---|---:|
| 281 | 10,240 | 0 | noProgress → stuck | 5 → 5 |
| 282 | 6,571 | 3,669 | noProgress → noProgress | 5 → 5 |
| 283 | 10,240 | 0 | noProgress → noProgress | 5 → 4 |

For 282 all 3,669 original draws below 2,000 m were retained because neither
eligible donor covered those bands. For 281 and 283 every requested band had
at least one eligible row. **That does not mean the very start was covered.**
The earliest eligible suffix for those students began at 343.79 m, still in
the first 500 m band. The procedure controls coarse progress, not the exact
state distribution. It neither proves nor rules out a role for missing starts.

The 36 races used 174,051 decisions: 29 finishes, six `noProgress` and one
`stuck`. All 154,605 finishing commands replayed, with no assisted finishes.
The R33 control weights and all 18 control records matched. Compared with
[unmatched replacement](suffix-imitation.md), the matched arm finished one
more other-road start strictly, but still gained no strict target finish.
Keep ordinary rehearsal as the reference. The run used 272.48 CPU seconds
including children. Summary SHA256:
`09e3055ec3587b83d8b48164564a771b3de0d48398d555f30d0425d765af8cf6`.

## Reproduce offline

Requires the private R31–R33 inputs, including `runs/suffix-imitation-r33`,
`runs/suffix-coverage-r33`, `runs/student-recovery-coverage-r32`, their teacher
archives and the prepared fold workspace. One worker, one Torch thread, 420
CPU seconds including child processes. Use a fresh output directory.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_progress_matched_suffix.py tests/test_suffix_coverage.py tests/test_suffix_imitation.py
just progress-matched-suffix --out runs/progress-matched-suffix-local
```

<!-- related-lessons:begin -->
## Related lessons

- [06 · DAgger](../learn/dagger.md)
<!-- related-lessons:end -->
