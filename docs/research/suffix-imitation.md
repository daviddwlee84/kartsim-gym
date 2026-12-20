# Can a student learn from another driver's recovery?

[Verified handoffs](student-recovery-coverage.md) · [Starting students](auxiliary-weight.md) · [Distribution shift](../learn/dagger.md)

## Paired continuation

The R32 handoffs admitted three teacher suffixes on `village_R03`. Here the
question is whether those labels help a student drive **without a handoff**.
All six roads are training sources, not unseen layouts. No student gets the
suffix generated from its own prefix.

| Frozen R31 parent | Other students supplying suffixes | Available suffix decisions |
|---|---|---:|
| Quarter 281 | 282 and 283 | 3,637 + 1,902 |
| Quarter 282 | 281 and 283 | 2,103 + 1,902 |
| Quarter 283 | 281 and 282 | 2,103 + 3,637 |

Check the R32 summary, plan, frozen prefixes, original commands and demo
hashes. Recompute Sixteen 151's teacher logits and match the recorded greedy
commands. Discard the student prefix from the training labels. These are
successful continuations, not a representative sample of all twelve attempts.

Clone each R31 width-256 state student twice. Keep its normalization and critic
fixed and use fresh Adam at 0.0001 for 256 actor updates. Use a common random
quantile matrix per pair (seed 33,000 plus parent seed). Each update draws 240
examples with replacement:

- The same 200 examples come from the other five roads, 40 per road.
- Ordinary rehearsal uses 40 examples from the original 3,839-step target
  demonstration. Suffix imitation uses 20 from each of two verified suffixes.
- Keep the [quarter-weight loss](auxiliary-weight.md) in both arms. This
  matches the 10,240 target draws and 51,200 other-road draws per fit. It does
  not match the distribution of progress, steering choices or states visited.

## Autonomous evaluation

Freeze all six final exports before scoring. Drive greedily from the official
start, JS `6c631c8`, practice kart 0 and reset 999. There is no teacher access
or recorded input at evaluation. Check actual rescue events on all 36 starts.
For every finish require stock JS replay with identical actions, time, progress
and outcome. A strict finish must also have zero rescues.

The suffix arm must gain a strict target finish over its paired ordinary
control **and** retain every other strict control finish, in all three pairs.
The starting parent is a separate reference. Compare target KL only on the
original demonstration; this favors the ordinary arm's training distribution
and cannot replace the driving criterion.

## Results

**No pair passed.** The only target finish, Suffix 283 in 129.008 s, used one
automatic rescue. Neither recipe finished `village_R03` without rescue. On the
other five roads strict finishes fell from 15/15 to 13/15.

| Seed | Target: ordinary → suffix | Target rescues | Other five strict | Strict loss vs ordinary |
|---|---|---:|---:|---|
| 281 | noProgress → noProgress | 0 → 0 | 5 → 4 | `village_R04` |
| 282 | noProgress → noProgress | 0 → 1 | 5 → 5 | None |
| 283 | noProgress → 129.008 s | 0 → 1 | 5 → 4 | `desert_R02` |

Across all six roads the standard counts were 15/18 → 14/18, and strict
counts were 15/18 → 13/18. Both arms regained `forest_R02` for seed 282
relative to the frozen parent. The two strict losses above were also losses
relative to the corresponding parent. There were 29 finishes and seven
`noProgress` outcomes in 175,967 decisions. All 153,752 finishing commands
replayed on stock JS.

On the original target demonstration, joint misses out of 3,839 decisions
were 1,089 → 1,148, 1,078 → 1,231 and 1,063 → 1,174 respectively. The
replacement removed the original target examples entirely. The suffix bank
also omits the start of each race and excludes all unsuccessful handoffs.
This comparison does not establish that adding recovery examples while
retaining ordinary examples would hurt. Keep ordinary rehearsal as the
reference; do not promote the replacement recipe.

The run used 245.59 CPU seconds including children. Summary SHA256:
`f446debbd0eec325ad928d0b73be6664ae8b5a50153c13124d9862119a8a547d`.

## Reproduce offline

Use the private R31 and R32 archives, the six demonstration inputs and a
prepared JS workspace. Use a fresh output directory, one Torch thread and one
worker. The budget is 390 CPU seconds including child processes.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_suffix_imitation.py tests/test_student_recovery_coverage.py
just suffix-imitation --out runs/suffix-imitation-local
```

<!-- related-lessons:begin -->
## Related lessons

- [06 · DAgger](../learn/dagger.md)
<!-- related-lessons:end -->
