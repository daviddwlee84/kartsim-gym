# Which parts of the road did recovery imitation cover?

[Paired continuation](suffix-imitation.md) · [Handoff collection](student-recovery-coverage.md) · [Distribution shift](../learn/dagger.md)

**Matching the number of target draws did not match their location.** In
particular, neither suffix available to Quarter 282 had a pre-action state
below 2,485 m. No amount of resampling those two suffixes can supply the
opening of the race.

## Reconstruct the inputs

This is a retrospective input audit on `village_R03`, a training road. It is
not a new fit, validation split or race result. Reproduce the ordinary Sixteen
151 tape and three verified R32 handoffs on stock JS `6c631c8`, practice kart
0, reset 999. Require matching commands, time, progress, outcome, prefix hashes
for the handoffs, and byte-identical pre-action states. Exclude each student
prefix and the final observation. Use cumulative episode progress, not a lap
fraction or physical distance from the start line.

Reconstruct R33's quantile matrix for each student (33,000 plus parent seed)
and verify its digest. Each of 256 updates used 40 target draws. For ordinary
rehearsal all 40 came from Sixteen 151's whole demonstration. For suffixes,
20 came from each of the other two students' verified teacher continuations,
regardless of length. All reported counts are from those exact draws, not an
estimate based on trajectory lengths.

## Results

Each entry is ordinary / suffix, out of 10,240 target draws per arm. Intervals
are left-closed. All underflow and overflow counts were zero.

| Progress (m) | 281 | 282 | 283 |
|---|---:|---:|---:|
| 0–500 | 1,001 / 139 | 990 / 0 | 967 / 125 |
| 500–1,000 | 829 / 472 | 785 / 0 | 790 / 477 |
| 1,000–1,500 | 1,018 / 533 | 1,019 / 0 | 1,013 / 500 |
| 1,500–2,000 | 847 / 469 | 875 / 0 | 907 / 521 |
| 2,000–2,500 | 990 / 525 | 992 / 28 | 1,012 / 597 |
| 2,500–3,000 | 1,114 / 1,248 | 1,121 / 1,581 | 1,130 / 1,458 |
| 3,000–3,500 | 849 / 1,260 | 874 / 1,588 | 840 / 1,222 |
| 3,500–4,000 | 1,047 / 1,547 | 995 / 1,911 | 1,027 / 1,499 |
| 4,000–4,500 | 2,075 / 3,352 | 2,085 / 4,200 | 2,067 / 3,135 |
| 4,500–5,000 | 470 / 695 | 504 / 932 | 487 / 706 |

The three available teacher suffixes started no lower than 2,485.17 m (281),
343.79 m (282) and 2,672.44 m (283). The 282 student could not use its own
suffix, leaving just 14 available states in the 2,000–2,500 m band and none
below it. The other two students had some early examples, but none of the
three banks included the very start. These are omissions from **continuation**
training, not from the original R31 training.

Progress is only one dimension of a driving state. These distributions cannot
explain any individual failure. A follow-up should preserve ordinary examples
in unsupported bands and compare equal progress-band counts before attributing
a difference to recovery labels.

## Reproduce offline

Use the private R32 and R33 archives and their source inputs. One local JS
worker used 14.22 CPU seconds against an 80-second allowance. Reference
summary SHA256: `fc61375743b560fe7372b31d5bc39634614707eac660bbaa6958f9c32e55ba23`.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_suffix_coverage.py
just suffix-coverage --out runs/suffix-coverage-local
```

<!-- related-lessons:begin -->
## Related lessons

- [06 · DAgger](../learn/dagger.md)
<!-- related-lessons:end -->
