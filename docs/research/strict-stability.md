# Does a repeated gain survive a kart change?

[Cross-seed audit](strict-retention.md) · [Rescue costs](rescue-incentive.md) · [Measuring rescues](recovery-rescues.md)

**The higher-cost drivers finished China R04 reverse without a rescue in all
nine seed–kart combinations. The advantage over the control did not repeat at
the original threshold.** The control also finished on two of three seeds on
each new kart, compared with none on the practice kart.

## Select before switching karts

Use all 59 directions from the archived R22 score grid to select every direction
with at least two same-sign changes and no opposing change on the practice kart.
This selected one gain and two losses. Keep the same six final Eight 143
continuations (seeds 221–223; original 2.5 metre versus 10 metre rescue cost).
No training, changes to inference, new roads or reserve access. These three
directions were selected on earlier outcomes, not sampled to estimate coverage.

For each of karts 83 and 1398, count a repeated effect only if at least two
seed pairs change in the original direction and none change against it. Require
this on both karts. A strict finish means crossing the line with no automatic
section rescue. Ties are not changes.

## Results

Each cell is **original cost → higher cost**, out of three training seeds.

| Direction | Practice | Kart 83 | Kart 1398 |
|---|---:|---:|---:|
| `china_R04_rvs` | 0 → 3 | 2 → 3 | 2 → 3 |
| `brodi_R02` | 2 → 0 | 0 → 0 | 1 → 0 |
| `wkc_R07` | 3 → 1 | 3 → 3 | 3 → 3 |

None of the three changes repeated at the specified threshold. On China R04
reverse only seed 221 gained on kart 83, and only 222 on 1398.

### Could the original change repeat on each new kart?

Given `c` strict finishes among the three original-cost continuations,
at most `3 − c` pairs can gain and at most `c` can lose. Each cell below
shows the maximum and observed counts in the practice kart's direction
of change. No pair changed in the opposite direction on either new kart.

| Direction | Original change | Kart 83: max / observed | Kart 1398: max / observed |
|---|---|---:|---:|
| `china_R04_rvs` | Gain | 1 / 1 | 1 / 1 |
| `brodi_R02` | Loss | 0 / 0 | 1 / 1 |
| `wkc_R07` | Loss | 3 / 0 | 3 / 0 |

Given those control results, China and Brodi could never reach two such
changes on either kart. WKC could on both, but lost no finishes. These
bounds leave the original rule unchanged and do not establish equivalence.

Across the two new karts only, 10 pairs finished strictly under both costs,
1 under the original cost only, 2 under the higher cost only and 5 under
neither (11/18 → 12/18). These 18 comparisons reuse the same six policies
on three directions selected from prior results. They cannot establish
coverage on new roads.

### Verification across all three karts

All 18 practice controls matched the archived outcomes, terminal progress,
times and decision counts. For finishes, archived actions and rescue counts
also matched. All 36 additional starts were kept. The observer recorded **no
rescues in any of the 54 starts**, including the 13 `noProgress` and nine
`stuck` endings. All 32 finishes replayed on the stock JS server with identical
commands, times, progress and outcomes. This was not a test of recovery after
a rescue, and the original broad [training decision](rescue-incentive.md) stands.

## Reproduce offline

Use JS at KartSim `6c631c8`, official start seed 999, the original R22 exports
and scores, the [retention recount](strict-retention.md) in `runs/r23-retention`,
and the prepared fold workspace and stock kart profiles. The private observer
checks the actual kart ID and changes in `car.rescues` at physics ticks. Use a
fresh output directory and keep the local bundle and tapes private.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_strict_stability.py tests/test_recovery_rescues.py
just strict-stability --out runs/strict-stability-local
```

One worker at a time used 205.14 CPU seconds (360 s allowance). The 54 actor
runs covered 211,426 decisions and 422,833 physics ticks, excluding the stock
replays. The original summary SHA256 was
`bfd6f8c10f7f864c32ba02130eb79059396a22d833656ced899f15bce9622a3c`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
