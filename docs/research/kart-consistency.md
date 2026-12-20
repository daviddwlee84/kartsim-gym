# Which roads can one driver finish across karts?

[Mixed-kart training](kart-diversity.md) · [Paired effects across seeds](strict-retention.md) · [Research queue](research-queue.md)

**No single continuation finished more than 3 of 15 directions on all three
karts without an automatic rescue.** The mixed arm improved the three-kart
intersection in two seeds but reduced it in one. Its intersection across the
two held-out karts was unchanged in total. This supplementary audit does not
reverse the [original training decision](kart-diversity.md#results).

## Count the same direction for the same actor

Keep the R24 registrations, final actors, stock JS conditions and official
reset seed 999. For each actor and kart, collect the directions finished with
zero automatic section rescues. Nonfinishers and assisted finishes never enter
the sets. Compare three different questions, all with the same 15 directions:

- **All three:** does this actor finish the same direction on practice, 83 and 1398?
- **Both held out:** does it finish on both 83 and 1398, regardless of practice?
- **Any:** does it finish on at least one of the three? This union is not a
  guarantee that a driver can handle an arbitrary kart.

Never pool checkpoints before intersecting. The parent contributes 45 original
starts once, separately from the 270 continuation starts. These are the same
development trajectories, not extra replications or sealed roads.

## Results

Arrows compare the practice-only continuation to the continuation trained on
practice and 354. The parent is the original Eight 143, not a fourth pair.

| Actor or seed | All three /15 | Both held out /15 | Any /15 |
|---|---:|---:|---:|
| Parent | 2 | 3 | 6 |
| 241 | 3 → 2 | 4 → 2 | 6 → 6 |
| 242 | 2 → 3 | 3 → 4 | 6 → 7 |
| 243 | 1 → 3 | 2 → 3 | 7 → 5 |
| Paired seed-direction cells | 6 → 8 /45 | 9 → 9 /45 | 19 → 18 /45 |

The all-three set lost `factory_R02` in 241. In 242 it gained `china_R02_rvs`
and `china_R12` but lost `china_R04_rvs`. In 243 it gained `china_R12` and
`xyy_R01` with no loss. The mixed arm finished `china_R12` and `wkc_R01`
on every kart in every seed, but the parent already did so on both directions.

The denominator matters. Seed 243 improved from one to three directions on
all karts while shrinking from seven to five on any kart. Counting only the
intersection hides that reduction in breadth. No new policy or vehicle
adaptation mechanism was tested here.

## Reproduce offline

Use the frozen R24 report in `runs/r24-report`, `runs/r24-baseline` and the
three `runs/r24-score/seed-*` directories, including their counter logs and
verified finish tapes. Use a new output directory. This is a saved-record
recount, with no new training or simulator starts.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_kart_consistency.py tests/test_kart_diversity.py
just kart-consistency --out runs/kart-consistency-local
```

The report digest binds the baseline and three source summaries. The recount
checks plans, kart grids, counter logs, finish tapes and the original paired
scores before computing each intersection. Two runs produced byte-identical
summaries, SHA256 `93a1812cad21e1d17a69e913ceab536ed5071dc95fb78e16c4358631ca2e3336`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
