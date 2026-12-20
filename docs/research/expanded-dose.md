# What if the student keeps every original practice draw?

[Original replacement test](expanded-student.md) · [Four additional sources](expanded-teachers.md) · [Imitation learning](../learn/imitation.md)

In R50 the ten-road student practised four more roads by replacing a quarter
of the original examples. It improved on those four but lost five strict
finishes on the development panel. Here the two students start every update
with **exactly the same 240 original draws**. Only the source of the next
60 differs.

## Matched training

| Per update | Rehearse | Diverse |
|---|---:|---:|
| Shared draws, six original roads | 6 × 40 | 6 × 40 |
| Additional draws, original roads | 6 × 10 | 0 |
| Additional draws, four new roads | 0 | 4 × 15 |
| Total | 300 | 300 |

Reproduce the R28 indices and the R50 draw hashes before fitting. Rehearse
samples its additional examples with replacement using a separate generator
seeded with 51,000 plus the training seed. Diverse reuses the exact 60 added
indices from each corresponding R50 update. Both arms train from scratch
with paired seeds 281–283, width 256, normalization from the same 30,332
original examples, Adam at 0.0003 and 1,024 updates. Each receives 307,200
draws, of which 245,760 are identical between arms.

The shared examples still contribute only 80% of a 300-example mean loss.
Preserving their count is not the same as preserving their gradient weight
relative to R28. Compare the two 300-draw arms directly. Comparing either
with R50 also changes batch size and total draws.

## Decision rule

Freeze all six students before scoring. Evaluate each on the original six
roads, the four additions and the ten R29 development directions, 120 starts
in total. Use greedy control on JS `6c631c8`, practice kart 0 and reset 999.
Check rescue counters and replay each finish on the stock simulator. A strict
finish requires zero rescues.

For **each seed**, Diverse must gain more strict development finishes than
it loses against Rehearse, without losing any strict original-road finish.
The four additions measure acquisition separately. All 16 inherited teacher
roads remain excluded from transfer scoring. These development directions
are outside training but known to the research team. The reserve stays closed.

## Results: only seed 283 passed

Diverse gained four strict development finishes and lost two compared with
Rehearse. It also lost a strict finish on an original road. Seed 282 illustrates
why both checks matter: it gained two development finishes but needed a rescue
on `forest_R05`, which Rehearse finished without one.

| Panel | Starts per arm | Finishes, Rehearse → Diverse | Strict finishes | Rescue events |
|---|---:|---:|---:|---:|
| Original six roads | 18 | 15 → 15 | 15 → 14 | 0 → 1 |
| Four additions | 12 | 6 → 9 | 6 → 8 | 6 → 1 |
| Development directions | 30 | 14 → 16 | 13 → 15 | 10 → 18 |

Rescues count events, including multiple events in a failed start. Seed 281
accounted for 11 of the 18 Diverse development rescues. Its `mine_R02` finish
needed two and therefore did not count as strict.

| Seed | Original strict /6 | Added strict /4 | Development strict /10 | Development gains | Development losses | Passed |
|---|---:|---:|---:|---|---|---|
| 281 | 5 → 5 | 2 → 2 | 5 → 4 | None | `china_R02_rvs` | No |
| 282 | 5 → 4 | 2 → 4 | 4 → 6 | `china_R02_rvs`, `mine_R02` | None | No |
| 283 | 5 → 5 | 2 → 2 | 4 → 5 | `mine_R02`, `park_R01` | `china_R02_rvs` | Yes |

The strict counts by development fold, out of six starts each, were 5 → 6,
3 → 3, 5 → 4, 0 → 2 and 0 → 0. Both wins in fold 4 came from `mine_R02`.
The unchanged total on the additions for seed 283 also hides turnover: it
gained `beach_R01` and `mechanic_R01` but lost `gold_R01` and `moonhill_R01`.
Neither arm finished `village_R03` without rescue in any seed.

**Decision:** keep the original reference. The direction of the aggregate
comparison reversed from R50, but the control also changed. R50 scored
17 → 12 strict development finishes at 240 draws; here the comparison is
13 → 15 at 300. Diverse did not surpass the earlier six-road score of 17.
These runs do not establish that lost practice alone caused R50's decline,
or that extra roads improve performance on a genuinely blind panel.

All 120 starts were newly evaluated. The 75 finishes replayed exactly on
stock JS (381,861 commands); 31 starts ended in `noProgress`, seven got stuck
and seven fell. The run used 383.83 CPU seconds including children. Local
summary SHA256:
`850653774f993648f2fd260e0bf4c30f459ac9d46ffd3e15baeb88e4fc47293c`.

## Reproduce offline

Requires the private R50 teacher and student archives, the R28 and R29
registrations, the verified demonstration bank and prepared JS workspace.
Use a fresh output directory, one Torch thread and one JS worker at a time.
The limit is 450 CPU seconds including children.

```bash
just expanded-dose --out runs/expanded-dose-local
just test tests/test_expanded_dose.py tests/test_expanded_student.py
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
