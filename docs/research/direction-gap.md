# Do reverse roads fail at the start?

[First drives](fold-drive.md) · [Contact method](contact-response.md) · [Research log](../index.md)

**Only on `ice_I01_rvs` by KartSim's 200 m start check.** Both frozen drivers
failed all seven reverse roads, but each passed 200 m on six. On the same seven
roads forward, the parent finished 0/7 and Control 101 finished 1/7 (`village_I02`,
145.008 s). Comparing against 14/52 forward finishes across the full panel
changes the road mix. In 13 of 14 matched driver–road pairs, **both directions
failed**.

## What happened before termination?

A start DNF never reached 200 m of episode progress. The peak classification
agreed with JS `start_s` on 28/28 starts. Even both Ice failures cleared 100 m;
they were not failures to move. The other 12 reverse DNFs and all 13 forward
DNFs occurred after reaching 200 m. Reverse outcomes were 13 `noProgress` and
one `stuck` (Village parent); forward DNFs were seven `noProgress`, four `fell`
and two `stuck`.

Cells show **peak m (peak / direction's KRL1 lap length) / first slow contact m**.
Use the maximum over all steps including terminal progress, but only nonterminal
post-step wall observations with absolute forward speed below 20 km/h. The
terminal observation belongs to the next reset.

| Road | Parent forward | Parent reverse | Control 101 forward | Control 101 reverse |
|---|---:|---:|---:|---:|
| `china_R01` | 2442.50 (0.679) / 698.08 | 2946.38 (0.821) / 14.61 | 2981.39 (0.829) / 966.17 | 2946.36 (0.821) / 1536.90 |
| `china_R02` | 2865.87 (0.606) / 1483.56 | 2865.25 (0.606) / 543.27 | 2879.39 (0.609) / 2878.68 | 2865.10 (0.606) / 531.44 |
| `china_R03` | 573.74 (0.173) / 448.52 | 454.39 (0.137) / 14.82 | 2709.56 (0.817) / 448.02 | 2665.71 (0.806) / 2665.45 |
| `china_R04` | 675.82 (0.149) / 675.81 | 699.90 (0.155) / 376.75 | 1787.67 (0.393) / 687.60 | 5200.29 (1.149) / 19.20 |
| `fairy_R02` | 887.66 (0.282) / 295.76 | 568.45 (0.178) / 295.60 | 297.32 (0.094) / 296.29 | 496.36 (0.156) / 296.03 |
| `ice_I01` | 1528.70 (0.648) / 1516.14 | 194.56 (0.074) / 49.61 | 609.34 (0.258) / 607.24 | 194.59 (0.074) / 193.03 |
| `village_I02` | 1668.22 (0.949) / 429.62 | 446.52 (0.254) / 427.95 | 5739.50 (3.266) / 436.03 | 3505.80 (1.995) / 436.40 |

All 28 runs had a slow contact, including the finish. First contact progress was
below 200 m in 5/14 reverse versus 0/14 forward runs. Three of those five still
cleared 200 m. Control 101 hit a wall slowly at 19.20 m on reverse China R04
yet reached 5200.29 m. First contact alone does not identify the fatal event.

## Where the evidence stops

The lap ratio is a scale for cumulative route progress, **not** race completion,
physical distance driven or a shared location. Ice headers differ (2359.13 m
forward, 2640.50 m reverse). Branches can rescale section progress. Only Village
logged JS shortcut choices: preferred entries / choices were 0/2 forward and
0/2 reverse for the parent, 1/7 and 1/5 for Control 101. These are episode totals,
not timestamps or proof of wrong turns. No logged choice elsewhere does not
exclude route ambiguity.

**Gate: reproduction and start classification pass; attribution remains open.**
Do not prioritize a general reverse launch fix. Before claiming a shared obstacle
on China R02 or a wrong turn on Village, align poses and route sections and test
a matched intervention on these exposed roads. Two related policies on seven
selected pairs do not estimate a population direction effect.

## Reproduce

Use the [fold-drive](fold-drive.md) local artifacts unchanged. Pair each `_rvs`
with its exact base ID, not another road in the same proxy. This is an exposed
development diagnostic, not a new split. No training, reserve access or retries.
One deterministic official JS start per driver and direction, stock 0, seed 999,
KartSim `6c631c8`, one Torch thread, 33.45 s local wall time.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just direction-gap --out runs/direction-gap-a
just test tests/test_direction_gap.py -q
```

The script checks SHA-256 for the fold plan and rows, screen, JS bundle, paired
track files, eight-road parent (`36b5a5e11e98`) and seed-101 control export
(`19361c83f6e5`) before driving. All 28 previous rows matched exactly, including
outcome, decisions, terminal progress, time and the sole finish's action-file
hash. The new `plan.json` and `rows.json` retain the protocol and unrounded values.
