# Can amplifying rival scores change acceleration?

[Evaluation](../learn/evaluation.md) · [R96 inputs](rival-lift-logits.md) · [R97 decomposition](rival-margin-source.md)

**R99 · 2026-12-26 · Negative.** All eight settings kept Forward on every
normal and lift input. At 8×, scaling the full adapter changed other commands
in every normal approach. Keep the original policy.

## Frozen comparison

**Evidence scope for R99–R108.** The archived plan digests match the local
plans. These checks establish consistency; file timestamps and hashes alone
cannot independently establish when the plans were fixed. R100–R105 reuse
the same approaches and controls. Their repeated comparisons diagnose
specific changes on that panel and supply no independent replications.

Use all 13 eligible approaches from R96 on familiar `village_R01`. R79 Set
seed 41, Home expert, reset 999, practice karts, JS `6c631c8`, collision and
slipstream on, catchup off. Keep offsets 1–15, truncated before either kart
hits or receives rescue in either branch. No new simulation, training,
upstream lookup or reserve data. R96/R97 hashes bind the plans and scores.

For full scores F, solo B and unchanged mask with zero peer measurements P,
rank every action in each of the five heads again at scale s:

- Full: `B + s * (F - B)`. This scales ego-dependent corrections too.
- Measurement: `P + s * (F - P)`. This uses the entire peer matrix.

Use float64 on stored scores; first index wins ties. Both 1× reconstructions
matched scores exactly and all original choices at 184 offsets × two ego
histories × two peer matrices, including the swapped inputs. Compare the
factual normal and lift branches against the recorded command. A lift-only
change requires that head to stay unchanged on normal at the same offset.
As a control, require the same new winner when swapping peer matrices on
each fixed ego history (`both_egos`); this reproduced all lift-only hits.

The registered gate requires **one common mode and scale** with lift-only
acceleration switches in at least two slots per size and zero normal
acceleration switches anywhere. Each event is one size–slot approach;
offsets within it are dependent. These starts share a road and model.

| Karts | Events | Paired offsets | Lift-only acceleration (events; offsets) | Normal acceleration changes (events; offsets) |
|---|---:|---:|---:|---:|
| 3 | 2 | 26 | 0; 0 | 0; 0 |
| 5 | 4 | 56 | 0; 0 | 0; 0 |
| 8 | 7 | 102 | 0; 0 | 0; 0 |

The zeros hold separately for every setting. The smallest Forward lead
over either alternative includes both swapped controls, in logit units.
Other columns count **events; offsets** out of **13; 184** with any changed
head, deduplicated within each column. A lift-only head may coincide with
a different changed head on normal.

| Mode | Scale | Min lead | Normal | Lift | Lift-only heads |
|---|---:|---:|---:|---:|---:|
| Full | 1 | 6.2360 | 0; 0 | 0; 0 | 0; 0 |
| Full | 2 | 6.2363 | 12; 39 | 12; 40 | 1; 1 |
| Full | 4 | 6.2369 | 13; 97 | 13; 98 | 2; 2 |
| Full | 8 | 6.2382 | 13; 137 | 13; 137 | 1; 1 |
| Measurement | 1 | 6.2360 | 0; 0 | 0; 0 | 0; 0 |
| Measurement | 2 | 6.2352 | 9; 10 | 9; 12 | 2; 2 |
| Measurement | 4 | 6.2334 | 10; 22 | 10; 22 | 0; 0 |
| Measurement | 8 | 6.2300 | 11; 48 | 11; 50 | 1; 2 |

At 8× the normal steering, drift, booster and exceed heads changed at
87, 9, 46 and 53 offsets for Full; 17, 4, 10 and 23 for Measurement.
Both lift-only Measurement switches at 8× were steering in one three-kart
approach. No setting gave lift-only changes across all three grid sizes.

## Interpretation and next test

The changed commands were never executed. Later states could diverge after
the first change. These data cannot determine safety, overtaking or whether
coasting helps. Before training, cross normal/lift with unchanged control
or four decisions of focal coasting starting at offset 1. Resume live control,
measure focal contact incidence, rescue and progress on a shared 32-decision
clock, and count interruptions as failures. Require fewer lift contacts in
each size, no new normal contacts or rescues and no mean progress loss per
size and branch. This is a proposed intervention on known starts.

## Reproduce offline

Place the private `plan.json` and `summary.json` from each of
`rival-lift-logits-r96` and `rival-margin-source-r97` under its original folder
name in `runs/scale-inputs/`. Use a fresh output folder for each invocation.

```bash
just rival-residual-scale --archive runs/scale-inputs --out runs/rival-residual-scale-local
just test tests/test_rival_residual_scale.py
```

Two local CPU runs took 0.022 and 0.020 s inside the script. Both summaries
had SHA256 `7c9e3ba9eaebd182ac1863d880bac42954e0f0ccaeb7357e9371a415d294f4b1`.
The summary retains per-grid counts and per-slot offsets for each head.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
