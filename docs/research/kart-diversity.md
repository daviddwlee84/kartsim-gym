# Does mixed-kart training transfer to other karts?

[Kart-swap audit](strict-stability.md) · [Zero-rescue coverage](rescue-coverage.md) · [Research queue](research-queue.md)

**Keep practice-only as the control.** On the two held-out karts, adding
kart 354 increased standard finishes from 30/90 to 32/90 but reduced zero-rescue
finishes from 26/90 to 25/90. Only seed 242 passed the paired rule.

## Paired training contract

Start every continuation from the final Eight 143 tensor export, SHA256
`3e5e2cbb91a96725500922e658cf0287a58e5e41fa7d7c7f140147b85a357c28`.
Keep the eight original training roads. For each seed 241, 242 and 243, run
16 JS workers in two full road cycles, four slots per worker. Practice uses
kart 0 in both cycles; mixed uses 0 then 354. The observer checks the actual
kart ID on every training decision and records the first use of each slot.
It changes no action or reward. Karts 83 and 1398 are absent from training.
These are model-held-out profiles, not karts unknown to the researchers.

Use KartSim `6c631c8`, the base preset, 32 rounds of 256 rollout decisions,
four epochs, minibatches of 1,024, Adam learning rate 0.0001, entropy 0.01,
no KL early stop and a single inference thread. Each arm has 524,288 learner
decisions, 65,536 per road, plus 9,600 warm-up decisions. Mixed halves practice
exposure per road rather than adding compute. Evaluate the final actors, not
Home-selected snapshots. A one-round smoke is excluded from all scores.

## Freeze the evaluation before driving

Use the revised five development folds. For each fold in order, take one
unused road proxy for each catalog code 2, 3 and 4, minimizing the SHA256 of
`r24:` followed by the direction ID. Check the complete ordered result against
the registered 15 directions. No training overlap, code 5–6 or reserve access.
Repeated development roads cannot establish blind generalization.

Run every actor on every direction with practice kart 0 and held-out karts
83 and 1398. Keep greedy actions, JS official reset seed 999 and the original
physics. For each of 90 starts per training seed, check the kart identity,
physics clock and rescue counter before auto-reset, including failures.
Verify every finish with an uninstrumented JS replay matching the full action
sequence, time, outcome and terminal progress. Standard finishes may include
automatic section rescues; strict finishes may not. A missing race invalidates
the grid. Count gains and losses against the paired practice-only continuation.

For each seed require more strict finishes over both held-out karts combined,
no decrease on either one separately, and no loss of strict or standard
practice finishes. All three seeds must pass. This is a coverage test, not
a test of explicit kart identification, collision recovery or peak pace.

## Results

Each cell compares **practice-only → mixed** on the same directions. The first
three columns count strict finishes. A tie in total finishes can hide changes
in the successful roads.

| Seed | Practice /15 | 83 /15 | 1398 /15 | Held-out strict /30 | Gate |
|---|---:|---:|---:|---:|---|
| 241 | 3 → 5 | 4 → 4 | 6 → 2 | 10 → 6 | Failed |
| 242 | 5 → 5 | 4 → 6 | 4 → 5 | 8 → 11 | Passed |
| 243 | 4 → 5 | 4 → 4 | 4 → 4 | 8 → 8 | Failed |

| Kart | Standard /45 | Strict /45 | Strict gains / losses | Rescue events |
|---|---:|---:|---:|---:|
| Practice | 15 → 17 | 12 → 15 | 7 / 4 | 20 → 28 |
| 83 | 14 → 19 | 12 → 14 | 7 / 5 | 22 → 19 |
| 1398 | 16 → 13 | 14 → 11 | 4 / 7 | 13 → 29 |

Rescue events include nonfinishers. Among held-out finishes, four practice-only
and seven mixed finishes involved automatic rescues. Kart 83 gained `xyy_R01`
in every seed, but 1398 lost four strict finishes in seed 241 alone. This does
not support a uniform improvement. Practice-only retained 18 and mixed retained 15 of 24 possible
held-out parent successes (eight per seed), so the single net
loss also hides turnover. These are repeated directions, not 90 new roads.

All six actors passed the fleet and budget checks, with 3,145,728 learner
decisions plus 57,600 warm-up decisions. The 270 starts covered 834,075
decisions: 94 finishes, 111 `noProgress`, 34 `stuck` and 31 `fell`. Every
finish replayed on the stock JS worker (502,865 actions). Three local scoring
runs used 906.05 CPU seconds; the separate parent took 145.56. Two initial
remote launches stalled before training during directory setup and were
stopped. A bounded transfer check succeeded. Successful CPU jobs for seeds
241–243 took 492.7, 455.8 and 547.1 seconds including transfer, with partial
overlap. A second aggregation matched the report byte for byte (SHA256
`1a2a4645f03b8fef0507e3b2129939a0f5eec0247e4aef7a7a23fdad844dbc85`).

The [same-actor recount](kart-consistency.md) asks a separate question:
which directions did each frozen driver finish on every kart?

## Frozen parent (supplementary)

The original Eight 143 is a single reference, not a fourth training pair.
Its 45 starts are separate from the 270 continuation starts. It finished
without a rescue on four of the 15 directions on each kart, but only
`wkc_R01` and `china_R12` were shared across all three. Report the specific
gains and losses against the parent as well as the primary paired comparison.

| Kart | Standard / 15 | Strict / 15 | Rescue events across all starts |
|---|---:|---:|---:|
| Practice | 4 | 4 | 7 |
| 83 | 5 | 4 | 7 |
| 1398 | 4 | 4 | 1 |

## Reproduce offline

Prepare the eight training tracks and kart profiles 0 and 354 before training.
Use a trusted parent tensor export. Scoring needs the frozen fold workspace,
the matching local compiler and full profile cache from the kart-swap audit.
The temporary training bundles must stay private. Transfer only the plan, pair
report and per-arm actor, manifest, summary and fleet records for scoring.
Use fresh output directories; allow up to 600 CPU seconds per evaluation seed.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_kart_diversity.py
just kart-diversity-score --baseline --study "$EIGHT_143" --out runs/kart-parent
for seed in 241 242 243; do
  just kart-diversity --parent "$EIGHT_143" --seed "$seed" --out "runs/karts/seed-$seed"
  just kart-diversity-score --study "runs/karts/seed-$seed" --out "runs/kart-scores/seed-$seed"
done
just kart-diversity-score --study runs/kart-scores --aggregate --parent-scores runs/kart-parent --out runs/kart-report
```

The raw training bundle digest includes an esbuild entry-path comment. Record
it and compare a second digest with just that unique comment normalized. The
observer and stock server must match across all runs. The profile comparison
checks item IDs plus forward acceleration, drag and steering constraint; it
does not certify equivalence of all other handling parameters.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
