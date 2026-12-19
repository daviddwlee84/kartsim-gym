# Does a driver finish after a steering error?

[Evaluation](../learn/evaluation.md) · [Recovery](../learn/recovery.md) · [Research log](../index.md)

**Measured on development conditions.** The eight-track driver finished 17/30
forced races versus 9/30 for the home specialist. Six of the eight extra finishes
came from `china_R07`, where the eight-track driver also finished every clean race.
This is evidence of better coverage here, not necessarily better correction of errors.

**Post-hoc check.** Restricting to the five track–kart pairs where both clean
runs finished leaves ten forced trials per model. All ten interventions changed
at least one proposal on both sides. The specialist finished 8/10 and the
generalist 9/10. Both failed after right steering on `wkc_R04` with kart 0;
only the specialist failed after left steering there with kart 1398. Thus seven
of the eight extra finishes in the full panel came from conditions without a
shared clean finish. This selected subset is diagnostic, not the primary score.

**Reading the IDs:** [Track and kart names by region](../names.md) · IDs, not translated labels, identify each experiment.

## Reproduce the state panel

Use two trusted local 82-state PPO checkpoints and a workspace already prepared
for all five tracks below and stock karts 0, 1398 and 83. Set `EXPERT` and
`GENERALIST` to the checkpoint paths. No training, downloads or external rescue.

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0 \
  just driving-panel --expert "$EXPERT" --generalist "$GENERALIST" \
  --engine native --out runs/panel-r2
```

The output directory must be new. `summary.json` records the engine, simulator
pin, track, profile and checkpoint hashes, decision count, timings, pair counts
and one row per episode. The runner rejects a mismatched checkout. Freeze the
same simulator and prepared inputs across both models; after an upstream update,
rerun both baselines rather than pooling versions. Native never falls back to JS.
An execution error stops the run; correct it and rerun, never count it as a DNF.

- Expert: published `village_R01` practice-kart [teacher](distillation.md),
  SHA256 `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`.
- Generalist: the scale study's eight-track `last.pt`, SHA256
  `21699ee944088bb104d969aa49bb8a8e2eeaa584135759a18b3deb277b3fdbd6`.
  Fine-tuned from that Expert, seed 1, kart 0, 250 rounds, 1,280,000 decisions
  each on `village_R01`, `village_R03`, `forest_R02`, `desert_R01`, `village_R04`,
  `forest_R04`, `desert_R02` and `forest_R05`. No selection by home time here.
- KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`, strict native,
  one CPU worker, one Torch thread, deterministic official starts, seed 999.
  The 90 episodes took 221,208 decisions and 45.6 s including model loading.

## What counts as an intervention?

Each model–track–kart case runs clean once, then left and right separately.
At zero-based decisions `[100, 108)` (3.200–3.456 s), replace steering only.
The policy still proposes every action from its own current state. Compare
observation bytes, proposed controls and previous progress against that model's
clean prefix through the first intervention decision, before overriding it.
A mismatch invalidates the run. **All 60 prefixes matched.**

Use `--starts 64 160 --width 4` for two different four-decision windows per
direction. `--regression` selects starts 32, 64, 100, 160 and 240, width 8;
these are reused diagnostic windows, not independent confirmation trials.
Use a fresh `--out` for each run. This research protocol does not change benchmark v1.

| Forced status | Definition | Expert | Generalist |
|---|---|---:|---:|
| `effective` | Full window, at least one live proposal changed | 30 | 29 |
| `no_op` | Full window, zero changes | 0 | 1 |
| `partial` | Race ended inside the window | 0 | 0 |
| `unreachable` | Race ended before any override | 0 | 0 |

The Expert changed 215/240 steering proposals, the generalist 181/240.
The generalist already steered right for all eight decisions on `village_R01_rvs`
with kart 1398. That no-op stays in the finish denominator. An early termination
also stays in the denominator; no full window means no release measurement.

## Finish and local progress answer different questions

Entries are **clean / left / right** finish counts. Each count is out of three
karts. A clean DNF never disqualifies a model from a trial.

| Track | Expert | Generalist |
|---|---:|---:|
| `village_R01` | 3 / 3 / 3 | 3 / 3 / 3 |
| `village_R01_rvs` | 0 / 0 / 0 | 0 / 0 / 0 |
| `village_R12` | 0 / 0 / 0 | 0 / 0 / 0 |
| `china_R07` | 0 / 0 / 0 | 3 / 3 / 3 |
| `wkc_R04` | 2 / 1 / 2 | 3 / 3 / 2 |
| All (each out of 15) | 5 / 4 / 5 | 9 / 9 / 8 |

Across tracks, clean / left / right counts out of five were **2 / 2 / 1** vs
**3 / 3 / 2** on kart 0, **2 / 1 / 2** vs **3 / 3 / 3** on 1398, and
**1 / 1 / 2** vs **3 / 3 / 3** on 83 (Expert first). Overall: **14/45** vs
**26/45**. Expert DNFs were 29 `noProgress` and 2 `stuck`; all 19 generalist
DNFs were `noProgress`. Use each row's terminal `progress_m` and route
`completion` to locate failures; metres are not comparable across routes.

For local progress, subtract progress **after the last override** from the
maximum progress up to 375 more decisions (12 simulated seconds inclusive),
stopping at termination. Reaching +100 m passes; finishing does not substitute
for this gain. Compare that diagnostic only when **both** interventions were
effective. All pairings match track, kart, start and direction across models.

| Criterion | Both | Expert only | Generalist only | Neither |
|---|---:|---:|---:|---:|
| Clean finish (15 pairs) | 5 | 0 | 4 | 6 |
| Forced finish (30 pairs) | 9 | 0 | 8 | 13 |
| Local +100 m (29 pairs) | 24 | 0 | 1 | 4 |

On `village_R01_rvs` both cleared the local threshold on all five eligible
pairs, yet neither finished. On `village_R12` all four joint local failures
occurred. Mean generalist minus Expert time among joint finishes was −5.430 s
clean (5 pairs) and +0.171 s forced (9 pairs). This hides a home cost: on kart 0
clean, 109.536 vs 102.640 s, **6.896 s slower**.

By kart (0, 1398, 83), forced finishes out of ten were **3, 3, 3** for the
specialist and **5, 6, 6** for the generalist. As a sensitivity check, group the
two `village_R01` orientations together and give each of the four resulting
groups equal weight. Clean completion rates are 29.2% vs 62.5%; forced finish
rates are 25.0% vs 58.3%. Both still score 0/6 forced finishes on `village_R12`.
This grouping does not certify that the remaining layouts are independent.

These are case counts, not independent training seeds or a family-balanced
holdout. Both `village_R01` orientations belong together; the five layouts and
three karts have already informed development. One official start and an early
window cannot isolate recovery skill from clean driving ability. Before claiming
an improvement, compare matched training seeds on unused windows and families,
require higher forced finish rates without lower clean rates, and report the
pace trade-off separately.

## Registered stress extension

`just driving-panel --expert "$EXPERT" --generalist "$GENERALIST" --stress --out runs/stress`
uses a separate `state-driving-stress-v1` report. Each track–kart–model cell
gets 16 sticky-action races (0.25), 16 random-action races (0.1), one 64 ms
delay, 32 standing starts and 32 flying starts. That is 2,910 scheduled episodes,
not 2,910 independent drivers. Use v1 task seeds plus 20,000. `changed` counts
actual differences from policy proposals, not random draws. Mid-track tasks
finish the remainder of the final lap; never pool them with official starts.
This design does not change the v1 benchmark or its score.

### Home-only stress pilot

Add `--home-only` to the stress command above. Same checkpoints, simulator and
strict native engine as the steering study. This subset took 365,289 decisions
in 46.2 s. Times are medians among finishes, not penalties for non-finishes.

| `village_R01`, kart 0 | Seeds | Expert | Eight tracks |
|---|---|---|---|
| Standing, final lap | 20200–20231 | 28/32 | 32/32 |
| Flying, final lap | 20300–20331 | 32/32 | 32/32 |
| Sticky 0.25 | 20400–20415 | 16/16 · 107.776 s | 14/16 · 114.152 s |
| Random action 0.10 | 20500–20515 | 16/16 · 145.800 s | 16/16 · 149.000 s |
| 64 ms delay | 20700 | 1/1 · 120.576 s | 0/1 |

All seven failures ended in `noProgress`. The generalist handled stationary
starts better here but lost two sticky races and the single delayed race.
The two sticky failures (20402 and 20411) ended at 6,037.881 and 6,037.769 m;
the delayed run ended at 6,030.898 m. Inspect the lead-in to this segment
before changing rewards: similar terminal progress need not imply a common cause.
The specialist's four standing failures ended with at most 0.254 m of net
progress, suggesting a separate launch problem. Delay is a deterministic
counterexample, not a failure probability. See the [matched training study](robust-training.md)
and the [persistent-delay control](delay-recovery.md).

## Full stress matrix

**The eight-track driver finished 267/495 disturbed official starts (53.9%)
versus 157/495 (31.7%) for the specialist.** The gain was concentrated on
China and WKC. At home the specialist finished all 99 trials and the
generalist missed five. Both failed every official-start trial on the other
two Village layouts. This is a coverage result, not a uniform recovery gain.

Run the registered command above without `--home-only`, using the same
expert and a compact copy of the historical eight-track policy (SHA256
`36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`).
Five development layouts × three stock karts × 97 cases × two deterministic
policies = 2,910 episodes. All 1,455 case keys matched by track, kart, task
and seed; no duplicate or missing cases. No external rescue. Every official
fault trial actually changed at least one command. Repeated random streams
and the same two checkpoints are not independent training replicas.

| Task | Expert | Eight tracks | Both finish | Expert only | Eight only | Neither |
|---|---:|---:|---:|---:|---:|---:|
| Sticky 0.25 | 76/240 | 128/240 | 70 | 6 | 58 | 106 |
| Random action 0.10 | 77/240 | 133/240 | 74 | 3 | 59 | 104 |
| 64 ms delay | 4/15 | 6/15 | 3 | 1 | 3 | 8 |
| **Official starts** | **157/495** | **267/495** | **147** | **10** | **120** | **218** |
| Standing, remaining lap | 288/480 | 372/480 | 281 | 7 | 91 | 101 |
| Flying, remaining lap | 318/480 | 378/480 | 309 | 9 | 69 | 93 |

The official total weights cases, not fault types: each track–kart cell has
16 sticky, 16 random and just one delay trial. Do not infer a probability
of failure at a given delay from a single deterministic race. Practice starts
measure completion of the remaining final lap and are excluded from that total.

| Layout | Expert official | Eight official | Expert standing / flying | Eight standing / flying |
|---|---:|---:|---:|---:|
| `village_R01` | 99/99 | 94/99 | 80/96 · 96/96 | 91/96 · 96/96 |
| `village_R01_rvs` | 0/99 | 0/99 | 72/96 · 69/96 | 77/96 · 76/96 |
| `village_R12` | 0/99 | 0/99 | 15/96 · 23/96 | 14/96 · 19/96 |
| `china_R07` | 2/99 | 81/99 | 39/96 · 39/96 | 94/96 · 91/96 |
| `wkc_R04` | 56/99 | 92/99 | 82/96 · 91/96 | 96/96 · 96/96 |

On karts 0, 1398 and 83, the expert finished 52, 53 and 52 of 165 official
trials; the generalist finished 90, 86 and 91. On the 94 common home finishes
the generalist averaged 3.477 s slower. On the 53 common WKC finishes it
averaged 10.002 s faster. No other layout had a common official finish.

**Post-hoc diagnosis.** The generalist finished 153/192 mid-track starts on
R01 reverse despite 0/99 from the grid. On R12 it finished just 33/192
mid-track starts. These suggest different training experiments: test early
sections on the reverse route, but sample the full R12 layout. A mid-track
start can skip trouble; it does not show that a driver recovered from a crash.
Use [matched forks](recovery-forks.md) for that question.

**Audit.** Strict native, KartSim `6c631c8`, 4,308,566 decisions (38.298
nominal simulated hours), 4,542.4 s in the panel and 4,824.3 s end to end on
Colab CPU. The five track digests match the local steering study. The full
profile file digest differs across machines; all 194 home-pilot episode rows
matched exactly and are counted only once. Do not assume the entire catalogs
are byte-identical. Raw report SHA256:
`7b2bc19b5018627f4701695ac2aa52c300cc6a50ebba3d5af0f01c0ce8b6fa88`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
