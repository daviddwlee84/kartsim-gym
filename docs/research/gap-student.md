# Can a student learn one more source road without forgetting another?

[Sixth demonstration road](teacher-gaps.md) · [Parent students](source-distill.md) · [Imitation and KL](../learn/imitation.md)

## Paired test

Start each pair from one frozen R25 single-teacher state student, seeds 251,
252 and 253. All three failed `village_R03` before continuation. The only new
trajectory is Sixteen 151's 3,839 verified decisions there. Keep each parent's
normalization fixed. Use a fresh Adam optimizer on the actor alone, learning
rate 0.0001, for 256 updates of 240 examples each (61,440 sampled examples per
fit, with replacement). Minimize mean KL(teacher || student) across five heads.

| Examples per update | Rehearsal | Extended |
|---|---:|---:|
| Identical draws from Eight 141's five original roads | 5 × 40 | 5 × 40 |
| Additional draws from the same five roads | 5 × 8 | 0 |
| Sixteen 151 on `village_R03` | 0 | 40 |

Both arms use the same random stream per pair (26,000 plus parent seed),
including an unused target draw for rehearsal. This replaces examples rather
than increasing the budget. It tests the combined change in road, teacher and
sampling mix, not an isolated effect of teacher identity.

Freeze all six final actors before scoring. Use official JS starts on all
eight original sources, KartSim `6c631c8`, practice kart 0, reset 999, greedy
feedback. Check the per-race rescue counter and replay each finish on stock
JS with exact command, progress, outcome and time matching. Standard counts
all finishes; strict counts only replayed finishes with zero rescues.

**Decision rule:** in every pair, the extended student must finish the target
strictly where rehearsal did not, and retain *every* rehearsal strict finish
on the five original demonstration roads. A new finish cannot cancel a loss.
Also compare the extended student's strict finishes with its frozen parent:
rehearsal itself may forget a road. This second comparison is diagnostic.

All eight roads were teacher training sources. The extended student also
inherits Sixteen 151's broader training history. No development or reserved
road was used to fit or evaluate this continuation. This is a source learning
test, not evidence of generalization to an unseen family.

## Results

**No pair passed.** All six students failed `village_R03`. Extended 251 needed
one rescue there before `noProgress`; the other five target runs had none.

| Seed | Target: rehearsal → extended | Original five strict: rehearsal → extended | Lost vs rehearsal | Lost vs parent |
|---|---|---:|---|---|
| 251 | noProgress → noProgress | 5 → 5 | None | None |
| 252 | stuck → noProgress | 5 → 5 | None | None |
| 253 | noProgress → noProgress | 5 → 4 | `forest_R05` | `forest_R05` |

Both arms finished 15/24 standard starts across the eight sources. Strict
coverage was 15/24 for rehearsal and 14/24 for extended: Extended 253 finished
`forest_R05` with one automatic rescue. Both 252 continuations regained
`desert_R02` relative to the parent. This is not a gain from adding the target.
Neither recipe finished `desert_R01` or `forest_R04`.

The 48 starts took 202,537 decisions: 30 finishes (163,038 replayed commands),
12 `noProgress`, five `fell` and one `stuck`. The local run used 213.01 CPU
seconds including children. Summary SHA256:
`0318630c1b6c1af3b5e4e9f258abcabf8b705ca635a54b6cdc00c84f71f10b42`.

The [frozen fit audit](gap-fit.md) checks whether the same models at least
became better at imitating the donor on its own states.

## Reproduce offline

Use the prepared fold workspace and digest-bound private archives under
`runs/verified-teachers-r25`, `runs/source-distill-r25` and `runs/teacher-gaps-r26`.
The parent and donor reports bind the weight and trajectory hashes. Verify
all 3,839 new labels against the tape before fitting. Run with one Torch thread
and one JS worker, using a fresh output directory and a 350 CPU-second limit.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_gap_student.py tests/test_teacher_gaps.py
just gap-student --out runs/gap-student-local
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
