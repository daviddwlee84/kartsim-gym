# Does a student benefit from several driving teachers?

[Verified demonstrations](verified-teachers.md) · [Policy distillation](../learn/imitation.md) · [Camera recovery pilot](camera-recovery-pilot.md)

**Neither student recipe beat the strongest teacher on zero-rescue coverage.**
Both recipes finished 15/30 development starts without a rescue. The single-teacher
students retained 14/24 strict source finishes versus 12/24 for the multi-teacher
students. Keep the original teachers; do not promote a student from this run.

## What the comparison isolates

Use the [R25 bank](verified-teachers.md) from the three final Eight actors. Eight
141 alone supplies a successful demonstration for each of the five represented
roads. The other teachers add trajectories on the same roads, not successful
examples on the three missing roads. This tests alternative demonstrations, not
whether complementary specialists can teach disjoint skills.

- Start a fresh 82-feature, two-layer 256-unit actor for each seed 251, 252 and
  253. Both arms in a pair have identical initial parameters and normalization
  statistics computed from Eight 141's five demonstrations. No track ID,
  teacher choice, critic target or evaluation trajectory is an input to the actor.
- Each of 1,024 Adam updates uses 48 examples per road, 240 total, sampled with
  replacement at learning rate 0.0003. In the single arm, every label comes from
  Eight 141. In the multi arm, draw equal numbers per available teacher within
  each road: 16 each with three teachers or 24 each with two. Use common random
  quantiles within a pair. Each label comes from the actor that drove that state,
  not a vote or an average of logits on unrelated histories.
- Minimize mean KL(teacher || student) across five categorical heads. Each fit
  uses 245,760 sampled examples. Save all six final actors before evaluation.
  There is no best-checkpoint selection or online correction during evaluation.

## Frozen evaluation

Use KartSim `6c631c8`, official JS starts, evaluation seed 999, practice kart 0,
greedy inference. For every race check the actual rescue counter and terminal
clock. Replay every finish on the stock server and match commands, progress,
time and outcome. A standard finish counts rescues; a strict finish requires zero.

Report the original eight teacher training directions separately, including the
three without successful demonstrations. For development, exclude all proxies
in the [R24 panel](kart-diversity.md), then choose two distinct unused proxies
per revised fold in ascending SHA256 order of `r25:` plus direction ID. This is a
new subset of **previously exposed development roads**, not ten new road families.
No reserve directions were used. The subset was fixed before fitting:

| Fold | Directions |
|---|---|
| 1 | `nemo_R02`, `park_R01` |
| 2 | `beach_R04`, `china_R01_rvs` |
| 3 | `desert_R04`, `wkc_R07` |
| 4 | `village_I02`, `mine_R02` |
| 5 | `brodi_R02`, `forest_R03` |

For each seed, require the multi student to beat both its paired single student
and the best teacher in strict development finishes without losing strict source
coverage versus the single student. Ties do not pass.

## Results

Each cell gives **standard / strict** finish counts. The teacher source results
come from the separate bank collection, not extra student evaluation starts.

| Driver | Source (8) | Development (10) |
|---|---:|---:|
| Eight 141 | 5 / 5 | 6 / 5 |
| Eight 142 | 4 / 4 | 4 / 4 |
| Eight 143 | 5 / 5 | 7 / 6 |
| Single 251 | 5 / 5 | 7 / 6 |
| Multi 251 | 4 / 4 | 6 / 6 |
| Single 252 | 5 / 4 | 6 / 6 |
| Multi 252 | 5 / 5 | 6 / 5 |
| Single 253 | 5 / 5 | 3 / 3 |
| Multi 253 | 3 / 3 | 5 / 4 |

Only seed 253 improved strict development count against its paired student,
but it lost two strict source finishes. On the development panel the standard
count favored multi 17/30 to 16/30; that difference disappeared under strict
scoring. The only source finish on a road missing from the bank was Single 252
on `forest_R04` in 172.144 s, with one automatic rescue. No student finished a
missing source road without a rescue.

The 138 starts (48 student source, 60 student development, 30 teacher
development) produced 77 finishes, 39 `noProgress`, 11 `stuck` and 11 `fell`.
All 77 finishes replayed over 352,943 commands. Runs shared the same roads;
30 starts per recipe are not 30 independent directions. A tie with a teacher on
this development subset does not show transfer to genuinely unseen families.

## Reproduce offline

Use the exact bank in `runs/verified-teachers-r25`, the frozen teacher exports,
prepared JS and profile cache, and the original `fold-screen-a` and `fold-drive-a`
archives. Choose a new private output directory. Only the compact local pilot
was run, one Torch thread and one JS worker at a time. The fit and evaluation
used 575.07 CPU seconds including children against a 640-second allowance.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_verified_teachers.py tests/test_source_distill.py
just source-distill --out runs/source-distill-local
```

Reference summary SHA256: `d29002bac95aafe4d3946f9ef32b8d7e85bf7ee6331f1e96e53190344917f1c4`.
Timing is included in this digest. Verify the grid, tapes and scores rather than
requiring the same elapsed time on another host.

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
