# Does practising post-release actions improve driving?

[Verified teacher windows](held-teachers.md) · [Recovery](../learn/recovery.md) · [Imitation](../learn/imitation.md)

## Matched training

Start each pair from the same R28 width-256 actor (seeds 281–283), keep
its observation normalization and critic frozen, and use a fresh Adam
optimizer at 0.0001. Both arms use 256 updates of 240 draws with the same
five-head distillation loss. The ordinary arm draws 40 examples per road.
The recovery arm keeps the last 32 and replaces the first eight on each
eligible road with uniformly sampled post-release teacher examples from
that road (generator seed 43,000 plus model seed). Keep ordinary draws if a
road lacks labels. All six roads qualified, so each recovery fit draws
12,288 times from 1,152 recorded examples, not 12,288 independent states.

The teacher holds began at 256 and 768. The students face **different cuts**
at 512 and 1,024 on the same six training roads. These are neither unseen
roads nor necessarily collisions. Freeze the six models before scoring. Use
JS `6c631c8`, kart 0 and reset 999. Include one clean race and two separate
holds per model and road, 108 races overall. Repeat the previous action for
eight decisions and then restore live control. No teacher acts at evaluation.

## Scoring

Check each pre-hold command prefix against its own model's clean race.
Verify rescue counters and replay every finish in stock JS. A strict finish
requires zero rescues. Keep incomplete holds and command no-ops separate.
For the recovery comparison require changed actions in **both** branches
at the same road and cut. Count strict gains and losses there, regardless
of the clean result. Each seed must gain more than it loses and preserve
every ordinary strict clean finish. Never use pooled totals to override a
failed seed.

## Results

**One additional strict finish on matched holds cost two clean finishes.**
Neither aggregate tells the whole story. In seed 282, practising recovery
added a held finish on `village_R04` but lost the clean finish on that same
road. The other seeds traded one held win for one loss each. No seed passed.

| Seed | Clean strict /6, ordinary → recovery | Jointly effective | Strict on those holds | Gains | Losses |
|---|---:|---:|---:|---|---|
| 281 | 5 → 5 | 7 | 5 → 5 | `village_R04` at 1,024 | `forest_R05` at 512 |
| 282 | 5 → 4 | 8 | 7 → 8 | `village_R04` at 512 | None |
| 283 | 5 → 4 | 8 | 7 → 7 | `forest_R02` at 1,024 | `village_R04` at 1,024 |
| Total | 15 → 13 | 23 | 19 → 20 | 3 | 2 |

Both lost clean finishes were on `village_R04`. Of 36 scheduled holds per
arm, 27 ordinary and 31 recovery holds changed an input. Only 23 changed in
both. Keep the unpaired starts in the scheduled results below. These include
no-ops and cases ending too soon for a full hold.

| Training | Evaluation | Starts | Effective | No-op | Short | Finished | Strict |
|---|---|---:|---:|---:|---:|---:|---:|
| Ordinary | Clean | 18 | — | — | — | 15 | 15 |
| Recovery | Clean | 18 | — | — | — | 13 | 13 |
| Ordinary | 512 | 18 | 13 | 4 | 1 | 14 | 14 |
| Recovery | 512 | 18 | 15 | 3 | 0 | 15 | 14 |
| Ordinary | 1,024 | 18 | 14 | 2 | 2 | 13 | 13 |
| Recovery | 1,024 | 18 | 16 | 2 | 0 | 14 | 14 |

All 84 finishes matched stock replay. One recovery-trained finish at 512
needed a rescue. The other 24 starts ended in `noProgress` or `stuck`.
The changed subset depends on both policies; it is not a random sample.
The data do not establish improved recovery after a physical collision.
Keep ordinary rehearsal as the control. The run used 401.03 CPU seconds
including children. Local summary SHA256:
`44988f90d82697eaeb0b4e484f8787a922c84cf65ce567b5103c2c4680e8d5fd`.

## Reproduce offline

Use the local R28 source-width archives, the verified R43 teacher windows
and their original dependencies. Use a new directory, one Torch thread and
one JS worker at a time. Limit: 580 CPU seconds including children.

```bash
just recovery-rehearsal --out runs/recovery-rehearsal-local
just test tests/test_recovery_rehearsal.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
