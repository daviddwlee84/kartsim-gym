# Which driving demonstrations are safe to imitate?

[Source distillation](source-distill.md) · [Scratch training](scratch-screen.md) · [Automatic rescues](rescue-free.md)

**Three teachers supplied 14 verified demonstrations on five roads.** Eight 141
and Eight 143 each already covered all five. The bank adds alternative
trajectories, not more successful training roads than the best individual.

## Admission rule

Use only the eight original training roads of the three final scratch actors
(seeds 141, 142 and 143; 5,242,880 learner decisions each). Check their export
hashes and training registrations, the road hashes and the pinned JS workspace
at `6c631c8`. Drive each once from the official start on the practice kart,
reset seed 999, with deterministic actions and no interventions. No reserved
or development trajectories are used for labels.

Observe the actual rescue counter at physics ticks, including terminal steps.
Require a finish and zero increments. Replay every finish on the stock server,
matching all commands, time, progress and outcome. For an admitted trajectory,
pair each **pre-action** 82-feature observation with that actor's five-head
logits. Recompute the greedy choices and require exact agreement with the tape.
Never use the terminal observation as a label or count a replay as a new race.

## Results

Times are seconds. A failure is retained in the denominator, never assigned
an imitation target. `fell` is a simulator outcome, not a physical classification.

| Training road | Eight 141 | Eight 142 | Eight 143 |
|---|---:|---:|---:|
| `village_R01` | 137.776 | 144.960 | 143.008 |
| `village_R03` | noProgress | noProgress | noProgress |
| `forest_R02` | 188.464 | 196.400 | 188.368 |
| `desert_R01` | stuck | fell | fell |
| `village_R04` | 159.264 | 168.928 | 158.640 |
| `forest_R04` | fell | fell | fell |
| `desert_R02` | 170.416 | noProgress | 162.640 |
| `forest_R05` | 191.808 | 198.272 | 195.872 |

All 14 finishes were rescue-free and replayed. The five `fell` runs each
recorded three rescue increments; the four `noProgress` and one `stuck`
recorded none. The bank contains 75,154 labeled decisions. There is no
successful demonstration for three of the eight training roads. A student
finishing one of those roads would not be reproducing a successful tape from
this bank, but the teachers themselves trained there.

## Reproduce offline

Use the private [pace grid inputs](pace-grid.md), `fold-screen-a` and
`fold-drive-a` archives, a prepared JS compiler and the original kart profile
cache. Keep the generated arrays, simulator bundles and tapes private. Use a
fresh `runs/verified-teachers*` directory. One worker took 99.59 CPU seconds
including children, with a 200 s allowance.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_verified_teachers.py
just verified-teachers --out runs/verified-teachers-local
```

The [student pilot](source-distill.md) uses the exact archived bank, summary
SHA256 `48290ea27a0bf9b7321a5c6e42c8c1925a80615c481a4808128963f98a41919b`.
This digest identifies a particular run including its timing, not a portable
content identifier for regenerated demonstrations.

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
