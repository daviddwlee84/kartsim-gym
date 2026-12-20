# Does labelling the student's own states improve driving?

[DAgger](../learn/dagger.md) · [Student-state collection](student-state-labels.md) · [Ordinary rehearsal control](recovery-rehearsal.md)

## One round of data aggregation

The frozen R28 students drove six training roads themselves. The original
teachers labelled their [pre-action observations](student-state-labels.md),
including failed runs up to, but not including, the first rescue decision.
No teacher took the wheel. Each student can use only its own recorded
visits on the corresponding road, never another seed's or an evaluation
trajectory. No new visits are collected while the student is being updated.
This tests **one round** of aggregation, not repeated online DAgger.

Pair seeds 281–283. Each pair starts from the same width-256 student and
keeps its observation normalization and critic frozen. Use fresh Adam state,
a learning rate of 0.0001 and 256 updates of 240 examples each. Both arms
minimize the same five-head teacher-to-student KL.

| Examples per road per update | Ordinary | Visited |
|---|---:|---:|
| Shared draws from the original demonstration | 32 | 32 |
| Additional original demonstration draws | 8 | 0 |
| Teacher labels on the student's own trajectory | 0 | 8 |

Each fit sees 61,440 draws. Visited replaces 12,288 of them, sampling with
replacement within each road. The ordinary indices use seed 40,000 plus
the student seed; replacement indices use 43,000 plus the same seed. Match
the R43 ordinary draw hashes, reproduce the three ordinary models tensor
for tensor and check all 18 clean source outcomes against their records.

## Evaluation and decision

Freeze all six models before evaluating. Drive each greedily on the original
six sources and ten R29 development directions, with JS `6c631c8`, stock
kart 0 and reset 999. No teacher, input hold or external intervention is
present at evaluation. Check automatic rescue counters and replay every
finish on stock JS. Only finishes without rescue count as strict.

Every seed must gain more strict development finishes than it loses against
Ordinary, without losing any of Ordinary's strict source finishes. Compare
both arms separately against the original R28 parent. The 48 archived
parent records are not new starts. The development roads are outside the
training lineage but already inspected. No reserved layout is used.

## Results: the choice of reference matters

**Only seed 281 passed against Ordinary. Neither update passed against the
unchanged parent in any seed.** Visited gained two strict development
finishes and lost three against Ordinary. Both updated arms retained the
same 15 strict source finishes. Keep the original R28 student as the
transfer reference.

| Panel | Driver | Finishes | Strict finishes | Rescue events |
|---|---|---:|---:|---:|
| Six training roads | Parent | 15/18 | 14/18 | 2 |
| Six training roads | Ordinary | 15/18 | 15/18 | 0 |
| Six training roads | Visited | 15/18 | 15/18 | 0 |
| Ten development directions | Parent | 18/30 | 17/30 | 13 |
| Ten development directions | Ordinary | 16/30 | 14/30 | 15 |
| Ten development directions | Visited | 15/30 | 13/30 | 14 |

Rescue events include failed starts and can occur more than once in a race.
The counts below are strict finishes in **Parent / Ordinary / Visited** order.
Gains and losses compare Visited with Ordinary only.

| Seed | Training /6 | Development /10 | Gains | Losses |
|---|---:|---:|---|---|
| 281 | 4 / 5 / 5 | 6 / 3 / 4 | `desert_R04` | None |
| 282 | 5 / 5 / 5 | 5 / 5 / 4 | `mine_R02` | `china_R02_rvs`, `wkc_R06` |
| 283 | 5 / 5 / 5 | 6 / 6 / 5 | None | `mine_R02` |

Seed 281 recovered a `desert_R04` finish that Ordinary lost, but the parent
already finished it. Visited still lost `china_R02_rvs` and `mine_R02`
relative to that parent. The only new strict development finish over the
parent was `mine_R02` for seed 282. All four assisted development finishes
across the two updated arms were on that same direction.

On the training roads, both updates gained `forest_R05` for seed 281.
Neither completed `village_R03` in any seed despite collecting teacher
labels there. Disagreement with a student action does not establish that
the teacher's alternative would have improved the outcome. This experiment
tested one aggregation round, not an iterative policy or a collision-specific
intervention.

The three Ordinary models reproduced their R43 tensors and all 18 ordinary
source controls matched. All 61 finishes in the 96 new starts replayed on
stock JS (305,972 commands). The remaining 35 starts ended in `noProgress`
(26), `fell` (7) or `stuck` (2). Training and evaluation used 297.98 CPU
seconds including children, separate from collection. Local summary SHA256:
`b3033873bcfb87bb51888f1bc5f228f195c08ab51389a13c68853c7f35893fad`.

## Reproduce offline

Requires the local R55 collection, R43 ordinary checkpoints and summary,
R28 and R29 source and development archives, teacher bank and prepared JS
workspace. Use a fresh directory, one Torch thread and one JS worker at a
time. CPU limit: 450 seconds including children.

```bash
just student-state-rehearsal --out runs/student-state-rehearsal-local
just test tests/test_student_state_rehearsal.py tests/test_student_state_labels.py
```

<!-- related-lessons:begin -->
## Related lessons

- [06 · DAgger](../learn/dagger.md)
<!-- related-lessons:end -->
