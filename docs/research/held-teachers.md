# Can the source teachers recover after a held command?

[Recovery](../learn/recovery.md) · [Verified teachers](verified-teachers.md) · [Sixth source](teacher-gaps.md)

## Collect only the response, not the mistake

Use the six original training demonstrations: Eight 141 on five roads and
Sixteen 151 on `village_R03`. Check every ordinary trajectory against the
verified pre-action states and commands. No student drives, no new roads are
opened, and no parameters change. Use JS `6c631c8`, practice kart 0 and
reset 999 throughout.

For each source run the ordinary control, then two separate trials. Starting
at decision 256 or 768 (zero-based), apply the previous command for eight
decisions, 256 ms. Compare the applied action against the teacher's proposal
on each live observation. After release, let the teacher act autonomously.
Count every rescue through the end of the race. Replay the commands in the
stock simulator, including failed and unchanged trials.

Collect exactly the first 96 **post-release** pre-action states and teacher
logits only if at least one action changed, the full window exists, replay
agrees and the teacher finished without any rescue. Verify that the five
greedy heads reproduce every recorded label. An unchanged hold supplies no
recovery data. The gate for a later student test is coverage of at least four
training roads, not a minimum number of correlated frames.

These examples are selected by successful outcome. They may include easy
states where the kart never lost control and exclude the hardest failures.
An action hold is not necessarily a collision. A teacher's finish is not an
autonomous student recovery.

## Results

All six controls and all twelve held runs finished without rescue and matched
stock replay. Every hold changed at least two of the eight commands. The
collection gate passed on **six of six roads**, yielding 1,152 labels from
12 related windows. Times are full races in seconds. Changes are counts of
forced actions different from the live teacher proposal, not lost frames.

| Road | Ordinary | Hold at 256 | Hold at 768 | Changes at 256 / 768 |
|---|---:|---:|---:|---:|
| `village_R01` | 137.776 | 138.800 | 138.624 | 3 / 8 |
| `forest_R02` | 188.464 | 190.208 | 191.184 | 4 / 7 |
| `village_R04` | 159.264 | 159.392 | 161.472 | 8 / 8 |
| `desert_R02` | 170.416 | 166.992 | 166.096 | 8 / 6 |
| `forest_R05` | 191.808 | 190.560 | 191.824 | 8 / 8 |
| `village_R03` | 122.832 | 124.864 | 121.024 | 2 / 3 |

Both held runs on `desert_R02` were faster than the control. An effective
input change need not be harmful. Test students on different hold locations
and retain the clean comparison before treating the labels as useful.

CPU cost: 77.01 seconds including children. Local summary SHA256:
`4366ca0c4d1df651583c2179e0a5ad8ed646b2238b4fea762e9b6b46d0dd6b45`.

## Reproduce offline

Requires the local R25 and R26 source archives and teacher actors, the
R28 reference, prepared source workspace and lineage records. One Torch
thread and one JS worker at a time, 260 CPU seconds including children.

```bash
just held-teachers --out runs/held-teachers-local
just test tests/test_held_teachers.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
