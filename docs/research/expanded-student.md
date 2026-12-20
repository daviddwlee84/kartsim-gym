# Does practising ten roads instead of six improve transfer?

[Verified extra roads](expanded-teachers.md) · [Original development panel](width-transfer.md) · [Imitation learning](../learn/imitation.md)

## What changed in training?

The original student learned from six trajectories. Four more roads now
have [verified teacher demonstrations](expanded-teachers.md). Use exactly
one trajectory per road. The six-road and ten-road students share the same
initialization, width 256, observation normalization from the original six
trajectories, five-head distillation loss, Adam at 0.0003 and 1,024 updates.
They start from random weights, not a trained parent. Pair seeds 281–283.

| Per student | Six-road control | Ten-road student |
|---|---:|---:|
| Draws per original road per update | 40 | 30 |
| Draws per added road per update | 0 | 15 |
| Total original draws | 245,760 | 184,320 |
| Total added draws | 0 | 61,440 |
| Total draws | 245,760 | 245,760 |

Keep the first 30 indices from each original block of 40. Draw uniformly
with replacement from each added trajectory using a separate generator
seeded with 50,000 plus the training seed. Reproduce all three six-road
control tensors against R28 before scoring and freeze all six checkpoints.
This tests a **fixed-budget replacement**: the new roads also reduce practice
on each original road by 25%. It does not isolate diversity at constant
per-road exposure.

## Three different questions

1. **Retention:** did the student lose a strict finish on any of the six
   original training roads? A win on another road cannot cancel that loss.
2. **Acquisition:** can the student drive the four added roads? Evaluate
   both arms there. Even for the six-road control, these are not fresh
   transfer cases: its teacher lineage already includes those roads.
3. **Transfer:** evaluate the same ten R29 development directions, two per
   fold, excluding all 16 inherited training directions by ID and file hash.
   These are outside training but already known to the researchers. No
   reserved roads are opened.

Every seed must gain more strict development finishes than it loses and
preserve every strict finish on the original six roads. Strict means a
stock-replayed finish with zero rescues. Added-road results are separate
from both criteria. Use JS `6c631c8`, stock kart 0, reset 999 and ordinary
greedy inference. The panel uses 48 archived six-road controls, 12 new
control starts on the additions and 60 new ten-road starts. Check rescue
counters and replay every new finish in stock JS.

## Results: more source coverage, less transfer

**All three students improved on the four additions, but all three lost
strict finishes on the development panel.** There were five development
losses and no gains. No seed passed. Keep the six-road model as the
reference for transfer.

| Evaluation set | Starts per arm | Finishes, six → ten | Strict, six → ten | Rescue events, six → ten |
|---|---:|---:|---:|---:|
| Original training roads | 18 | 15 → 14 | 14 → 13 | 2 → 1 |
| Four added roads | 12 | 4 → 9 | 3 → 8 | 4 → 1 |
| Development directions | 30 | 18 → 13 | 17 → 12 | 13 → 21 |

| Seed | Original strict /6 | Added strict /4 | Development strict /10 | Lost development directions |
|---|---:|---:|---:|---|
| 281 | 4 → 4 | 0 → 2 | 6 → 5 | `mine_R02` |
| 282 | 5 → 4 | 2 → 3 | 5 → 4 | `china_R02_rvs` |
| 283 | 5 → 5 | 1 → 3 | 6 → 3 | `china_R02_rvs`, `desert_R04`, `mine_R02` |

On the original roads, seed 281 traded `village_R04` for `forest_R05`,
so its unchanged total hides a loss. Seed 282 lost `forest_R05`. Neither
arm finished `village_R03` strictly. Among the additions, `mechanic_R01`
went from 0/3 to 3/3 strict. On `moonhill_R01`, seed 281 gained a strict
finish and seed 283 lost one. The two arms each scored 2/3 there.

All five development losses came from two folds. Strict counts out of six
per fold were 6 → 6, 3 → 3, 6 → 3, 2 → 0 and 0 → 0. The development panel
is fixed and small; these results do not imply that more training roads
are generally harmful. The ten-road arm traded away one quarter of its
original practice. A follow-up should preserve those draws and compare
extra diverse examples against the same number of extra original examples.

All three control models reproduced their R28 tensors. The normalization
used 30,332 original examples, not the 19,871 additional ones. Of the 72
new starts, 40 finished, 19 ended in `noProgress`, seven got stuck and six
fell. All 40 finishes replayed on stock JS (202,509 commands). The run
used 225.79 CPU seconds including children. Local summary SHA256:
`47a755dfbd9845b86ce322a9f762effd1d9834c13414c60ab72ba12953586917`.

## Reproduce offline

Requires the verified R50 teacher bank in `runs/expanded-teachers-r50`,
the R28 and R29 archives and their original verified inputs, plus the local
JS workspace. Use a fresh output directory. One Torch thread and one JS
worker at a time, 450 CPU seconds including children.

```bash
just expanded-student --out runs/expanded-student-local
just test tests/test_expanded_student.py tests/test_expanded_teachers.py
```

<!-- related-lessons:begin -->
## Related lessons

- [05 · Imitation and KL](../learn/imitation.md)
<!-- related-lessons:end -->
