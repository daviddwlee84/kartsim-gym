# Does one teacher command help the student recover?

[DAgger](../learn/dagger.md) · [Student visits](student-state-labels.md) · [Matched rehearsal](student-state-rehearsal.md) · [Earlier handoffs](student-recovery-coverage.md)

## What counts as a correction?

In R55, the student and teacher chose different commands on 34.69% of
retained observations. A different command is not necessarily better.
Here we change one decision and let the student drive the rest of the race.
A separate branch gives the teacher control through the finish.

Use all 18 R55 source histories: three frozen R28 students (seeds 281–283)
on six training roads. Eight 141 labels five roads; Sixteen 151 labels
`village_R03`. Use JS `6c631c8`, stock kart 0 and reset 999. No weights
change. Neither the development panel nor the reserve supplies branches.

## Choose the cuts before driving

Use only the recorded pre-action states strictly before the first automatic
rescue decision. For each history, freeze the following zero-based indices
before evaluating alternatives:

- **First:** the earliest decision where the greedy commands differ.
- **Wall:** the earliest disagreement where the student's current
  `wall_contact` observation is true. This need not be a new collision or
  the first frame of contact. It does not establish why the car slowed down.

Keep misses. If the two cuts coincide, run the branches only once and use
the result in both panels. The panels share histories and are not independent.

## Match the history, then fork

Reproduce the student run including its states, commands, rescue ticks and
terminal result. Check the same reset, commands, progress and observations
through the cut before comparing branches:

1. **Student** continues with its original policy.
2. **Once** uses the live teacher for one 32 ms decision, then returns to
   the live student on the resulting state, not its old command tape.
3. **Takeover** uses that same teacher command and then leaves the teacher
   in control. At the very first disagreement the policies have agreed on
   every earlier command. Require this takeover to reproduce the original
   autonomous teacher trajectory; it is not an independent recovery.

For each panel, Once must add at least one zero-rescue finish without losing
any previously strict finish. Takeover cannot satisfy this gate. Count all
triggered branches for the final outcome, even if they end early. For local
motion use only cases with 96 post-action observations in all three arms.
Report signed progress, wall-flagged observations and rescue increments over
those 3.072 seconds, excluding the pre-action flag at the cut. Wall flags
are not counts of distinct crashes. Verify every race on stock JS.

## Results: one avoided rescue, no new finish

**Once improved the strict result on one wall history and none at the first
disagreement.** It never turned an unfinished student run into a finish.
The wall panel passed its registered test; the first panel and the combined
test did not. Do not treat the teacher's alternative actions as verified
corrections by default.

Both panels triggered on all 18 student histories. The cuts were distinct
within each history. All three arms supplied the full 96 decisions at every
cut, with no rescue in those windows. The Student rows below describe the
same 18 control races viewed at different times, not 36 independent starts.

| Cut | Driver | Finishes | Strict | Strict gains / losses vs Student | Whole-race rescues | Wall flags over 96 steps | Farther / tied / shorter vs Student |
|---|---|---:|---:|---:|---:|---:|---:|
| First | Student | 15/18 | 14/18 | — | 2 | 0 | — |
| First | Once | 15/18 | 14/18 | 0 / 0 | 1 | 0 | 0 / 14 / 4 |
| First | Takeover | 18/18 | 18/18 | 4 / 0 | 0 | 0 | 8 / 0 / 10 |
| Wall | Student | 15/18 | 14/18 | — | 2 | 41 | — |
| Wall | Once | 15/18 | 15/18 | 1 / 0 | 1 | 37 | 7 / 5 / 6 |
| Wall | Takeover | 15/18 | 15/18 | 1 / 0 | 0 | 48 | 11 / 0 / 7 |

The first disagreement occurred at decision 0 in 15 runs, decision 1 in
one and decision 7 in two. Every full takeover there reproduced the original
teacher tape. These are repeated autonomous teacher trajectories, not 18
independent rescues. The wall cuts ranged from decision 121 to 4,061.
All three `village_R03` students ended in `noProgress` in the wall panel,
even with sustained teacher control.

### A drift command with a delayed payoff

On `forest_R05`, seed 281, only the drift head differed at the wall cut.
Student sent drift off at command 662. Once and Takeover sent drift on.
The command alone cannot establish whether the kart drifted. In Once,
the student resumed at 663 and chose each command from live observations.

| Driver | Progress over 96 decisions | Finish time | Inferred commands in race | Rescues |
|---|---:|---:|---:|---:|
| Student | 103.863 m | 197.712 s | 6,179 | 1 |
| Once | 103.600 m | 195.728 s | 6,117 | 0 |
| Takeover | 102.980 m | 191.488 s | 5,984 | 0 |

Progress is `P[758] − P[662]`, where `P[i]` is cumulative progress before
command `i`. Once and Takeover matched through command 662 but differed
in progress at observation 758. Assuming identical initial states, deterministic
execution, the same random streams and no side effects from policy queries,
their commands must have differed at least once in **663–757**.

The official race clock starts at zero after countdown and continues through
rescue. Each command lasts two 16 ms ticks, except that the last can end
after one. We inferred each length separately as `ceil(finish_ms / 32)`.
Student ran 62 commands longer than Once. **One teacher override** leaves
open how many later commands differed between Student and Once over their
shared index range (663–6,116).

Once advanced about 0.26 m **less** in the short window, yet finished
1.984 s earlier without rescue. The original rescue was at physics tick
7,124, about 92.8 s after the cut. All three branches had zero subsequent
wall flags in the scored window. This single case cannot explain why the
outcomes differed or establish a recovery skill on unseen roads.

All 90 runs (18 controls and 72 continuations) matched stock replay over
446,574 decisions: 78 finishes and 12 `noProgress` outcomes. The study used
334.29 CPU seconds including children. Local summary SHA256:
`593e04da609c13585eaf545d22a6209b7a4f8af058d9d844d16934e63abb36e3`.

## Reproduce offline

Requires the original R55 collection, verified teachers, R28 students and
prepared source workspace. Use a fresh output directory, one Torch thread
and one JS worker at a time. CPU limit: 480 seconds including children.

```bash
just teacher-action-forks --out runs/teacher-action-forks-local
just test tests/test_teacher_action_forks.py tests/test_student_state_labels.py
```

<!-- related-lessons:begin -->
## Related lessons

- [06 · DAgger](../learn/dagger.md)
<!-- related-lessons:end -->
