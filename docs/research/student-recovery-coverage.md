# Can a teacher finish from a student's trajectory?

[Quarter-weight students](auxiliary-weight.md) · [Verified source teacher](teacher-gaps.md) · [Distribution shift](../learn/dagger.md)

## Frozen comparison

The three quarter-weight R31 students failed `village_R03`, a training road.
Test whether Sixteen 151 can drive from the states they actually visit, rather
than merely label its own trajectory. This is a handoff diagnostic, not new
training, a student finish or an unseen-road test.

Use official starts, JS `6c631c8`, practice kart 0, reset 999 and greedy actions.
Bind the R31 summary, plan and exports and the verified R26 teacher tape.
Reproduce the teacher's 122.832 s zero-rescue finish and all three autonomous
student controls (seeds 281, 282 and 283). Before testing any takeover, freeze
all twelve prefixes at 256, 1,024, 2,048 and 3,072 completed decisions. These
are four related cuts per student on one road, not twelve independent roads.

For every cut, reset and replay the student commands up to that point. Check
the reset and every prefix command, observation and progress reading, including
the observation at takeover. The teacher then drives from live observations
until termination. No physics state is inferred from an 82-feature vector.

## Admission rule

Count every automatic rescue from the start. Replay every finish on stock JS,
requiring identical commands, outcome, time and terminal progress. Only admit
the teacher's suffix after a verified zero-rescue finish. At cut `c` the
state before decision `c` is the first input; the final observation and the
student's commands are excluded. Recompute greedy actions from all candidate
logits and require them to match the teacher commands. A handoff may succeed
without demonstrating that the student can recover or that training on these
examples will improve the student.

## Results

**The teacher finished 3/12 handoffs without rescue. The students themselves
finished 0/3.** All three autonomous students ended in `noProgress`, matching
R31. The teacher reproduced its 122.832 s baseline. All 12 handoff prefixes
matched, and none of the 16 runs recorded a rescue.

| Student | After 256 decisions | After 1,024 | After 2,048 | After 3,072 |
|---|---|---|---|---|
| Quarter 281 | noProgress | noProgress | 132.816 s | noProgress |
| Quarter 282 | 124.560 s | noProgress | noProgress | noProgress |
| Quarter 283 | noProgress | noProgress | 126.384 s | noProgress |

Times cover the entire race, not just the teacher's portion. The successful
suffixes contributed 2,103, 3,637 and 1,902 labeled decisions respectively:
**7,642** candidate examples. The archive test recomputed their logits,
checked every greedy label against the corresponding tape suffix and matched
the student prefix. These are not necessarily 7,642 unique states.

Two students failed with an earlier handoff but succeeded after 2,048 steps.
The clock alone therefore cannot define a point of no return. The successful
suffixes are selected by outcome and exclude the hardest failures. Compare
training on them against equally many ordinary target draws before crediting
any improvement to recovery data. No student was updated here.

The four autonomous controls and twelve branches used 58,118 decisions and
67.44 CPU seconds including children. Reference summary SHA256:
`6b7802379b9d5e88af56ca3d19c400f211e25d6887f2967972abf5c56fe42b3c`.

## Reproduce offline

Requires the private R31 `runs/auxiliary-weight-r31` exports, the R26
`runs/teacher-gaps-r26` archive and its teacher inputs, and the prepared
fold workspace. Use one Torch thread and one JS worker with a fresh output
directory. The CPU allowance is 210 seconds including children.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_student_recovery_coverage.py tests/test_verified_teachers.py
just student-recovery-coverage --out runs/student-recovery-coverage-local
```

<!-- related-lessons:begin -->
## Related lessons

- [06 · DAgger](../learn/dagger.md)
- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
