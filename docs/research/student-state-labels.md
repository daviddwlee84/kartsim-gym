# What would the teacher do on a student's own trajectory?

[DAgger](../learn/dagger.md) · [Successful teacher handoffs](student-recovery-coverage.md) · [Teacher responses to action holds](held-teachers.md)

## Who drives and who labels?

The three frozen R28 width-256 students (seeds 281–283) each drive the six
training roads from the official start. The student chooses **every** action.
After a race, query the original teacher on the student's pre-action states:
Eight 141 on five roads and Sixteen 151 on `village_R03`. Save all five heads
of teacher logits, not the student's commands as training targets.

This is the collection step of a single DAgger-style update. Unlike the
successful-handoff bank, the data include failed student runs. The teacher
never takes over. A different greedy command is a disagreement, not proof
that the student was wrong or that the teacher would have recovered.

## Which states qualify?

Use JS `6c631c8`, practice kart 0, reset 999, two physics ticks per decision.
Match the R28 actors, outcomes, decision counts, finish times and rescue
counter histories. Check the original commands for recorded finishes and
replay **all** runs on stock JS, including failures. Require identical
commands, outcome, time and final progress on replay.

Use the reset observation for action zero and never label the terminal
observation. If the first automatic rescue occurs on zero-based tick `t`,
keep only decision indices strictly below `floor(t / 2)`. This excludes
the entire rescue decision even if the event was on its second tick. Without
a rescue, keep every pre-action observation up to termination. Labels must
be finite and nonempty for all 18 student–road combinations before training.
No evaluation trajectory is a training example.

## Collection results

All 18 source runs reproduced the original outcomes and rescue histories
and matched stock JS replay. Fifteen finished, including one assisted
finish. All three `village_R03` starts ended in `noProgress`. Every
student–road pair supplied labels, so the collection gate passed.

| Student seed | Decisions | Retained labels | Different greedy commands |
|---|---:|---:|---:|
| 281 | 30,277 | 27,660 | 9,765 (35.30%) |
| 282 | 30,250 | 29,058 | 9,907 (34.09%) |
| 283 | 30,119 | 30,119 | 10,451 (34.70%) |
| Total | 90,646 | 86,837 | 30,123 (34.69%) |

The first rescue on `forest_R05` for seed 281 left 3,562 of 6,179
pre-action states. On `village_R03`, seed 282 retained 2,597 of 3,789.
The other 16 runs contributed their entire pre-action histories. These
are correlated samples from 18 trajectories, not 86,837 independent cases.
Different greedy commands mean at least one of the five heads differed;
the experiment does not establish which action was better. The [paired student
update](student-state-rehearsal.md) tests what happens after training on those labels.

Collection used 76.62 CPU seconds including children. Local summary SHA256:
`748d86047cf0b0bbfc33c6eded5decaa8b5495e3391f1ad5e592b50a209352ca`.

## Reproduce offline

Requires the private R28 student and scoring archives, the verified source
teachers, their training records and the prepared JS workspace. Use a new
output directory, one Torch thread and one JS worker at a time. The CPU
limit is 240 seconds including children.

```bash
just student-state-labels --out runs/student-state-labels-local
just test tests/test_student_state_labels.py
```

<!-- related-lessons:begin -->
## Related lessons

- [06 · DAgger](../learn/dagger.md)
<!-- related-lessons:end -->
