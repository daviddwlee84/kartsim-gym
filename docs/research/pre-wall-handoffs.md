# How early would a teacher have to intervene?

[Single-command forks](teacher-action-forks.md) · [Student trajectories](student-state-labels.md) · [Recovery](../learn/recovery.md)

In R56, all three `village_R03` students failed even when the teacher took
over at the first wall-flagged disagreement. But the first wall observation
and the first disagreement at a wall can occur at different times. Here we
anchor the intervention to the **first observed wall flag** and explicitly
return control to the student after short interventions.

## Frozen timing grid

Use the three R28 width-256 students and Sixteen 151, the same teacher as
in R56. Stock kart 0, JS `6c631c8`, reset 999. This is a training road, not
a new development direction. No weights change.

| Student seed | First wall observation | First wall disagreement | Difference |
|---|---:|---:|---:|
| 281 | 121 | 121 | 0 ms |
| 282 | 119 | 136 | 544 ms |
| 283 | 121 | 121 | 0 ms |

Indices start at zero. Observation `w` is available after `w` completed
decisions, before choosing command `w`. For each recorded wall index `w`,
start the teacher at `w − lead`, for leads of 0, 8, 16, 32 or 64 decisions
(0, 256, 512, 1,024 or 2,048 ms). Lead zero is a response to the flag, not
an intervention before impact. These offsets use the *original* run's clock;
the policy has no way to know a future wall time from this experiment.

At each cut, let the teacher drive for 1, 8 or 32 decisions (32, 256 or
1,024 ms) and then let the student act on the resulting live observations.
A fourth branch keeps the teacher until termination. This gives 60 branches
plus three controls. They reuse three histories, not 63 independent starts.

## How to count a gain

Check each control against R55, including its pre-rescue observations, and
match every branch through the cut. Count teacher commands that differ from
what the student would choose on the **same live state**. A complete no-op
must reproduce the student tape and rescue events. Keep short branches and
no-ops in the inventory. Replay every run, including failures, in stock JS.

Require a changed teacher command, at least one subsequent student decision
and a zero-rescue finish. At the **same positive lead and bounded duration**,
at least two seeds must gain a strict finish over both the failed control and
the same duration starting at lead zero, with no strict losses. Full takeover
is diagnostic only. Do not pool different winning timings across seeds.

For context, compare cumulative progress at `w + 96` decisions (3.072 s
after the original wall flag). Count wall-flagged observations from reset
through that boundary, not distinct physical collisions. A branch ending
earlier has no progress value at that boundary. An absent flag in this window
does not mean a contact-free race.

## Results: one bounded finish, no replicated timing

**No bounded timing passed the two-seed test.** All three original students
ended in `noProgress`. Of the 45 bounded branches, 39 changed a command and
returned control to the student. One finished without rescue, 43 ended in
`noProgress` and one got stuck. Six no-ops reproduced the original student
tapes. All 15 full takeovers changed commands; two finished without rescue
and 13 ended in `noProgress`.

Each cell below shows **strict finishes / changed branches** out of three
scheduled students. `0/0` means all three interventions were no-ops, not
three failures after changed inputs. Full takeovers never return control.

| Lead before original flag | 1 decision | 8 decisions | 32 decisions | Full takeover |
|---|---:|---:|---:|---:|
| 0 ms | 0/2 | 0/2 | 0/3 | 0/3 |
| 256 ms | 0/3 | 0/3 | 0/3 | 0/3 |
| 512 ms | 0/2 | 1/3 | 0/3 | 0/3 |
| 1,024 ms | 0/0 | 0/3 | 0/3 | 0/3 |
| 2,048 ms | 0/3 | 0/3 | 0/3 | 2/3 |

### The student finished even though the wall flag remained

For seed 282 the original first wall flag was at decision 119. The teacher
started at 103, changed the student's proposed command at 103, 106 and 109,
and returned control at 111. The student drove the remaining **4,016 decisions**
and finished in **132.064 s** without rescue. Starting the same eight-step
intervention at 119 changed no command. Leaving the teacher in control from
103 through termination also failed. A longer intervention was not uniformly
better.

The successful branch still showed its first wall flag at 119. Both it and
the original control had 14 flagged observations by decision 215. At that
boundary it had advanced to 195.539 m versus 196.653 m in the failed control.
Ranking by progress at 215 would put the failed control **1.114 m ahead**
of the rescue-free finisher despite equal flag counts. This single pair
cannot tell us how often that ranking would fail or how PPO returns ranked.
All 60 branches reached their observation boundary with a wall flag
somewhere in the window and no early rescue.

### What full takeover shows

Starting 64 decisions early, the teacher finished in 128.080 s for seed 281
and 125.536 s for seed 283. Both still registered wall contact. The teacher
drove from decision 57 to the end, so these are not student finishes. Across
all 63 runs there were 12 rescue events: one in the controls, 11 in bounded
branches and none in full takeovers. All three finishes were rescue-free.

### When must the commands have diverged?

Compare two durations from the same cut for each seed. Assume identical
initial simulator and policy states, deterministic execution with the same
random streams, and no side effects from extra policy queries. Observation
`i` precedes command `i`. Let `D` be the first command that differs between
the two branches.

- **281 and 283, separately:** From 57, both the failed 32-decision branch
  and the full takeover use the teacher through command 88. They share
  observation 89, so `D ≥ 89`. To change the shorter branch's trajectory,
  an extension must include command `D`: at least `D − 57 + 1 ≥ 33` teacher
  decisions in total. The first differing observation could be 90 or later.
- **282:** From 103, the successful eight-decision branch and the failed
  32-decision branch share commands through 110 and observation 111.
  The commands must differ somewhere in **111–134**. Otherwise the student
  would drive both from the same state at 135 to the same outcome. Reaching
  that first difference takes `D − 103 + 1` teacher decisions (9–32).

These bounds locate a necessary command change. They give no minimum
duration for a successful handoff and leave untested durations open.

The intervention schedule uses a future event from a recorded failed run.
This is a timing diagnostic, not a deployable trigger or evidence of learned
collision recovery. Keep the original student as the baseline. The one
successful window is a candidate for a separate robustness check, not a
reason to choose a timing after seeing the results.

All 63 runs matched stock replay over 186,443 decisions. The run used
206.00 CPU seconds including children. Local summary SHA256:
`4fe252b6c758e3d0396d20c2d9325d68d8c0183d9b526cdfeb4f2a4aa24ac7e8`.

## Reproduce offline

Use the private R55 collection, R56 branch archive, verified teacher bank,
R28 student checkpoints and prepared source workspace. Use a fresh output
directory, one Torch thread and one JS worker at a time. The limit is 420 CPU
seconds including children.

```bash
just pre-wall-handoffs --out runs/pre-wall-handoffs-local
just test tests/test_pre_wall_handoffs.py tests/test_teacher_action_forks.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
