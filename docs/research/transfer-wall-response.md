# Does immediate control after a wall flag help on other roads?

[Recovery](../learn/recovery.md) · [Development panel](width-transfer.md) · [Fixed-time input hold](transfer-feedback.md)

Instead of overriding a command at a fixed time, wait for the first wall
flag on the student's own trajectory. Does the same student finish more
often without rescue if it can respond immediately? Neither arm uses a
teacher, a learned warning model or a track-specific controller.

## Matched starts

Use the frozen R28 width-256 students (seeds 281, 282 and 283) and all ten
R29 development directions. These roads are outside the students' training
lineage but have been inspected by the researchers. The 30 scheduled starts
are not 30 independent layouts or a sealed benchmark. Use stock kart 0,
official starts, reset 999, JS `6c631c8` and two physics ticks per decision.

- **Live:** run the unmodified greedy student to termination. Match its R29
  outcome, decision count, finish time and rescue counter. For finishes,
  require the original action sequence as well.
- **Held:** replay exactly the same prefix through the first pre-action
  `wall_contact` observation. If the cut is `w`, apply command `w − 1` again
  at `w` through `w + 7`. At `w + 8` return control to the same student
  using the new live observation. Both arms run to their own terminal state.

Match the prefix digest over commands, observations and progress. Replay
every run on stock JS, including failures. A flag is an observation of
contact, not a count of distinct crashes. This intervention delays the
whole command, not just steering or the wall feature.

## Decision rule

Keep the first flag only. A terminal observation cannot trigger a new
command. Report starts without a flag, those already rescued before the
cut, and starts without a previous command or enough decisions to resume.
If the hold does not change the tape, verify the same outcome and rescue
history and retain the pair as a no-op.

For each seed require at least four changed pairs, more **Live-only** than
**Held-only** strict finishes, and no more rescue events in Live than Held
on those pairs. A strict finish is a finish with zero automatic rescues.
All three seeds must pass. The comparison tests the value of prompt control
at the recorded contacts. It cannot establish that the driver recognizes a
collision or that a different intervention would also help.

## Results: two seeds benefited, one tied

**Immediate control gave 14 strict finishes versus 12 after a hold in 27
changed pairs.** Seeds 281 and 282 passed. Seed 283 had the same strict
finishes and rescue count in both arms, so the three-seed gate did not pass.

| Seed | Scheduled | Changed | No flag | No-op | Strict Live / Held on changed pairs | Rescue events Live / Held | Live-only / Held-only |
|---|---:|---:|---:|---:|---:|---:|---:|
| 281 | 10 | 10 | 0 | 0 | 6 / 5 | 5 / 6 | 2 / 1 |
| 282 | 10 | 9 | 1 | 0 | 4 / 3 | 5 / 6 | 1 / 0 |
| 283 | 10 | 8 | 1 | 1 | 4 / 4 | 3 / 3 | 0 / 0 |
| All | 30 | 27 | 2 | 1 | 14 / 12 | 13 / 15 | 3 / 1 |

All 30 controls matched R29, including 17 strict finishes. On `wkc_R06`,
282 and 283 finished without a pre-action wall flag, so neither had a Held
branch. On `china_R02_rvs`, 283 produced exactly the same tape under the
hold. All three excluded controls finished strictly. No starts were short
or already assisted at the cut. Across changed pairs, 11 were strict in
both arms and 12 in neither. Counting finishes with rescues too, Live
finished 15/27 and Held 13/27.

### Four pairs changed strict status

| Seed | Direction | Cut | Live | Held |
|---|---|---:|---|---|
| 281 | `wkc_R06` | 4,259 | 167.632 s, strict | `noProgress` |
| 281 | `mine_R02` | 459 | 147.408 s, strict | 158.144 s, two rescues |
| 281 | `moonhill_R04` | 575 | `noProgress` | 147.904 s, strict |
| 282 | `china_R02_rvs` | 350 | 204.768 s, strict | `noProgress` |

The `moonhill_R04` counterexample matters: a delay was not uniformly
harmful. The `mine_R02` pair changed rescue use, not whether the kart
finished. This comparison measures the cost of holding a command at these
contacts. It does not show that the wall flag itself caused the response,
or that immediate control improved the original R29 policy.

All 58 runs, including failures, matched stock replay over 190,421 decisions.
The study used 233.88 CPU seconds including children (171.20 s elapsed).
Local summary SHA256:
`fc2b4765a877721257cb7931ba5748dd6a3d0ee7e4c91fd1cc9cb64b663d0288`.

## Reproduce offline

Use the private R28 checkpoints, R29 records and prepared JS workspaces.
Use a fresh output directory, one Torch thread and one JS worker at a time.
The budget is 420 CPU seconds including children.

```bash
just transfer-wall-response --out runs/transfer-wall-response-local
just test tests/test_transfer_wall_response.py tests/test_transfer_feedback.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
