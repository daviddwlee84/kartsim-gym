# R28: Which passing milestone did the fixed Home approaches miss?

## Replay contract

`just pass-slot-diagnosis` reads this input block. It specifies the only
admissible [R27 calibration](same-base-opponent.md), not a new delay search.

```json
{
  "archive_sha256": "a3e214959a57608daf136dbe2e49726dbd72d534f7930aa76c3b4f5649dd2736",
  "starts": 16,
  "approaches": 7,
  "non_triggers": 9
}
```

Check the summary → panel → plan and all 16 two-seat action tapes by SHA256.
Use `same_base_opponent.registration()` to verify the original protocol bytes.
Freeze all starts, seven distinct prefix hashes and their exact natural and
replayed outcomes before the worker starts. Use the same Home track, KartSim
pin, collisions, slipstream, reset 999, greedy Home Expert and live training-only
Single 141. No handoff, training, new delay, replacement setup or reserve road.

Reproduce each complete race, including each non-trigger, and compare both
seats' actions, first setup, prefix hash, length and retirement outcomes. For
every setup, replay the prefix from reset and check the live continuation
commands, packets and original `pass_forks.score`. Stop before diagnosis on
any mismatch, even on the last case. Keep all 16 starts in coverage and use
only the seven triggered histories for conditional milestone counts.

## Diagnostic rules

Apply the [milestone definitions](pass-milestones.md) independently on the
96 post-cut frames. **Crossing** means at least one frame with absolute route
gap ≤2 m and physical separation ≤8 m together, not necessarily a sign change.
**Held lead** means a route lead ≥5 m in every frame from 81 through 96.
Record the minimum lead in that final window and the closest separation while
within the route band (null if never in it). Neither number changes the gate.
A clean pass still requires both milestones, uninterrupted motion and zero
new contact ticks. Report both, crossing only, held lead only and neither by
slot. A missing setup is not a missed crossing.

Use one offline JS worker and one inference thread, with a 120 CPU-second
ceiling. `runs/pass-slot-diagnosis/plan.json` binds the inputs;
`reproduced.json` gates diagnosis and `summary.json` stores the classifications
and CPU cost. Check with `just test tests/test_pass_slot_diagnosis.py`.
Do not treat repeated deterministic races as independent trials, attribute
causality to slot assignment or reopen the R27 adapter gate.

## Results

All 16 recorded races, seven qualifying prefixes and their scores reproduced.
**All seven approaches held the lead. Only three met the crossing condition.**
Four missed the physical-distance requirement alone. There were no interrupted
windows or new contacts. The other nine starts had no eligible setup.

| Slot | Starts | No setup | Both milestones | Held lead only | Clean passes |
|---|---:|---:|---:|---:|---:|
| 0 | 8 | 3 | 3 | 2 | 3 |
| 1 | 8 | 6 | 0 | 2 | 0 |

Minimum physical distances inside the ±2 m route band were 8.79 and 8.40 m
for slot 0 at delays +56 and +58; 10.68 and 9.86 m for slot 1 at +68 and +70.
All four exceed the original 8 m threshold. We do not relax that rule or treat
a wider pass as inherently unsafe. These controls cannot establish use of
opponent observations. The R27 two-slot gate remains closed.

The offline run took 53.07 CPU seconds (59.72 s wall). Summary SHA256:
`30d28769d902d5e345c156e7a6b5bddafd81d06b7b3ffe4b34451d69005b153c`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
