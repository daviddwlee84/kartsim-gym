# R27: Can Home Expert create a first-approach pass in each slot?

## Calibration protocol

This is the input to `just same-base-opponent`. The runner reads the JSON block
and freezes the protocol digest, model and track hashes, seed and eligibility
rule before the first reset. Do not extend the panel after seeing an outcome.

```json
{
  "delays": [56, 58, 60, 62, 64, 66, 68, 70],
  "max_steps": 6000
}
```

Use both slots (0, 1) at each delay on Home (`village_R01`), JS stock karts,
collisions and slipstream on, official deterministic reset 999. Hold the focal
kart neutral for the specified number of decisions, then use greedy Home Expert
(`runs/r2-state-a-send/init.pt`, `222295679c57…`) throughout. The only rival is
live training-only Single 141 (`runs/r17-challenge-a-send/trainer.pt`,
`76be72ecc5db…`). Neither driver changes at the cut. Run until both retire or
the step cap. No training, reserve roads, adapter or other opponent.

[Demonstrations](pass-demonstrations.md) selected successes after driving;
[geometry](pass-geometry.md) filtered by projected lead and lateral position.
Together they already used every positive delay through 55. Start just beyond
that range, taking every second delay. Use the **first** closing setup as in
[same-base passes](same-base-passes.md), not its Eight 142 driver or odd grid.
This is a feasibility check, not a matched estimate of improvement over Eight.

## Eligibility and decision

Only while both are active, take the first 16 consecutive post-delay frames
with both moving (each advances at least 0.32 m per decision, no rescue),
Expert 5–20 route metres behind, separation at most 22 m and net closure at
least 1 m. Do not wait for a better approach. Freeze every start, including
misses, before scoring. Reject duplicate packet histories through the cut.

Apply `pass_forks.score` to the next 96 frames: come within 2 route metres
and 8 m separation in the same frame, lead by at least 5 route metres for
the final 16 frames, maintain motion throughout and add no contact ticks.
Short and interrupted windows are negatives. Retain contact counts even on
failures. Replay every setup from reset, checking both seats' prefix packets,
live continuation commands and packets, and the score. Require at least one
exact clean pass **in each slot on distinct histories** before considering a
separate adapter study. A missing grid row or replay mismatch invalidates the
run. Slots need not succeed at the same delay. Replays are not extra trials.

Use the prepared offline workspace at KartSim `6c631c8ca1c8`, one JS worker,
one inference thread, at most 180 CPU seconds including replay. Use a fresh
`runs/same-base-opponent` directory. Check `plan.json` → `panel.json` →
`summary.json` by SHA256; no summary means no decision. The per-slot counts
and individual windows are in `summary.json`, with all starts in `panel.json`.
Only the fixed Home pairing is in scope; even a pass cannot establish transfer.
<!-- end of registered protocol -->

## Measured results

**The two-slot requirement failed.** Both drivers finished all 16 races.
Nine starts had no qualifying approach. All seven qualifying histories were
distinct, replayed exactly and completed the 96-step window with no new contact
or interruption. The clean passes came only from slot 0 at delays +66, +68
and +70. No adapter was trained.

| Slot | Starts | No setup | Replayed | Clean passes |
|---|---:|---:|---:|---:|
| 0 | 8 | 3 | 5 | 3 |
| 1 | 8 | 6 | 2 | 0 |

The Expert has no opponent input. A clean pass here is not evidence of a
learned peer-aware tactic. Neither the small panel nor the starting slots
isolate a causal advantage. The local run used 39.95 CPU seconds. Summary
SHA256 `a3e214959a57608daf136dbe2e49726dbd72d534f7930aa76c3b4f5649dd2736`.
The archived protocol digest covers the original bytes above the result marker,
not this retrospective report or the generated lesson links.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
