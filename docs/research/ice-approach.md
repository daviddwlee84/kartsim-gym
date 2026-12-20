# Can a short change in acceleration prevent the Ice stall?

[Recovery](../learn/recovery.md) · [Backing out after a stall](ice-stall-escape.md) · [Section 3](ice-section-stall.md)

**One of 27 interventions cleared the bottleneck on time without rescue.**
Eight 151 cleared it with `back`. The same driver crossed later with
`neutral`. Both eventually fell. No other driver cleared unassisted, so no
acceleration choice passed the cross-family rule.

## Intervene before the stall

Reuse the nine frozen R71 drivers on `ice_I01_rvs` (Eight and Sixteen
151–153; Student 281–283). Reproduce the R73 Live controls with stock JS
`6c631c8`, kart 0, reset 999 and official starts. Use each recorded control's
first pre-action observation at or beyond 140 route metres. Match its full
prefix and verify the same crossing in every branch. This is a road-specific
experiment using known progress, not a trigger learned from the 82 inputs.

Compare Live with forcing just `accel` to neutral, forward or back for 16
decisions (512 ms). On every step use the original policy's current steer,
drift, booster and exceed proposals. At the next decision let the policy
choose all five heads again. `back` is an input request, not a measurement
of reverse displacement. Replay every run on stock JS through termination.

Local clearance requires at least 224 m at **every** observation from offset
97 through 112 after the cut, with no automatic rescue from reset through
that window. A single fixed choice must add clearances for at least two
seeds per family without any paired losses. Keep short, assisted and no-op
branches. Count rescue-free finishes separately. This differs from R73's
relative distance test after a confirmed stall.

## Results

| Arm | Starts | Direct command changes | Unassisted clearances | Rescue events over entire races | Outcomes |
|---|---:|---:|---:|---:|---|
| Live | 9 | — | 0 | 1 | 9 `noProgress` |
| Neutral | 9 | 115 | 0 | 4 | 8 `noProgress`, 1 `fell` |
| Forward | 9 | 81 | 0 | 1 | 9 `noProgress` |
| Back | 9 | 104 | 1 | 9 | 6 `noProgress`, 3 `fell` |

All 27 interventions changed at least one choice, and all 36 runs reached
the scoring window. Sixteen 151 had already used a rescue before each cut.
No run finished. Direct changes count disagreements with the live proposal
on the same state, not subsequent differences between tapes.

### Why only one crossing counted

Eight 151 reached the cut at decision 171. Its scoring window was decisions
268–283. With `back`, 15 of 16 acceleration choices changed, the kart reached
224 m at decision 239, and the window minimum was 270.643 m. With `neutral`,
the kart reached 224 m at decision 273, five decisions after the window began.
The minimum was 217.769 m. Both branches reached 1,588.697 m before their
first rescue, then each used three rescues and ended in `fell`. These are two
branches from the same start, not two independently successful drivers.

Two more `back` branches crossed 224 m only after assistance: Sixteen 151
had already been rescued, and Sixteen 153 was rescued on tick 572 before
crossing at decision 352. Neither counts as unassisted clearance.

## Reproduce offline

Use the private R71–R73 archives, original frozen models and prepared JS
workspace. The 36 races replayed across 17,088 decisions. Cost: 82.15 CPU
seconds including children (240 s limit; 56.35 s elapsed). No training or
sealed roads were used. Local summary SHA256:
`a9e5e652579fa269e732fb3b0c59d5e3d356ee6c6ddd90b07a02800fded81fd1`.

```bash
just ice-approach --out runs/ice-approach-local
just test tests/test_ice_approach.py tests/test_ice_stall_escape.py
```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
