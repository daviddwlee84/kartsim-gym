# Can the Village R05 driver recover after a steering change?

[Road updates](road-updates.md) · [Recovery](../learn/recovery.md) · [Matched histories](recovery-forks.md)

**Selection rule.** Keep `slow-91` as a candidate for demonstrating corrections
if at least one changed window **on each side** yields both a local pass and a
JS-verified finish under feedback. This is a minimum two-sided screen, not a
reliability threshold. The driver passed, but finished only **3 of 9** changed
windows. Do not treat its clean recording as a robust open-loop teacher.

## How to run the paired test

Use the final Slow actor from the [seed-91 update](road-updates.md), trained
from `36b5a5e11e98` for 524,288 decisions. The only road here is `village_R05`,
an exposed development layout selected because this driver finished it. There
is no new training, split change, checkpoint search or reserved evaluation.

1. Check the archived panel, actor, recording, track and local simulator pin.
   Freeze the grid, endpoints and gate in `plan.json` before driving. Use JS,
   official starts, stock kart 0, seed 999 and the standard 300 s evaluation cap.
   Repeat deterministic PPO twice and require the original recording digest,
   finish time, decision count and progress both times.
2. After 32, 64, 100, 160 or 240 completed clean decisions, replace only the
   steering head with left or right for eight decisions (256 ms). Keep the
   other four clean heads. Exclude windows with zero changed commands.
3. From a fresh start for each arm, match the clean prefix, then require equal
   actions, observation bytes and progress through the last forced decision
   across arms. Return control to deterministic PPO or resume the original
   recording at the **same index**, without shifting or padding it. No manual
   resets. If the tape ends before a terminal signal, record a cutoff, not a DNF.
4. **Local:** peak progress minus progress at release must reach 100 m within
   the next 375 decisions (12 s), or before an earlier terminal signal.
   **Whole race:** count only simulator finishes. Save every finish and replay
   it on fresh JS, checking the complete trace, outcome, length and time.

## What changed with feedback?

Both clean drives and their replays reproduced **164.704 s**, 5,147 decisions.
The left override at 100 was a no-op (0/8 changed). The table shows peak gains
in metres, rounded after scoring. A time is a verified whole-race finish.

| Offset | Side | Changed / 8 | PPO gain | Fixed gain | PPO terminal | Fixed terminal |
|---:|---|---:|---:|---:|---|---|
| 32 | Left | 7 | 546.32 | 134.18 | `stuck` | `noProgress` |
| 32 | Right | 8 | 551.77 | 168.96 | 174.992 s | `stuck` |
| 64 | Left | 8 | 623.39 | 171.90 | 163.728 s | `noProgress` |
| 64 | Right | 3 | 480.59 | 193.31 | 160.800 s | `noProgress` |
| 100 | Right | 8 | 548.43 | 90.35 | `stuck` | `noProgress` |
| 160 | Left | 5 | 670.58 | 67.61 | `noProgress` | `noProgress` |
| 160 | Right | 3 | 596.15 | 83.11 | `noProgress` | `noProgress` |
| 240 | Left | 7 | 583.00 | 39.46 | `noProgress` | `stuck` |
| 240 | Right | 1 | 578.33 | 86.04 | `noProgress` | `noProgress` |

PPO passed locally on 4/4 left and 5/5 right, finishing 1/4 and 2/5.
Fixed playback passed locally on 2/4 left and 2/5 right, with no finishes
and no tape cutoffs. All three PPO finishes came from pairs where **both**
arms passed locally. Conversely, the largest PPO gain (160 left) ended in
`noProgress`. Local progress alone cannot select whole-race demonstrations.

These are matched early interventions within 8 s of one deterministic start,
not independent samples. Changed command counts vary from one to eight; the
experiment does not isolate disturbance strength or rule out simulator rescue.
Before using this driver for broader recovery supervision, test later sections
with matched changes and keep the verified finish endpoint.

## Reproduce offline

Requires the original local score bundle, prepared first-visit JS workspace,
installed Torch environment, Node.js and local KartSim checkout at
`6c631c8ca1c8ad5986823602b1b5da181052a9e4`. No setup or downloads. The script
checks the actor bytes before loading the state dictionary with
`weights_only=True` on CPU. Use a fresh output directory each time.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
just test tests/test_donor_recovery.py -q
just donor-recovery --actor runs/r9-retry-91/out/study/slow/actor.pt \
  --score runs/r9-score --workspace runs/first-visits-b/workspace \
  --out runs/donor-recovery-repeat
```

- Actor SHA-256: `6df3d4dd8b32f32ba4c2fb718ede79bbf4d19a79dac0079c69d886538bc561d3`.
- Clean recording SHA-256: `60ade5fdd6025af8963a724cdbe4c55f6f35eb39ae7ccee201e075c9181018a3`.
- Cost: 20 drives plus 5 verification replays, 68,224 decisions total,
  44.828 s measured wall time, one Torch thread and one JS simulator at a time.
  Compare the plan, recordings and outcomes, not elapsed time, across runs.
