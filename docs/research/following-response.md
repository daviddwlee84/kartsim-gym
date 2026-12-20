# R35: Does peer visibility change the response to a slower rival?

[R22 approaches](same-base-passes.md) · [R23 interruptions](pass-interruptions.md) · [R34 following](transfer-following.md)

## Executable registration

`just following-response` reads this block and freezes the selected histories
before opening either score archive or driving. No outcome selects a prefix.

```json
{
  "panel_sha256": "2b1983deee176642331ce550c13bdd5ab5683e8310911aeb26a6044f45eb0f85",
  "r23_sha256": "24a3fb9af7cf68e93bce4b8082e09b33cb0dffd216459db7906240e2e26a64dc",
  "selection": "first three R22 cuts per slot by ascending prefix_sha256",
  "per_slot": 3, "seeds": [161, 162, 163], "reset": 999,
  "modes": ["visible", "masked"], "horizon": 96,
  "pulse": {"first": 1, "last": 16, "seat": "rival", "head": "accel", "value": 2},
  "following": {"behind_m": [5, 20], "distance_m": 22, "consecutive": 16},
  "gate": "Complete controls and pulse pairs; in each slot negative mean rival 16-step progress delta in both modes, strictly larger following delta and no larger contact or interruption deltas for Visible.",
  "budget_cpu_s": 230
}
```

Use only the R22 training panel on Home (`village_R01`), JS `6c631c8ca1c8`,
practice karts, collisions and slipstream on. Eight 142 approaches Single 141
under the original odd start delays from −31 to +31. Eligibility is R22's first
16-frame closing setup through decision 2,400, not the narrower Expert screen.
Restore the exact packets through the cut and reproduce the base and all
selected R22 adapter scores and R23 motion diagnoses before any pulse. A
mismatch stops the study. Visible and Masked share the same frozen R17 visible
adapter within seed; only Masked zeroes the ego peer mask. Neither changes the
geometry used for measurement. No training, new rivals or split changes.

At the cut start a 512 ms pulse: overwrite only Single's acceleration head with
`back` on decisions 1–16. Leave all other heads live, then restore full live
control through decision 96. The schedule is identical, not the later states.
For each prefix, seed and mode subtract **its own unchanged continuation**
from its pulse. Compare those changes, Visible minus Masked, within slot.
Measure signed route progress from the cut through decisions 16 and 96 for
both seats. At 16 also measure the signed route gap (rival minus ego) and 3D
distance. Count unchanged commands separately from unchanged rival progress.

R34 following requires a 16-decision streak 5–20 route metres behind and at
most 22 m away, inclusive, after the cut. Any new contact tick, rescue change
or step below 0.32 route metres by either kart anywhere in the 96 decisions
(3.072 s) disqualifies the window. Report the spacing streak separately. Count
contact ticks and interrupted windows even when following fails. Retain ties,
no-ops and nontriggers. A short pulse window is missing, not zero or a loss;
keep its key and block the gate. No replacement starts or threshold search.

## Results and recount contract

**The relative gate passed in both slots, but neither mode followed more
under the pulse.** Each finished at 3/9 following windows in each slot.
Visible lost one fewer window per slot because it started one lower. Across
18 matched seed pairs, 16 following changes tied, two were larger for Visible
and none were larger for Masked. Those are six histories, not 18 independent
starts. `just following-response --verify` checks this run's digest and
recomputes the slot contrasts below (slot 0 first) without driving.

```json
{
  "summary_sha256": "9d5c44f4386bfa8a3c59f54f3005b70fd434e0dbb443aa41eab6aab406f0858e",
  "pass": true,
  "contrasts": [
    {"following": 1, "contacts": -1, "interrupted": -1},
    {"following": 1, "contacts": 0, "interrupted": 0}
  ]
}
```

Of 32 starts per slot, 23 / 18 did not trigger and 6 / 11 triggered but
fell outside the hash sample. Selected delay / cut pairs were −1 / 188,
−5 / 965 and −17 / 1593 in slot 0; −21 / 1859, −3 / 1419 and −29 / 2077 in
slot 1. All six base scores and 36 unchanged adapter scores reproduced;
all 36 pulse windows completed. No missing pairs or rescues.

### Did the rival actually slow down?

Mean signed route progress and spacing changes in metres, pulse minus own
control over all nine pairs per row. The first four measures end at decision
16; the last two include the 80 decisions after release. A negative gap
change means a smaller rival lead, not necessarily less physical separation.

| Slot / mode | Rival 16 | Ego 16 | Gap 16 | Distance 16 | Rival 96 | Ego 96 |
|---|---:|---:|---:|---:|---:|---:|
| 0 Visible | −4.626 | +0.093 | −4.719 | −2.072 | −29.368 | +6.022 |
| 0 Masked | −4.556 | +0.014 | −4.570 | −2.045 | −33.916 | +2.446 |
| 1 Visible | −2.902 | 0 | −2.902 | −0.007 | +1.866 | +1.034 |
| 1 Masked | −2.902 | 0 | −2.902 | −0.009 | +1.799 | +1.038 |

In each mode, 120/144 commands changed in slot 0 and 81/144 in slot 1.
Rival progress at 16 decreased in 9/9 and 6/9 respectively. The three ties
per mode were all at delay −29: every acceleration command was already
`back`, and all recorded outcomes matched control. The pulse changed no
ego route progress at 16 in any slot 1 branch. The rival's mean progress
change there reversed sign by 96. This measures displacement along the route,
not instantaneous speed or a sustained speed clamp.

### Where did the contrasts come from?

Control → pulse. Streak ignores motion and contact; following does not.
Ticks count new contact ticks across all windows. Interrupted counts windows,
not individual slow steps. Clean uses the unchanged R22 pass definition.

| Slot / mode | Streak | Following | Ticks | Interrupted | Clean |
|---|---:|---:|---:|---:|---:|
| 0 Visible | 7 → 6 | 4 → 3 | 4 → 3 | 2 → 3 | 0 → 3 |
| 0 Masked | 7 → 6 | 5 → 3 | 3 → 3 | 1 → 3 | 0 → 3 |
| 1 Visible | 9 → 6 | 5 → 3 | 0 → 2 | 4 → 4 | 0 → 0 |
| 1 Masked | 9 → 5 | 6 → 3 | 0 → 2 | 3 → 3 | 0 → 0 |

At delay −17, seed 162, Visible lost a contact tick and gained following;
Masked followed in both arms. At delay −3, seed 161, Visible was interrupted
in both arms while Masked lost following. Seed 163 tied throughout on the
following contrast. The second contrast thus rewards a baseline failure,
not an extra pulse success. Do not advance a general following claim: all
sampled starts delayed the training rival, and contact, slipstream and live
steering can change both trajectories. A replication would need different
histories and an absolute pulse advantage, not just a smaller decline.

## Reproduce locally

Use the private R22 panel, plan and scores, R23 summary, R17 actor and adapter
inputs and a prepared Home workspace. The local checkout was checked against
the pin; no remote check, evaluation rival or reserved road was used. One JS
worker and single-threaded Torch used 88.33 CPU s including children inside
the runner; the entire recipe used 80.70 user + 8.25 system = 88.95 CPU s of
230, 130.73 s wall. The run refuses to overwrite an existing directory.

```bash
export TMPDIR=$PWD/runs/r22-tmp UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
/usr/bin/time -p just following-response
just following-response --verify
just test tests/test_following_response.py tests/test_pass_interruptions.py -p no:cacheprovider -ra
```

The verification digest identifies the original private run including CPU
time. For a fresh run use a new ignored `--out runs/following-response-repeat`
and compare the paired values, not the time-dependent summary hash.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
