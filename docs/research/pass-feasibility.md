# Can a short lane-change pulse open a clean pass?

[Calibration](calibrate-passes.md) · [Closing-gap training](challenge-training.md) · [Passing metric](racecraft-probe.md)

**A pulse worked in one slot 1 setup. None of the twelve worked in slot 0.**
Four different pulses worked on that same setup, not on four independent
opportunities. The two-slot gate failed. Do not use this panel to rank drivers
or advance to independent evaluation.

## Reproduce the training-only probe

Use the KartSim `6c631c8` cache checkout and prepared JS workspace under
`KARTSIM_GYM_HOME`. The original run used an external checkout verification;
reruns now verify Git HEAD directly without cloning. This changes the plan
metadata and its digest. The script checks readiness, records the Home track
hash and verifies three SHA256 digests before loading weights on CPU:
`runs/r17-challenge-a-send/focal.pt` (Eight 142), `trainer.pt` in the same
directory (Single 141, the only rival) and `runs/r2-state-a-send/init.pt`
(frozen Home Expert). No evaluation opponents, saved evaluation windows,
additional tracks or training updates enter the experiment.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
export PYTHONDONTWRITEBYTECODE=1
just test -p no:cacheprovider tests/test_pass_feasibility.py tests/test_calibrate_passes.py
/usr/bin/time -p just pass-feasibility --out runs/pass-feasibility
```

Choose a fresh directory. `plan.json` fixes the inputs, setup rule, menu and
gate before driving. Each completed scout writes `history-NN.json`. Before any
intervention, `panel.json` binds the plan hash to all histories, selected cuts
and prefix packet hashes. Each `window-NN.json` records a complete paired menu.
`summary.json` binds the panel hash to the full-grid counts. If interrupted,
report only completed histories and complete paired windows, with missing
counts explicitly unknown. No valid summary means no gate decision.

## Where to intervene

On Village R01, reset seed 999, use two practice karts with collisions and
slipstream on. Run deterministic Eight 142 against Single 141 in both starting
slots for each signed delay: −24, −16, −8, −4, 0, 4, 8, 16, 24 decisions.
Negative holds the rival neutral; positive holds Eight neutral. Regenerate
[the calibration grid](calibrate-passes.md) from reset. In the first 3,600
pre-action frames of each history, keep the first three non-overlapping
setups regardless of the subsequent outcome. A late setup may require up to
95 extra continuation steps, never used to scout more setups.

A setup needs 16 moving frames trailing by 5–20 route metres, within 22 physical
metres, closing by at least 1 route metre overall. Act on its last frame
(`start + 15`). Replay and verify both seats' packets from reset to that cut
for every branch. Eight's unchanged continuation must also reproduce the
original commands and packets. Single 141 keeps responding to its live state.

- **Controls:** continue Eight unchanged, switch to the unmodified Expert
  (the no-op for assistance), or yield with all heads neutral for 96 steps.
- **Twelve fixed interventions:** switch to Expert, force forward and steer
  left or right for 2, 4 or 8 decisions. Either hand back immediately or
  countersteer for the same duration with forward held (`-return`). Keep
  Expert's live drift, booster and exceed decisions throughout. After at most
  16 decisions all heads come from Expert. No action depends on later outcomes.

Use `pass_forks.score` unchanged. All **96 post-action frames** must be moving:
both karts advance at least 0.32 route metres per step with no rescue. Require
at least one frame within 2 route metres and 8 physical metres simultaneously,
a lead of at least 5 route metres for all final 16 frames, and zero new pair
contact ticks since the cut. Short and interrupted windows fail. The probe
changes neither rewards nor physics nor scoring.

**Gate:** at least one *identical* fixed pulse must convert at least one window
in each slot, with zero clean yield conversions. Separately, the oracle counts
a window once if *any* pulse succeeds there. This hindsight union bounds only
selection within this menu, not what a driver could achieve in principle.

## Opportunity ledger

All 18 histories ran 3,600 steps without extra tail steps. Four histories
supplied ten setups. The cap excluded starts 675 and 796 at zero delay in
slot 0. No history at −16, −8 or any positive delay supplied a setup.

| Slot | Histories with setup | Retained starts by delay | Fixed pulses with a clean pass | Oracle |
|---|---:|---|---|---:|
| 0 | 2/9 | −24: 1844; 0: 172, 364, 476 | None | 0/4 |
| 1 | 2/9 | −24: 1919, 2074; −4: 1500, 1612 | L4, L4-return, L8, L8-return | 1/4 |

All 120 branches completed 96 steps. Contacts below count ticks, not windows.

| Control | Clean slot 0 | Clean slot 1 | Interrupted / 8 | Contact ticks |
|---|---:|---:|---:|---:|
| Eight unchanged | 0/4 | 0/4 | 4 | 0 |
| Expert no-op | 0/4 | 0/4 | 4 | 4 |
| Yield | 0/4 | 0/4 | 7 | 0 |
| L2 | 0/4 | 0/4 | 4 | 4 |
| L2-return | 0/4 | 0/4 | 5 | 2 |
| L4 | 0/4 | 1/4 | 4 | 3 |
| L4-return | 0/4 | 1/4 | 5 | 1 |
| L8 | 0/4 | 1/4 | 4 | 5 |
| L8-return | 0/4 | 1/4 | 5 | 3 |
| R2 | 0/4 | 0/4 | 4 | 3 |
| R2-return | 0/4 | 0/4 | 5 | 3 |
| R4 | 0/4 | 0/4 | 5 | 2 |
| R4-return | 0/4 | 0/4 | 6 | 1 |
| R8 | 0/4 | 0/4 | 5 | 1 |
| R8-return | 0/4 | 0/4 | 5 | 12 |

At slot 1, delay −24, start 1919 (cut 1934), the unassisted Expert recorded
one contact tick. All four successful interventions had zero. Eight and yield
also avoided contact there but did not pass. The best fixed count and the
per-window oracle were both **1/8**. This is external assistance on correlated
training windows, not learned racecraft, proof that slot 0 is impossible, or
evidence about unseen rivals. A new training-only design would need clean
positives across both slots before testing transfer.

The complete run used one JS worker and one inference thread. Python and
worker CPU ceilings were 76 s each with headroom for setup. Measured usage
was 59.80 CPU s including the launcher (57.18 user + 2.62 system; 60.02 s
elapsed), within the 180 CPU s budget. The panel SHA256 was
`262564005608b2e3f99a68f8c1467166f8d73805776fb64a05b836cdce9e5f3c`.

After adding the offline checkout check, a second run used 71.90 CPU seconds
and reproduced all 18 history files and eight window files byte for byte
(120 branch outcomes). It does not add independent observations.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
