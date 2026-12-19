# Does continuous echo compensation help scratch drivers?

[Scratch drivers](scratch-screen.md) · [Adaptive delay](adaptive-delay.md) · [Earlier single-driver probe](lag-rollout.md#post-hoc-independent-scratch-driver)

## Fixed protocol

The earlier probe used only seed 142. Test whether continuous `AdaptiveEcho`
adds finishes for **each** independently initialized eight-road driver across
two new changing schedules combined. Require a positive net paired count for
every seed and identical clean traces before advancing this intervention.
Keep every driver, kart and schedule regardless of the outcome.

Use the final unreflected Eight exports from counterpart (141), original
(142) and paired (143). Each started without a parent and received 128 PPO
updates, 655,360 decisions per training road, 5,242,880 total. No fitting,
selection or new roads. All tracks are development data, not a transfer test.
Use KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`, strict native,
official starts, evaluation seed 20700. The six distinct track/kart pairs are
`village_R01` (0, 1398, 83), `wkc_R04` (1398), `china_R07` (0) and
`village_R12` (83).

| Schedule | Zero-based decision → target delay in 32 ms steps |
|---|---|
| Clean | 0 → 0 |
| Surge | 0 → 0, 211 → 5, 683 → 2, 1471 → 0 |
| Dip | 0 → 4, 307 → 1, 919 → 5, 1597 → 2 |

Each cell starts twice from reset with the same deterministic policy. Raw
reads the current observation. Adaptive predicts the five input echo fields
from pending commands whenever the delay estimate permits it, **not** only
at a wall. Neither sees the schedule. On every step, including the terminal
step, check playout against an independent FIFO and compare the actual
native echo to the applied command. Reject mismatches and incomplete panels.

Count finishes over 108 starts (54 pairs, 36 under changing lag), including
failures before any switch. A gain means only adaptive finished; a loss means
only raw finished. Also count finishes among starts with a first pre-action
wall flag at absolute forward speed below 20 km/h. Reaching +100 m within
375 decisions (12 s) of that contact is a separate local diagnostic, not a
finish. Continuous control can change which races hit a wall, so these
conditional fractions do not compare recovery from matched states.

## Reproduce

Use the three audited training directories and a prepared offline workspace.
The scorer checks track and actor SHA-256 digests, hashes but never loads
`last.pt`, and reads only tensor exports with `weights_only=True`. The plan
records the protocol digest before racing. Use a fresh output directory for
each invocation. Budget: one Torch thread and 150 CPU seconds including
native children. A budget stop is not a racing failure and yields no score.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_scratch_recovery.py tests/test_lag_score.py
just scratch-recovery --original "$ORIGINAL" --counterpart "$COUNTERPART" --paired "$PAIRED"
```

## Measured result: not a consistent improvement

All 108 strict native starts completed the study. The independent queue and
echo checks covered 422,757 decisions. Cost: 51.07 CPU seconds. Counts after
contact are conditional on each policy's own slow contacts, not paired forks.

| Schedule | Raw | Adaptive | Raw after contact | Adaptive after contact |
|---|---:|---:|---:|---:|
| Clean | 15/18 | 15/18 | 5/8 | 5/8 |
| Surge | 14/18 | 14/18 | 3/7 | 2/6 |
| Dip | 14/18 | 14/18 | 8/12 | 4/7 |
| Total | 43/54 | 43/54 | 16/27 | 11/21 |

All 72 changing starts reached at least one scheduled switch. Each arm had
30 starts with all three switches. Raw had five with one and one with two;
Adaptive had six with one. Early terminations remain in the denominator.

On changing schedules only, seeds 141, 142 and 143 respectively went from
10 to 9, 9 to 10, and 9 to 9 finishes out of 12. Two gains offset two losses.
Each mode recorded seven `noProgress` and one `stuck` on the switching cases.
Village R12 kart 83 failed all 18 starts, including clean. Keep raw inference
as the control; this panel shows neither a net gain from continuous echo
correction nor evidence that the raw actor knows its actuator delay.

## A matched feedback interruption

Post-hoc, take all 19 raw changing-lag starts that reached a slow wall contact.
Reproduce the original full trace and verify the pre-intervention history of
observations and proposed commands, including the first held proposal. Freeze
all 82 actor inputs for 32 decisions (1.024 s), then resume live sensing. Use
two cuts: the recorded contact decision or 128 decisions earlier. Keep the
physical trajectory, actuator history and lag schedule live. The earlier cut
uses future knowledge of the baseline contact only to design a comparison;
it cannot be deployed as a controller.

| Intervention | Finishes / 19 | Gained | Lost |
|---|---:|---:|---:|
| None | 11 | — | — |
| Freeze at contact | 13 | 2 | 0 |
| Freeze 128 decisions earlier | 13 | 2 | 0 |

Both interruptions changed a proposal in every case and rescued exactly the
same two starts: seed 142 Home kart 0 Dip and seed 143 WKC R04 kart 1398 Surge.
CPU cost was 30.53 s. The earlier freeze did not lose fewer races than the
contact freeze. Unlike the [earlier fixed-delay study](lag-rollout.md),
removing a short window of fresh feedback did not cost finishes here. This is
sensitivity to a trajectory change, not evidence of a beneficial contact rule.

```bash
just scratch-contact --original "$ORIGINAL" --counterpart "$COUNTERPART" --paired "$PAIRED" --reference runs/scratch-recovery/summary.json --out runs/scratch-contact
```
