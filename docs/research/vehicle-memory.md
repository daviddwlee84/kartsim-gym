# Can a short history identify the kart and control delay?

[Research log](../index.md) · [Memory](../learn/memory.md) · [Persistent delay](delay-recovery.md) · [Stock kart controls](robust-training.md)

**Short history helped identify latency, not the kart.** On four development
layouts the GRU identified the delay on 63.98% of windows vs 35.00% for a
single-frame MLP. The corresponding kart accuracies were 62.41% vs 64.26%.
The probes never drove a kart. Better identification is not evidence of more
finishes, faster laps or better recovery.

## What can be known at a decision?

At decision `t` a probe sees the current 82 simulator features and the five
heads of the proposal sent at `t−1` (13 one-hot entries). It does not see
what the controller is about to propose, the true kart or delay, the pending
queue, track ID, clock, rewards or terminal metadata. The observations include
five previous **applied** inputs, a legitimate clue: a proposed steering change
may not yet have taken effect. A control GRU zeros those five standardised
features. Other features, including motion and charger status, can still be
proxies for identity. This diagnoses three familiar kart classes and three
known delay levels, not continuous identification of unseen vehicles.

## Design and split

Freeze the [historical eight-track PPO](driving-panel.md#reproduce-the-state-panel)
(compact policy SHA256 `36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`).
Sample its actions on KartSim `6c631c8`, strict native, one worker, official
starts. For every road and sampling seed cross stock IDs 0, 1398 and 83 with
fixed delays of 0, 2 and 4 decisions (0, 64 and 128 ms). The delay wrapper
repeats the first proposal while the queue fills. Each episode contributes
only its first 128 transitions (4.096 s); no finish selection. Split by entire
episode before creating any windows. No two complete input prefixes had the
same digest. Early frames can still agree.

- Fit: the [eight source roads](round-two.md#a-development-comparison-not-a-transfer-test), sampled seeds 401 and 402, 144 episodes.
- Seen-road validation: the same roads, seed 403, 72 new episodes.
- Development: `village_R01_rvs`, `village_R12`, `china_R07` and `wkc_R04`, seed 403, 36 episodes. No classifier training on these roads. All have been examined previously; a reverse variant shares its source family. This is **not** a sealed test.

The 32-unit GRU uses 16 consecutive observations paired with past proposals,
resetting hidden state per window. The 128-unit MLP uses only the last row.
Both predict at decisions 16, 24, …, 128 (15 endpoints per episode). Scale
inputs by fit-only means and standard deviations; clip to ±8. Train two
three-class heads with equal cross-entropy weights, Adam 0.003, 16 epochs,
batch 128, 272 updates per model. Match window order across arms for probe
seeds 11 and 21. Score only final weights. The MLP has 13,062 parameters vs
12,582 for either GRU; memory costs more work per inference.

## Results

Mean window accuracy (%) over the two training seeds. Chance is 33.33% per
head and 11.11% for both labels. Windows overlap and are not independent.

| Split | Model | Kart | Delay | Both correct |
|---|---|---:|---:|---:|
| Fit | MLP | 72.64 | 59.68 | 42.69 |
| Fit | GRU | 75.12 | 92.45 | 68.77 |
| Fit | GRU without input echo | 74.35 | 88.08 | 64.86 |
| Seen | MLP | 69.03 | 44.03 | 29.54 |
| Seen | GRU | 69.72 | 73.24 | 51.02 |
| Seen | GRU without input echo | 68.70 | 67.87 | 46.99 |
| Development | MLP | 64.26 | 35.00 | 21.94 |
| Development | GRU | 62.41 | 63.98 | 40.46 |
| Development | GRU without input echo | 64.91 | 54.07 | 35.56 |

On development layouts, delay accuracy was 33.15 / 36.85% for the MLP,
65.37 / 62.59% for the GRU and 54.81 / 53.33% without the echo (seeds 11 / 21).
At the last endpoint alone it was 34.72%, 59.72% and 47.22%, respectively.
The advantage survives removing the echo but shrinks. The fit-to-development
gap is substantial. A sampled policy may excite the controls more often than
a greedy one; this test does not establish performance in deterministic races.

## Reproduce offline

```bash
UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 just vehicle-memory \
  --checkpoint runs/r3-inputs/eight.pt --out runs/vehicle-memory/pilot
just test tests/test_vehicle_memory.py
```

Use the exact local compact checkpoint and a prepared native workspace with
all twelve tracks and three stock profiles. The 252 prefixes (32,256 decisions)
and six supervised fits took 31.3 s on one CPU thread with Torch 2.15.0.
`summary.json` stores per-seed counts, splits and digests, not raw observations.

<!-- related-lessons:begin -->
## Related lessons

- [08 · Temporal memory](../learn/memory.md)
- [13 · Delayed actions](../learn/delay.md)
<!-- related-lessons:end -->
