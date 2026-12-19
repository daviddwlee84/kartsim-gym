# Can a GRU replace the delay estimator?

## Pilot protocol (before evaluation)

This tests a **learned estimator with hand-designed compensation**, not learned
driving. Freeze the deterministic eight-track PPO (`runs/r3-inputs/eight.pt`,
SHA-256 `36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7`).
No race data, adaptation or model selection. Use one CPU thread, one native
server, no fallback, and a 180 CPU-second ceiling. Keep incomplete runs separate.

With NumPy and Torch seed 31173, train a 16-unit causal GRU for 300 Adam
updates (lr 0.01, 64 independent synthetic sequences of 64 decisions per update).
Draw uniform action IDs, holding the last with probability 0.7. Draw uniform
lags 0–6, redrawing with probability 0.04. The seven input bits compare the
observed input echo with the last seven proposals (left-pad with the first).
Cross-entropy predicts the **age of the proposal just played**, including fill
and holds, never the next target. Repeated commands can hide a switch.

Run all five [development pairs](adaptive-delay.md) at official reset seed
20700. Compare raw PPO, continuous `AdaptiveEcho`, and GRU argmax. Both
estimators start fresh each race. Before each decision, project only the five
input fields through the estimated pending commands with `forecast` (empty at
reset or unknown). Update only after the echoed action. No copied prefix,
contact gate, clock, queue access or switch notification. These are paired
starts, not matched states after divergence.

Evaluator only: clean lag 0; pulse 0 → 3 at decision 347 → 0 at 1261;
step 3 → 1 at 283 → 4 at 1129. Decisions are zero-based, 32 ms each.
The playout cursor can hold or skip but never rewind. Verify every cursor,
command and native input echo. Count only terminal `finished` outcomes;
retain every DNF, even before a scheduled change.

**Gate:** require all 45 races, strictly more GRU finishes than continuous
`AdaptiveEcho` on the ten switching cases pooled, and at least as many GRU
clean finishes as each control out of five. A tie on switches fails. Report
paired gains and losses separately. Lag accuracy against realized age after
each step (unknown counts wrong) is diagnostic only. These are new schedules,
not new tracks or independent samples of driving skill.

## Reproduce

Use the prepared pinned workspace and a fresh output directory:

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_learned_delay.py
just learned-delay --out runs/learned-delay
```

Read `summary.json` in the output directory for the gate, per-profile counts,
paired changes, terminal times (seconds for finishes only), final progress
(metres), trace hashes, integrity checks and compute used. Do not treat an
interrupted panel as a negative result.

## Frozen estimator follow-up

The initial panel passed its pilot gate. Freeze the same estimator and change
only the switching schedules. Pulse now uses lags 0/3/0/3/0 from decisions
0/189/597/965/1487; Step uses 1/4/2/5/1 from 0/225/481/937/1337. Same clean
condition, development inputs, starts and gate. No training on the follow-up.

```bash
just learned-delay --frozen runs/learned-delay/estimator.pt --out runs/delay-more
```

| Panel | Schedule | Raw | Continuous AdaptiveEcho | GRU |
|---|---|---:|---:|---:|
| Initial | Clean | 4/5 | 4/5 | 4/5 |
| Initial | Pulse | 4/5 | 3/5 | 4/5 |
| Initial | Step | 3/5 | 4/5 | 4/5 |
| Follow-up | Clean control | 4/5 | 4/5 | 4/5 |
| Follow-up | Pulse | 4/5 | 4/5 | 4/5 |
| Follow-up | Step | 4/5 | 4/5 | 3/5 |

All three completed **15/20 switching cases**. The GRU regained China R07
kart 0 Pulse vs AdaptiveEcho initially, but lost China R07 kart 0 Step on
the follow-up. The clean control is repeated, not independent evidence.
All 151,412 initial and 150,384 follow-up decision echoes and cursor states
were checked. CPU costs: 27.248 and 19.973 s. Recorded protocol SHA256 before
adding these results: `d51101f9a0fff856e7e75051acb16972a0f717a93d19309a1cec2942f9af3f8c`.
The follow-up fails; leave the default unchanged. Predicting elapsed command
age does not by itself train a policy to steer through the consequences.


## Learning the correction itself

A separate pilot freezes the same PPO and trains a 64-unit residual actor on
3,423 pre-action states from one 109.536 s clean Home demonstration. Only the
training target sees the future: match the frozen teacher's per-head logits
through KL at a sampled lead of 1–6 decisions. Train 500 Adam steps, LR 0.001,
batch 128, seed 41215. The actor takes the current normalized observation and
estimated lag fraction. Scale the residual by lag / 6, giving the exact original
actor at zero lag. At evaluation use the same causal AdaptiveEcho as the
hand-designed compensation, not the real lag, switches or teacher. This tests
learned actions with a fixed estimator, separately from the GRU pilot above.

Use the same five pairs, seed and native engine. Ramp uses 1/2/3/4 decisions
at indices 0/431/821/1409. Return uses 0/4/1/0 at 0/377/1087/1883. Require
identical clean traces and strictly more finishes than both controls on each
switching profile. CPU cost 19.32 s. All 45 starts completed the protocol.

| Profile | Raw | AdaptiveEcho + forecast | AdaptiveEcho + learned lead |
|---|---:|---:|---:|
| Clean | 4/5 | 4/5 | 4/5 |
| Ramp | 3/5 | 4/5 | 3/5 |
| Return | 4/5 | 4/5 | 4/5 |

The learned lead failed the gate, losing China R07 kart 0 Ramp compared to
forecast. Future actions on a clean nominal trajectory are not necessarily
the right corrections after the driver has already diverged. The next test
should train on states actually visited under lag.

```bash
just lead-policy --init runs/r3-inputs/eight.pt --out runs/lead-policy
```
