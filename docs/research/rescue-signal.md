# Does the rescue cost reach PPO?

[Zero-rescue coverage](rescue-coverage.md) · [What caused the reset?](reset-cause.md) · [Research queue](research-queue.md)

**Yes in the isolated JS training worker.** The pinned simulator already charges
2.5 metres of progress reward for each rescue. Raising the charge to 10 metres
changed the actor update on a matched training rollout. Neither this check nor
the fixed-action comparison measures the effect on driving performance.

## What changed

At KartSim `6c631c8` the JS and native source both charge 0.05 reward per metre,
so a rescue costs 0.125 reward before other terms. We tested an **additional**
0.375 per event in JS only. The ordinary KRL1 packet does not expose the rescue
counter. A private, locally bundled observer counts changes in `car.rescues`
inside each decision before the server can reset a terminated slot. It does not
infer events from progress, a collision or a `fell` outcome. The stock checkout,
shared server, protocol, native engine and package defaults remain unchanged.

## Compare the same commands

Use four R15 training roads, seed 21100 through 21103 in table order. Per road,
eight slots run 2,048 decisions each. Four hold forward, four also randomize
steering every 16 decisions. Use the same tape in three training runs: stock,
observer with the stock charge, and the increased charge. Require identical
reset and step observations, final observations, outcomes, progress, step counts,
termination flags and race clocks. The observer must match the stock rewards
bit for bit, and the physics-tick counts must sum to the decision counts.
For a hit, subtract the extra cost **before** float32 rounding. Reject any
other change in reward, including a charge on the next episode's first step.

| Training road | Rescues | On an ending step | Episode ends |
|---|---:|---:|---:|
| `village_R01` | 18 | 4 | 30 |
| `beach_R01` | 22 | 4 | 30 |
| `jurassic_R01` | 37 | 8 | 33 |
| `mine_R01` | 23 | 6 | 27 |
| Total | 100 | 22 | 120 |

All checks passed on 65,536 paired decisions, 196,608 executions across the
three modes. The event counts are not independent episodes. The run used
46.69 CPU seconds including children (150 s allowance).

## One matched PPO update

`just rescue-smoke` runs two fresh trainer processes with the same seed 211 on
`jurassic_R01`. One JS worker, 16 slots, 150 warm-up decisions per slot,
512 rollout steps, one round, two epochs, minibatch 1,024, base preset, no KL
early stop. Only training uses the local observer; evaluation dispatches to the
original server. The two arms saw the same three rescue events, none during
warm-up. Observation count, mean and variance matched exactly. All six actor
tensors differed after the update. This is a wiring test with 8,192 learner
decisions per arm, not a comparison of trained policies. The successful pair
used 17.92 CPU seconds (120 s allowance).

## Reproduce offline

Use a prepared compiler workspace and the original R15 `runs/fold-screen-a`
workspace. Only the four training roads above are opened. Use fresh private
output directories. Never distribute the generated bundles or checkpoints.

```bash
export UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_rescue_signal.py
just rescue-signal --out runs/rescue-signal-local
just rescue-smoke --out runs/rescue-smoke-local
```

An initial setup attempt lacked three roads in the default cache; it ran no
comparison. The first smoke attempt stopped while reading NumPy scalar metadata
from a locally produced control checkpoint. The completed pair kept restricted
weight loading with a narrow numeric allowlist. Neither attempt is a driving
failure. The next experiment needs matched training seeds, original unshaped
evaluation and a separate audit of both standard and zero-rescue coverage.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
