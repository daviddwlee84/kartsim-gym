# R25: Does clean rehearsal preserve the camera finish?

[Camera M1](camera-finish.md) · [Recovery collection](camera-recovery.md) · [Recovery-only pilot](camera-recovery-pilot.md) · [Recovery lesson](../learn/recovery.md)

## Frozen protocol

Replace half of each recovery-only minibatch with ordinary Expert driving.
Does this preserve the [camera student's](../learn/imitation.md) clean finish
and improve recovery at the same training cost?

- Home (`village_R01`, two laps, practice kart), official JS starts only.
  This is an adaptation track. Hold out **only the intervention**: force left
  or right steering at zero-based decisions **[216, 224)**, before any of the
  training interventions (288, 336), disjoint from the collection exclusions
  and the pilot at 264. Never replace a no-op or choose another offset.
- Recheck the training collection (summary SHA256
  `18b5063cbddb3c72756f09ffb5d6fe517584c62f74a9d646a16598e2696f15d9`).
  Use its 8,853 complete post-release histories from 288 left/right and 336
  left, excluding 336 right (no-op). Separately collect one **training-only**
  unperturbed state Expert run (reset 2221, SHA256
  `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`).
  Check each greedy label against the collection's clean Expert tape and require
  its exact terminal result, zero rescues and stock replay. Each target uses
  four consecutive 48 × 27 RGB frames ending at the pre-action logits, no
  padding or crossing episodes. Never use M1 evaluation frames for training.
- Four fresh fits from identical M1 weights (SHA256
  `f6d12518f24f3cdcd530b4270705bbf80f24b44ca5a0b18645834d657bdb216e`).
  Repeat pilot minibatch seeds **2501, 2502**. Sample uniformly with replacement:
  32 updates × 32 windows, first 16 recovery draws identical within each pair;
  last 16 recovery versus 16 clean. Fresh Adam `1e-5`, all parameters, mean
  KL(Expert || student) across five heads. Evaluate final weights only, after
  all fits. No retries, tuning or selection.
- Unchanged M1 and each fit drive clean, left and right (reset 999, 32 ms per
  decision, 300 s cap). Greedy RGB only, fresh history per race. Match each
  arm's own clean prefix through the first forced proposal. Effective means
  all eight delivered and at least one steering change against live proposals.
  A full no-op must match the clean race. Count JS rescue deltas from reset;
  unknown counts cannot qualify. Require stock JS replay of every finish with
  exact actions, decisions, time and terminal progress. Strict = replayed finish
  with zero rescues. Keep failures, no-ops and incomplete windows visible.
- Require strict clean finishes from M1 and **both** mixed fits. For a recovery
  gain require at least one common side effective for all five policies where
  both mixed fits finish strictly but neither recovery-only fit nor M1 does.
  Report retention separately. Stop on failure; an incomplete panel is inconclusive.
  One JS worker at a time, local CPU only, 350 CPU seconds including subprocesses
  and tests; use the pilot's 260 s soft stop for evaluation headroom.

## Reproduce

Requires the private collection including its telemetry bundle, original
`runs/r2-state-a-send/init.pt` Expert, `runs/camera-m1-local/camera-1201-w3.pt`
and an already prepared local JS workspace. Use a fresh output directory.

```bash
export TMPDIR=$PWD/runs/r22-tmp UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_camera_retention.py -p no:cacheprovider
just camera-retention
```

## Measured result

**Stop this recipe.** Neither mixed fit retained the clean finish (0/2),
just like recovery-only (0/2). M1 finished clean in 198.432 s. All six
**effective** interventions failed: M1 0/2, recovery-only 0/2, mixed 0/2.
All ten windows ran for eight decisions, changing 39/80 steering proposals.
Four no-ops reproduced their own clean action and RGB streams exactly.
No side was effective for all five policies: even the two seed-2502 fits
changed on opposite sides. The strict common-side gain was not demonstrated;
these are not six matched independent trials.

| Policy | Trial | Changed | Outcome | Decisions | Terminal m |
|---|---|---:|---|---:|---:|
| M1 | clean | — | finished | 6201 | 7421.70 |
| M1 | left | 6/8 | noProgress | 1200 | 874.80 |
| M1 | right | 1/8 | stuck | 4345 | 6253.79 |
| Recovery 2501 | clean | — | stuck | 3451 | 3085.65 |
| Recovery 2501 | left | 0/8 | stuck (no-op) | 3451 | 3085.65 |
| Recovery 2501 | right | 8/8 | stuck | 685 | 809.88 |
| Mixed 2501 | clean | — | stuck | 558 | 766.73 |
| Mixed 2501 | left | 0/8 | stuck (no-op) | 558 | 766.73 |
| Mixed 2501 | right | 8/8 | noProgress | 2100 | 886.95 |
| Recovery 2502 | clean | — | stuck | 2296 | 3571.18 |
| Recovery 2502 | left | 0/8 | stuck (no-op) | 2296 | 3571.18 |
| Recovery 2502 | right | 8/8 | stuck | 3387 | 3580.48 |
| Mixed 2502 | clean | — | stuck | 3215 | 3968.02 |
| Mixed 2502 | left | 8/8 | stuck | 428 | 359.74 |
| Mixed 2502 | right | 0/8 | stuck (no-op) | 3215 | 3968.02 |

The training Expert matched all 3,208 clean actions and finished in 102.640 s
(3,205 complete histories). Both finishes including this demonstration passed
stock JS replay. All 15 evaluation races and the demonstration recorded zero
rescues; rescue counts come from the camera process, not the stock replay.
The recovery controls reproduced the pilot's draws, losses and clean RGB and
action hashes. The mixed clean distance fell by 2,318.92 m for 2501 but rose
by 396.83 m for 2502. Neither direction predicts retention from two draws.

This tests one replacement ratio and one intervention time. Rehearsal halves
the recovery sample count; recovery continuations already contain ordinary
driving. A clean Expert trace need not cover the states M1 visits, even though
both see the same road and may share observations. No M1 rollout provided
training examples. Before scaling, test a separate retention constraint on
training-only trajectories rather than tuning on this now-observed window.

Local arm64 CPU, PyTorch 2.15.0, KartSim checkout and pin
`6c631c8ca1c8ad5986823602b1b5da181052a9e4`; upstream HEAD was not checked
offline. The script measured 156.183 CPU seconds including children and
248.564 s wall. External timing including the launcher: 157.12 CPU seconds,
261.44 s wall. No second run.

## Check the measured artifacts

Run `just test --doctest-glob='camera-retention.md' docs/research/camera-retention.md -p no:cacheprovider`
with the private run and the original pilot summary to verify pairing, budgets,
checkpoint and action hashes, and the recorded replay flags. This checks saved
evidence, not simulator parity.

```pycon
>>> import json
>>> from hashlib import sha256
>>> from pathlib import Path
>>> folder = Path("runs/camera-retention")
>>> def digest(name):
...     return sha256((folder / name).read_bytes()).hexdigest()
>>> assert digest("summary.json") == "373f018cfa6904a699549755285853d8a4a488d92ce77bdf3282e626558de706"
>>> report = json.loads((folder / "summary.json").read_bytes())
>>> assert "incomplete" not in report and digest("plan.json") == report["plan_sha256"]
>>> plan = json.loads((folder / "plan.json").read_bytes())
>>> assert (plan["offset"], plan["window"], plan["seeds"]) == (216, 8, [2501, 2502])
>>> fits, panel, demo = report["fits"], report["panel"], report["demo"]
>>> assert demo["split"] == "train" and demo["decisions"] == demo["windows"] + 3 == 3208
>>> raw = Path("runs/camera-recovery-pilot/summary.json").read_bytes()
>>> assert sha256(raw).hexdigest() == "0ddb8e4d30a5f575987766811ca091b8c03f1b9d6191126f12edec70a69d4a43"
>>> pilot = json.loads(raw)
>>> for seed in plan["seeds"]:
...     a, b = fits[f"recovery-{seed}"], fits[f"mixed-{seed}"]
...     for key in ("draws_sha256", "losses"):
...         assert a[key] == pilot["fits"][str(seed)][key]
...     for key in ("frames_sha256", "actions_sha256"):
...         assert panel[f"recovery-{seed}"]["clean"][key] == pilot["panel"][str(seed)]["clean"][key]
...     assert a["paired_sha256"] == b["paired_sha256"]
...     assert (a["clean_draws"], b["clean_draws"]) == (0, 512)
>>> for arm, fit in fits.items():
...     assert len(fit["losses"]) == 32 and digest(f"{arm}.pt") == fit["sha256"]
>>> rows = [r for arm in panel.values() for r in arm.values()]
>>> assert len(rows) == 15 and set(panel) == {"m1", *fits}
>>> for r in [demo, *rows]:
...     assert digest(r["tape"]) == r["tape_sha256"]
...     commands = json.loads((folder / r["tape"]).read_bytes())["actions"]
...     assert len(commands) == r["decisions"] <= 9375
...     assert sha256(bytes(commands)).hexdigest() == r["actions_sha256"]
...     assert (r["replay"] is True) == (r["outcome"] == "finished")
>>> from kartsim_gym import actions
>>> for arm in panel.values():
...     for side in ("left", "right"):
...         row = arm[side]
...         commands = json.loads((folder / row["tape"]).read_bytes())["actions"]
...         steer = actions.STEER.index(side)
...         assert [actions.decode(a)[0] for a in commands[216:224]] == [steer] * 8
...         assert len(row["proposed_steering"]) == row["forced"] == 8
...         assert row["changed"] == sum(p != steer for p in row["proposed_steering"])
...         assert row["effective"] == (row["forced"] == 8 and row["changed"] > 0)
...         assert row["no_op"] == (row["changed"] == 0)
...         if row["no_op"]:
...             assert row["actions_sha256"] == arm["clean"]["actions_sha256"]
...             assert row["frames_sha256"] == arm["clean"]["frames_sha256"]
>>> assert all(r["rescues"] == 0 for r in [demo, *rows])
>>> assert not report["passed"] and not report["retained"] and not report["gain_sides"]
>>> sum(r["changed"] for r in rows), sum(r["no_op"] for r in rows), sum(r["effective"] for r in rows)
(39, 4, 6)
>>> [name for name, arm in panel.items() for row in arm.values() if row["replay"]]
['m1']

```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
