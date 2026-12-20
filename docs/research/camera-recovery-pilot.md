# R25: Can a camera student learn from verified recoveries?

[Camera M1](camera-finish.md) · [Recovery collection](camera-recovery.md) · [Recovery lesson](../learn/recovery.md)

## Frozen protocol

Can a short fine-tune preserve M1's clean finish and improve recovery at one
new intervention time? Only the steering window is held out. Home
(`village_R01`, two laps, practice kart) is an adaptation track. The three
training continuations share a road and a state Expert. Their late frames
include ordinary driving, not just corrections.

- Require SHA256 `18b5063cbddb3c72756f09ffb5d6fe517584c62f74a9d646a16598e2696f15d9`
  for `runs/camera-recovery/summary.json` and
  `f6d12518f24f3cdcd530b4270705bbf80f24b44ca5a0b18645834d657bdb216e`
  for `runs/camera-m1-local/camera-1201-w3.pt`. Verify the collection plan,
  tapes, eligible archives, alignment and simulator pin before fitting.
- Use 288 left/right and 336 left, never the 336 right no-op. In each archive
  separately, take four consecutive 48 × 27 RGB frames ending at decision *t*
  to predict the recorded pre-action logits at *t*. Drop the first three
  targets per episode: 8,853 complete windows from 8,862 examples. No state
  input, clean rehearsal, padding across releases or validation selection.
- Start twice from identical M1 weights. For each independent CPU minibatch
  seed **2501, 2502**, draw 32 batches of 32 uniformly with replacement from
  the pooled windows. Update all parameters with fresh Adam, learning rate
  `1e-5`, mean KL(Expert || student) over five equally weighted heads.
  Use only the final weights. Finish both fits before evaluation. No retries,
  tuning or extra training after a failed gate.
- One unchanged M1 control and both students each drive three official JS
  starts (reset seed 999): clean, forced left and forced right at zero-based
  decisions **[264, 272)** (256 ms). This precedes the training interventions
  and misses the earlier camera windows at 32, 64, 100, 160 and 240. Greedy
  inference uses RGB alone, repeating the first frame at reset. No teacher,
  speed, time or rescue signal enters the policy. Match each policy's own
  clean observations and proposals through the first intervention decision.
- Override only steering; count differences from the live proposal, not the
  clean tape. Effective means eight commands delivered and at least one
  changed. Retain no-ops, incomplete windows, failures and rescues. Record
  terminal progress (m), decisions, finish time (s) and JS rescue counter
  change since reset (missing is unknown). Replay every finish open-loop on
  JS and require identical actions, finish time, decision count and progress.
- A strict finish requires replay and zero rescues. Require a valid M1 clean
  control, both students to finish clean strictly, and at least one **same**
  side effective for all three where both students finish strictly and M1
  does not. Do not count a no-op finish as recovery. One offset and two
  minibatch draws cannot establish general transfer or isolate the value of
  recovery labels versus more ordinary imitation.
- One local worker, 300 CPU seconds including children; stop at 260 to leave
  room for teardown and tests. A partial panel is inconclusive. Preserve the
  protocol before fitting and all completed rows under `runs/camera-recovery-pilot/`.

## Reproduce

Requires the private inputs above, including the collection's original
hash-checked camera bundle, and an already prepared local JS workspace.
Use a fresh output directory; the script does not overwrite an earlier run.

```bash
export TMPDIR=$PWD/runs/r22-tmp UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_camera_recovery_pilot.py -p no:cacheprovider
just camera-recovery-pilot
```

## Measured panel

**Stop. Both students lost the clean finish.** Neither recovered after an
actual change (0/3 effective student windows; M1 0/2). Right was the only
side effective for all three policies. Both right-hand student runs ended
before 850 m. No further fit was attempted.

| Policy | Trial | Changed | Outcome | Decisions | Terminal m | Rescues |
|---|---|---:|---|---:|---:|---:|
| M1 | clean | — | finished, 198.432 s | 6201 | 7421.70 | 0 |
| M1 | left | 5/8 | noProgress | 4334 | 3107.53 | 0 |
| M1 | right | 8/8 | noProgress | 2003 | 3034.30 | 0 |
| 2501 | clean | — | stuck | 3451 | 3085.65 | 0 |
| 2501 | left | 0/8 | stuck (no-op) | 3451 | 3085.65 | 0 |
| 2501 | right | 8/8 | stuck | 832 | 824.73 | 0 |
| 2502 | clean | — | stuck | 2296 | 3571.18 | 0 |
| 2502 | left | 3/8 | noProgress | 1999 | 2327.95 | 0 |
| 2502 | right | 7/8 | stuck | 654 | 843.14 | 0 |

The sole finish matched M1's qualification action and RGB hashes and passed
independent JS action replay (1/1). The 2501 left tape and RGB stream matched
its own clean run exactly. The six windows changed 31/48 steering proposals.
Shared starts are not shared trajectories: the students already failed without
an override. This rejects this update recipe, not recovery imitation in general.

Local arm64 CPU, PyTorch 2.15.0, KartSim `6c631c8ca1c8ad5986823602b1b5da181052a9e4`.
The process recorded 94.473 CPU seconds including children and 102.17 s wall;
external timing including the launcher was 94.93 CPU seconds and 105.41 s wall.

### Check the saved panel without training

Run `just test --doctest-glob='camera-recovery-pilot.md' docs/research/camera-recovery-pilot.md -p no:cacheprovider`
with the measured local artifacts. The digest identifies this run, not a new fit.

```pycon
>>> import json
>>> from hashlib import sha256
>>> from pathlib import Path
>>> folder = Path("runs/camera-recovery-pilot")
>>> raw = (folder / "summary.json").read_bytes()
>>> assert sha256(raw).hexdigest() == "0ddb8e4d30a5f575987766811ca091b8c03f1b9d6191126f12edec70a69d4a43"
>>> report = json.loads(raw)
>>> assert report["plan_sha256"] == sha256((folder / "plan.json").read_bytes()).hexdigest()
>>> assert len({fit["draws_sha256"] for fit in report["fits"].values()}) == 2
>>> for seed, fit in report["fits"].items():
...     assert len(fit["losses"]) == 32
...     assert sha256((folder / f"{seed}.pt").read_bytes()).hexdigest() == fit["sha256"]
>>> rows = [r for arm in report["panel"].values() for r in arm.values()]
>>> for r in rows:
...     tape = (folder / r["tape"]).read_bytes()
...     assert sha256(tape).hexdigest() == r["tape_sha256"]
...     assert sha256(bytes(json.loads(tape)["actions"])).hexdigest() == r["actions_sha256"]
...     assert r["rescues"] == 0 and (r["replay"] is True) == (r["outcome"] == "finished")
>>> len(rows), sum(r["changed"] for r in rows), sum(r["forced"] for r in rows), report["passed"]
(9, 31, 48, False)

```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
