# Can the Home Expert supply camera recovery examples?

[Camera finish](camera-finish.md) · [Recovery](../learn/recovery.md) · [Imitation](../learn/imitation.md)

## Training-only collection protocol

Before fitting a camera policy, check whether the frozen **state** Expert can
finish without simulator rescues after a steering mistake. The camera records
examples; it does not select commands. There is no student or optimizer here.

- Use only Home (`village_R01`), official start, practice kart, one JS worker,
  reset seed 2221, greedy five-head PPO, and synthetic 48 × 27 RGB. Verify
  `runs/r2-state-a-send/init.pt` against `independent_duels.PARENT` before
  loading weights on CPU. No sampled launches or existing race archives.
- Run clean once. Fix zero-based starts **288 and 336**, left then right at
  each. Override only steering for **eight decisions** (256 ms), then return
  every head to the live Expert until termination or the 300 s simulator cap.
  Never replace a failed or unchanged case. These are training offsets, not
  future tests. They exclude the [camera panel](camera-finish.md) starts
  32, 64, 100, 160, 240, earlier state interventions and lag starts 400, 800.
- Require an exact clean prefix through the intervention observation and
  proposal. Count changes against the **live** proposal during the override.
  A complete override with no changes is a no-op, even if the race finishes.
- Replay the entire applied tape from reset without policy control. Verify
  synchronized observations, counters, timing, progress and terminal result.
  Measure automatic rescues from the JS counter relative to reset; missing
  counts are unknown, never zero. Require a verified zero-rescue clean finish
  and a matched, effective eight-step intervention with a zero-rescue finish
  and at least one autonomous decision after release for a usable example.
- Keep only post-release pre-action examples from eligible races. Do not
  label the clean prefix, forced inputs or terminal frame as recovery targets.
  Require at least one eligible race per side to proceed to a two-sided pilot.
  Stop short of 180 CPU seconds; incomplete cases are not evidence of failure
  or success. One deterministic start does not establish robustness.

## Reproduce

With the pinned workspace and checkpoint already present, use a fresh ignored
output directory. The protocol is captured before launch alongside the grid.

```bash
just test tests/test_camera_recovery.py
just camera-recovery --out runs/camera-recovery
```

## Verify a local collection

Use `just test --doctest-glob=camera-recovery.md docs/research/camera-recovery.md`
from the repository root with the reference run in place. This checks the local
artifacts without launching JS. Keep the data private. The pinned reference
used one worker, 84.455 CPU s including exited children and 91.184 wall s
inside the collection script. Exact matching is a reproduction check, not a
requirement that another machine produces identical floating-point trajectories.

```pycon
>>> import json
>>> from pathlib import Path
>>> from hashlib import sha256
>>> import numpy as np
>>> from kartsim_gym import actions
>>> folder = Path("runs/camera-recovery")
>>> def digest(name):
...     return sha256((folder / name).read_bytes()).hexdigest()
>>> plan = json.loads((folder / "plan.json").read_text())
>>> run = json.loads((folder / "summary.json").read_text())
>>> assert run["plan_sha256"] == digest("plan.json")
>>> note = Path("docs/research/camera-recovery.md").read_text()
>>> assert plan["protocol"] == note.partition("\n## Verify a local collection")[0]
>>> assert plan["pin"] == plan["checkout"] == "6c631c8ca1c8ad5986823602b1b5da181052a9e4"
>>> assert plan["teacher_sha256"] == "222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786"
>>> clean, trials = run["clean"], run["trials"]
>>> assert all(
...     r["replay"] and r["outcome"] == "finished" and r["rescues"] == 0 for r in [clean, *trials]
... )
>>> assert all(r["tape_sha256"] == digest(r["tape"]) for r in [clean, *trials])
>>> clean["decisions"], clean["seconds"], run["both_sides"], run["targets"]
(3208, 102.64, True, 8862)
>>> for r in trials:
...     assert r["matched_pre_actions"] == r["start"] + 1 and r["forced"] == 8
...     print(r["start"], r["side"], r["changed"], r["seconds"], r["targets"])
288 left 7 104.016 2955
288 right 8 104.56 2972
336 left 8 104.912 2935
336 right 0 102.64 0
>>> assert trials[-1]["no_op"] and trials[-1]["tape_sha256"] == clean["tape_sha256"]
>>> assert "file" not in trials[-1] and not trials[-1]["eligible"]
>>> for r in trials[:3]:
...     release = r["start"] + 8
...     tape = np.load(folder / r["tape"], allow_pickle=False)
...     assert r["eligible"] and digest(r["file"]) == r["sha256"]
...     with np.load(folder / r["file"], allow_pickle=False) as data:
...         ids = np.arange(release, r["decisions"])
...         assert len(ids) == r["targets"] == r["continuation"]
...         assert np.array_equal(data["decision_id"], ids)
...         assert data["camera_rgb"].shape == (len(ids), 27, 48, 3)
...         assert data["state"].shape == (len(ids), 82)
...         heads = np.split(data["logits"], np.cumsum(actions.HEADS)[:-1], axis=1)
...         choices = np.stack([h.argmax(axis=1) for h in heads], axis=1)
...         assert np.array_equal(choices, data["actions"]) and np.array_equal(choices, tape[release:])

```

Count the last case as a no-op, not a fourth recovery. The three eligible
suffixes include ordinary driving after the correction; 8,862 rows are not
8,862 independent mistakes. This prerequisite permits a later two-sided
training pilot, not a claim of [camera recovery](camera-finish.md#independent-finish-verification).
Keep clean driving as a separate test and use previously unseen interventions
and independent training seeds for any future student comparison.

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
