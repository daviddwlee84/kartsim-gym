# R26: Do the camera updates preserve M1's opening commands?

[Clean rehearsal](camera-retention.md) · [Recovery pilot](camera-recovery-pilot.md) · [Distribution shift](../learn/dagger.md)

## Protocol

Did the four fits that lost the [M1](camera-finish.md) finish already differ
on clean runs before the R25 steering intervention could begin? This is a
retrospective diagnostic, not a new evaluation or a change to the R25 gate.

- One offline CPU pass over the archived JSON. Use the same official JS start
  (reset 999, practice kart, `village_R01`, an adaptation track). Only the
  intervention was held out, not the road or the opening observations.
  No simulator, checkpoints, training, evaluation frames or model selection.
- Bind both summaries and their plans. Check M1 and both recovery controls
  against the pilot's clean tapes and recorded RGB hashes. Verify paired
  sampling for seeds 2501 and 2502. R25 replaced 16 of 32 recovery examples
  with clean Expert examples per update for 32 updates in each mixed fit.
- Compare M1 with each fit and recovery with mixed within each seed. Use
  zero-based decisions **[0, 216)** only. Preservation requires 216 identical
  flat commands. Report the exact leading match length, first unequal IDs and
  changed heads at that decision, and counts of unequal commands and heads
  by clock index. Count a multi-head change as one command. An incomplete
  interval is an error, not a match. If all four depart early, investigate
  clean preservation before spending more on recovery.
- Independently match each R25 left/right tape to its **own** clean run.
  Require the clean prefix, eight forced steering commands at [216, 224),
  and agreement with live proposals up to and including the first override
  that changes a command. Require each full no-op to reproduce the entire
  clean tape, recorded RGB digest and terminal record. Never pool the pilot's
  different intervention at 264 with these ten checks.

## Reproduce

Requires the two private archives, not a prepared simulator or the torch extra.
The script freezes the protocol above in a fresh `runs/camera-preservation*`
directory before comparison. Use `--out runs/camera-preservation-repeat` to
keep an existing run.

```bash
export TMPDIR=$PWD/runs/r22-tmp UV_NO_SYNC=1 UV_OFFLINE=1 OMP_NUM_THREADS=1 KARTSIM_GYM_MLFLOW=0
just test tests/test_camera_preservation.py -p no:cacheprovider
just camera-preservation
```

## Measured opening

**None of the four fits preserved M1's first 216 commands.** Both recovery
fits and mixed 2501 first switched from left to right at decision 6 (192 ms).
Mixed 2502 first dropped the booster command at 11 (352 ms). All five clean
runs therefore share exactly six opening commands. The scheduled intervention
starts at 6,912 ms and never runs in these clean races.

Each row reads from the first policy to the second. Prefix length is also the
zero-based first difference here. The last two columns count unequal commands
and per-head differences at matching **clock indices** out of 216. Head order
is steer, accel, drift, booster, exceed; head counts can overlap.

| Comparison | Prefix | First IDs | Only head changed there | Unequal | By head |
|---|---:|---|---|---:|---|
| M1 → recovery 2501 | 6 | 40 → 41 | steer left → right | 140 | 91, 18, 53, 61, 19 |
| M1 → mixed 2501 | 6 | 40 → 41 | steer left → right | 146 | 93, 18, 53, 64, 36 |
| M1 → recovery 2502 | 6 | 40 → 41 | steer left → right | 145 | 96, 18, 55, 63, 15 |
| M1 → mixed 2502 | 11 | 58 → 40 | booster on → off | 150 | 86, 38, 43, 83, 16 |
| Recovery → mixed 2501 | 15 | 58 → 40 | booster on → off | 58 | 12, 0, 6, 15, 37 |
| Recovery → mixed 2502 | 6 | 41 → 40 | steer right → left | 141 | 74, 21, 58, 84, 15 |

All 15 R25 evaluation tapes and three pilot clean tapes passed file and
command digest checks. M1 and the two recovery controls matched their pilot
clean commands, terminal records and recorded RGB hashes. Those are repeats,
not three additional independent samples. All ten R25 side runs matched their
own clean opening. Four no-ops matched through termination: left for both
recovery seeds and mixed 2501, right for mixed 2502. Of six effective trials,
five first changed at 216; M1 left first changed at 217. The 39/80 changed
steering proposals compare forced steering to **live** proposals, not to the
clean trajectory after an override.

## Interpretation and cost

An identical reset and command history support a matched comparison at the
first difference under deterministic dynamics. The archive has whole-run RGB
hashes, not per-decision state proofs. Later commands can reflect different
observations; a later matching command does not re-establish a shared history.
Even the longer mixed 2502 prefix came with more clock mismatches than its
recovery control and no clean finish. Neither the first changed head nor the
mismatch count identifies a cause of failure. A button command also need not
have a physical effect. Two paired sampling seeds on one track cannot establish
that rehearsal helps or hurts in general.

Before scaling, test preservation on separately collected **training-only**
histories, then evaluate clean finishes independently. Do not fit these
prefixes, select a checkpoint against them or reuse this offset as fresh data.

Local arm64 CPU, archived KartSim pin `6c631c8ca1c8ad5986823602b1b5da181052a9e4`,
M1 SHA-256 `f6d12518f24f3cdcd530b4270705bbf80f24b44ca5a0b18645834d657bdb216e`.
The audit measured 0.006969 CPU s and 0.015250 wall s before writing the
summary; including launcher and imports, 0.28 CPU s and 0.56 wall s. Zero new
updates, races or replays. No upstream, checkout or simulator parity check.

## Verify the archived run

With the original private inputs and output, run
`just test --doctest-glob='camera-preservation.md' docs/research/camera-preservation.md -p no:cacheprovider`.
The output digest includes timings; a repeat should match the comparisons,
not that digest. This checks the recorded controls without opening RGB data.

```pycon
>>> import json
>>> from hashlib import sha256
>>> from pathlib import Path
>>> folder = Path("runs/camera-preservation")
>>> def digest(path):
...     return sha256(path.read_bytes()).hexdigest()
>>> assert (
...     digest(folder / "summary.json")
...     == "2b5b43f1557aeaf1f7f3e5895782eb51c03d9e5a66b5f2994a5fbf2b09989099"
... )
>>> report = json.loads((folder / "summary.json").read_bytes())
>>> assert digest(folder / "plan.json") == report["plan_sha256"]
>>> plan = json.loads((folder / "plan.json").read_bytes())
>>> assert digest(Path("scripts/camera_preservation.py")) == plan["script_sha256"]
>>> assert (
...     digest(Path("runs/camera-retention/summary.json"))
...     == plan["retention_sha256"]
...     == "373f018cfa6904a699549755285853d8a4a488d92ce77bdf3282e626558de706"
... )
>>> assert (
...     digest(Path("runs/camera-recovery-pilot/summary.json"))
...     == plan["pilot_sha256"]
...     == "0ddb8e4d30a5f575987766811ca091b8c03f1b9d6191126f12edec70a69d4a43"
... )
>>> rows = [report["vs_m1"][f"{arm}-{s}"] for s in (2501, 2502) for arm in ("recovery", "mixed")]
>>> rows.extend(report["recovery_vs_mixed"][s] for s in ("2501", "2502"))
>>> [(r["shared_prefix"], r["clock_mismatches"]) for r in rows]
[(6, 140), (6, 146), (6, 145), (11, 150), (15, 58), (6, 141)]
>>> checks = report["interventions"]
>>> len(checks), sum(r["changed"] for r in checks.values())
(10, 39)
>>> sorted(name for name, row in checks.items() if row["no_op"])
['mixed-2501-left', 'mixed-2502-right', 'recovery-2501-left', 'recovery-2502-left']

```

<!-- related-lessons:begin -->
## Related lessons

- [09 · Recovery](../learn/recovery.md)
<!-- related-lessons:end -->
