# Watch eight AI drivers race on Village Highway

[Shared-world training](pack.md) · [Grid-size controls](grid-sweep.md) · [Evaluation](../learn/evaluation.md)

**All eight cars finished two laps without rescue in the same simulation.**
The local 3D spectator plays back the recorded race, not eight overlaid time
trials. It does not train a model or connect to a public game server.

## Watch locally

Run these commands from the `kartsim-gym` checkout. If you already have the
verified recording, skip the recording command. The spectator is local; this
page does not host the recording, game assets or a browser game.

```bash
just pack-replay --init "$EXPERT" --out runs/pack-replay-r37
just pack-watch --folder runs/pack-replay-r37 --kartsim-root "$KARTSIM_ROOT"
```

Open [127.0.0.1:8801](http://127.0.0.1:8801/) on the same machine. Select a
racer in the standings to follow it, use the driving camera for the chase
view, and drag the timeline to inspect the keys around a pass. Use `--port`
for a different loopback port. Stop the viewer with Ctrl-C.

- Both commands need the prepared local Home workspace at the pinned KartSim
  revision `6c631c8ca1c8ad5986823602b1b5da181052a9e4`, including Node and the
  installed client dependencies. The recording command requires the trusted
  Home Expert checkpoint with SHA256
  `222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786`.
  It refuses to overwrite an existing recording folder.
- For playback, `KARTSIM_ROOT` points to a checkout at the same revision with
  a **full local mirror**, not the `mirror/` subdirectory. The small simulation
  asset set can be insufficient for graphics, fonts and audio. Missing
  `aaa.pk` or `SourceHanSansCN-Bold.otf` is an asset problem, not a failed
  race. The viewer does not download missing packs.
- Keep `plan.json`, `shared.json`, `race.json` and `summary.json` together in
  the trusted local folder. The watcher checks their recorded digests and
  the race against the prepared track. It only serves on `127.0.0.1`.

## What happened in the race?

Each seat runs the same frozen 82-feature PPO expert on its own observations.
The grid is deterministic (reset 999), with practice kart 0, collisions and
slipstream enabled and catchup disabled. The drivers share weights, not inputs.
The expert has no explicit peer features. A close race does not establish
intentional passing, blocking or cooperation.

| Rank | Driver | Finish (s) | Draft bursts |
|---:|---|---:|---:|
| 1 | AI 1 | 102.528 | 7 |
| 2 | AI 7 | 103.008 | 13 |
| 3 | AI 8 | 103.152 | 10 |
| 4 | AI 2 | 103.168 | 9 |
| 5 | AI 5 | 103.232 | 11 |
| 6 | AI 3 | 103.792 | 12 |
| 7 | AI 4 | 105.552 | 4 |
| 8 | AI 6 | 106.992 | 1 |

There were 261 pair-contact ticks, not 261 distinct collisions, and 67 draft
bursts. This is one race with eight correlated seats, not eight independent
runs. The fastest and slowest times agree with the [earlier shared grid](grid-sweep.md).

## How the replay was checked

1. In one `PackEnv` world record all eight commands per decision and the shared
   clock, active seats, route distances, contact count, impacts, draft counts,
   rescue counts and finish clocks. Retired drivers must remain retired.
2. Start a fresh shared world, replay the simultaneous commands and require
   identical recorded packets. Run the installed race recorder in a disposable
   build tree with a tape driver, not a new model fit or a solo ghost merge.
3. Check seat IDs, ranks, finish times, retirements, key changes, draft bursts,
   contact total and route distance against the source. The viewer rounds
   geometry to millimetres. Retain the final odd tick: 6,687 physics ticks at
   16 ms, 3,344 decisions and 3,345 visual frames including reset.
4. Load the local `kart-race` file with the pinned viewer's `ReplaySource`.
   Check samples at the start, midpoint and end plus finish transitions. The
   browser smoke test loaded the 3D canvas and eight leaderboard entries,
   switched from AI 1 to AI 7, sought to 40 s with the input HUD, reached
   8/8 at 106.992 s, and returned to the opening with 0/8 finished.

Recording and verification took 28.93 CPU seconds including children, under
150 seconds. The local reference replay SHA256 was
`25bb47998158c9ecbe350bcb62eacda16e70c78a31c2b678ab93a88e72c46438`.
A new recording can differ in metadata and timing. Compare the measured race
and its own verification report, not only the complete file digest.

```bash
just test tests/test_pack_replay.py
```

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
