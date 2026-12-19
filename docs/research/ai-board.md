# What goes on the AI leaderboard?

[Research log](../index.md) · [Models and runs](records.md) · [Search vs driving](../learn/search.md)

**An input JSON, not the policy.** The browser plays a fixed sequence of
ordered key edges. A PPO driver can produce one, as can a search over inputs.
Neither is reacting to new observations during playback. Racing a published
KSV ghost is also different from [two drivers sharing physical contact](duel.md).

## Offline checks on village_R01

These files were replayed locally, **not submitted**. The inputs all use 16 ms
ticks, start slot 0, standard speed, personal boost and two laps. The source PPO
is the [home expert](records.md); the TAS run used its practice-kart inputs.
The separate kart-1398 run came from driving that stock kart with the same
policy, not relabelling a practice-kart recording.

| Local file | Kart | Bytes | Ticks / events | Simulator time | Browser selection |
|---|---:|---:|---:|---:|---|
| `offline-expert.json` | 0 | 367,683 | 6,415 / 4,502 | 102.640 s | Practice only |
| `offline-tas.json` | 0 | 362,353 | 6,373 / 4,359 | 101.968 s | Practice only |
| `stock-1398.json` | 1398 | 361,696 | 6,333 / 4,397 | 101.328 s | Candidate: search for `1398` |

All passed the pinned upstream input check and JS replay consumed every event.
Times here include the final physics tick; last input timestamps are 16 ms
earlier. A format check does **not** establish kart eligibility. The pinned
[stock picker](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/timeattack/ai-run-selection.ts#L22-L30)
requires a positive item ID and excludes system and cardboard karts. ID 0 is
not selectable. Switching to a different kart in the UI changes the physics.
No live catalog, uniqueness, finish or rank was verified.

## Manual entry, if you choose to publish

1. In the signed-in browser, open single-player → AI leaderboard (AI 榜).
2. Select `village_R01` and stock kart `1398` (`carbonBeatV1`) if available.
   Use a matching input file, not a checkpoint, raw action list, KSV or summary.
3. **Only if willing to share the run**, press Start (F5), choose
   `stock-1398.json` and let the browser run it. Logged-in players can download
   the original JSON and resulting KSV. Only a finished browser run ranks, on
   the AI board, not the ordinary player leaderboard. Times may differ locally.

The pinned [board rules](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/server-go/AI_RUNS.md)
accept standard [input files](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/FINGERING_STANDARD.md)
for `国服` p3553, at most 8 MiB and ten minutes at 8 or 16 ms. Each layout
uses its default laps, standard speed and solo rules. Automatic dual boost is
off; required taps must be explicit. Duplicate timelines for the same race
are rejected across accounts, including pending or unfinished records.
Compacting a file does not make it a different run. Use the existing entry
for a pending rerun. The deployed server may differ from this pin.

## Reproduce locally

Use a prepared workspace with kart 1398, the two full practice-kart fingerings
and `evaluate --kart 1398 --actions` output from the trusted home expert.

```bash
just board-candidate --expert "$EXPERT_INPUT" --tas "$TAS_INPUT" \
  --stock-actions "$STOCK_ACTIONS" --out runs/board-candidates
```

Omit `--stock-actions` for the two offline controls only. The helper calls the
upstream core exporter, checks that timing and edge order did not change,
then checks and replays each minimal file. It writes local JSON files and a
checksum report in a new folder. It does not sign in, submit, or publish files.

<!-- related-lessons:begin -->
## Related lessons

- [12 · TAS and search](../learn/search.md)
<!-- related-lessons:end -->
