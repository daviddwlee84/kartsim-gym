# Do Exceed choices switch on the independent eight-kart panel?

[Evaluation](../learn/evaluation.md) · [R109](rival-swap-replication.md) · [Target swap controls](rival-late-attribution.md)

**R110 · 2026-12-27 · Exceed flips: 0/4 usable events (0%).** The
standalone minimum of two usable events was met. All four were on
`china_R07`, and only one reached offset 46. [R109](rival-swap-replication.md)
still failed its coverage gate. No denominator combines the two studies.

## Registration

Before the first reset, write `plan.json` and record its SHA256:
`4917d04496f48ac705761c4e2bea0b8ea6868f91844b0e149df52f3e0bd09f11`.
Require this digest and matching regenerated rules to run. Screen all ten
starts in order: `china_R07` then `wkc_R04`, each with zero-based focal
slots 1, 2, 3, 5, 6. Use the R14 counterpart Eight 141 actor in every
other seat, frozen Set seed 41 with Home expert parent, JS `6c631c8`,
practice karts, reset 999, collision and slipstream on, catchup off.
No more than 20 resets including Lift; no additions or replacements.

Keep the [R106 first-approach definition](rival-fresh-approaches.md) at
128–1023. Reject duplicates against 54 earlier fixed prefixes, 39 approach
histories and earlier R110 starts. Match the full opening on Lift. Verify
target Forward to Neutral edits at offsets 0–15 and lower mean target
forward speed at 1–15. Include only common offsets after the first edit
through 95, stopping before either branch's first decision with focal or
target kart contact, rescue or retirement. At least one offset is needed.

The primary numerator counts each usable event at most once if a target-only
swap changes the greedy Exceed winner on either fixed ego history at any
common offset. Separately apply the stricter R109 first-divergence rule:
both anchors follow the opposite winner, with no divergence under target
masking, target zeroing, all-peer zeroing or the solo model. Keep other
rows and the ego input fixed. Seat identity follows the simulator's sorted
row list. No synthetic command is driven.

## Independent results

| Road | Screens | Pairs slowed | No usable time due to contact | Usable | Offset 46 observed | Exceed flips |
|---|---:|---:|---:|---:|---:|---:|
| `china_R07` | 5 | 4 | 0 | 4 | 1/4 | 0/4 |
| `wkc_R04` | 5 | 1 | 1 | 0 | 0 eligible | Undefined |
| R110 | 10 | 5 | 1 | 4 | 1/4 | 0/4 |

All ten screens ran. Five reached the cap without an approach; zero were
duplicates. The five pairs used 80 actual edits. All completed 96 decisions
without rescue or truncation, using **15/20 resets** including screens.
The remaining allowance was unused. Four common windows ended at contact,
one before any usable decision. Δv is Lift minus Normal in m/s. Contact
offsets below refer to the earliest focal or target contact on either branch.

| Road | Slot | Trigger | Target | Δv | Common offsets | First contact | Max centered Exceed change |
|---|---:|---:|---:|---:|---|---|---:|
| `china_R07` | 1 | Miss | — | — | — | — | — |
| `china_R07` | 2 | 197 | 6 | −9.999 | 1–8 | 9 | 0.000658 |
| `china_R07` | 3 | 560 | 7 | −2.991 | 1–2 | 3 | 0.000031 |
| `china_R07` | 5 | 217 | 1 | −5.362 | 1–95 | None | 0.004122 |
| `china_R07` | 6 | 204 | 4 | −5.358 | 1–19 | 20 | 0.001671 |
| `wkc_R04` | 1 | Miss | — | — | — | — | — |
| `wkc_R04` | 2 | Miss | — | — | — | — | — |
| `wkc_R04` | 3 | 262 | 5 | −5.784 | None | 0 | — |
| `wkc_R04` | 5 | Miss | — | — | — | — | — |
| `wkc_R04` | 6 | Miss | — | — | — | — | — |

On `wkc_R04` slot 3 touched slot 4 on the trigger decision in both arms.
The later speed check includes contact effects. The original R107 switch
was on this road at offset 46, so this sample gives no matching road-time
comparison. The only observation at 46 came from `china_R07` slot 5 and
showed no switch (0/1).

## Checks and limits

The archive supports a recount of the four usable events. It lacks the full
screening observations and both sets of control scores needed to independently
verify the first eligible trigger, score reconstruction and masked swaps.
The following control checks were made by the runner.

All 248 anchor queries across 124 dependent offsets reconstructed the
original logits and commands exactly. Masking the target made every swap
invariant. No offset was unresolved. Target rank differed at 12 offsets.
Each head exceeded the centered change threshold of 0.00001 on both
anchors at least once per usable event. Steering, acceleration, drift and
booster each flipped on **0/4** events. Neither one-sided nor reciprocal
flips occurred. The factual branches also agreed on every focal command
in the common window. There were no strict R109-style hits.

One event supplied 95 of 124 offsets. The four events share a road and
opponent, and the zero count cannot establish absence of the mechanism.
No post hoc starts were added. A future study of late effects would need
its own minimum number of windows reaching offset 46 before interpretation.

## Reproduce locally

Use the [R106 inputs](rival-fresh-approaches.md#reproduce-locally), R109
plan and summary and `r14-counterpart-a/out/study/eight/actor.pt`. Choose a
fresh output folder. The first invocation only freezes the rules; the second
requires their digest and will not restart a used directory.

```bash
OUT=runs/rival-eight-coverage-local
just rival-eight-coverage --archive "$ARCHIVE" --out "$OUT"
just rival-eight-coverage --archive "$ARCHIVE" --out "$OUT" --digest 4917d04496f48ac705761c4e2bea0b8ea6868f91844b0e149df52f3e0bd09f11
just test tests/test_rival_eight_coverage.py
```

8,960 world decisions including screening, 19.63 CPU seconds including
children, 16.28 s elapsed. Summary SHA256 including timing:
`5bd1a05936b8a0669d85944fdb0f25695256fc07edfc82531c9cf0f71550dd22`.

<!-- related-lessons:begin -->
## Related lessons

- [04 · Evaluation](../learn/evaluation.md)
<!-- related-lessons:end -->
