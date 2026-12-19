# Can a frozen driver finish a newly visited layout?

[Research log](../index.md) · [Road diversity](road-diversity.md) · [Difficulty](difficulty.md) · [Coverage contract](coverage-registry.md)

**Sometimes, not reliably.** The original eight-track generalist finished two
of eleven eligible layouts. The strongest individual checkpoint finished four.
Six different roads had at least one finish, but that union is not a single
policy's score. No candidate completed the panel.

## What was unseen?

This is an exploratory first visit to layouts **within the development side**
of the catalog. The themes may be familiar. None of the selected IDs appeared
in the 21 prior runnable layouts or the reviewed project scripts, research notes
or prepared track cache at selection. We cannot rule out unrecorded exposure
or shared segments. The 114-direction reserve, including its membership hash,
was not changed. No reserved geometry or driving result was used.

Use the pinned directory and training catalogue. Take standard forward speed
IDs with explicit admission, remove previous layouts and their reverse stems,
then sort by SHA256 of `layout-panel-v1:` followed by the ID. Choose the first
three in each of raw difficulty codes 2 through 5. Freeze all 12 IDs and seven
checkpoint hashes **before** reading their geometry. Reject repeated bytes or
whole-loop similarity ≥0.99 using the [previous scout's screen](novel-roads.md#before-driving)
against the 21 prior layouts and earlier panel entries. Freeze that screen
before loading any policy. No replacements. `village_R09` (2) scored 0.9998
against `wkc_R04` and was excluded. The other 11 passed this limited screen.
The entire panel is now development data. Repeating it is not a new first visit.

## All 77 official starts

The parent and six final checkpoints are the [paired reset study](road-diversity.md#paired-replications-seeds-6163)
models, fixed in advance. D = default reset schedule, H = 75% official resets
in training. No fine-tuning, model switching or action edits. Stock kart 0,
JS, pin `6c631c8`, official lap counts, evaluation seed 999, deterministic
feedback, default simulator assistance. Times are seconds; a dash means DNF.

| Layout | Code | Parent | D61 | H61 | D62 | H62 | D63 | H63 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `china_R06` | 2 | — | — | — | — | — | — | — |
| `village_R06` | 2 | — | — | — | 112.960 | 112.176 | 114.896 | — |
| `village_R05` | 3 | — | — | — | — | — | — | — |
| `ice_R04` | 3 | — | — | — | — | — | — | — |
| `china_R05` | 3 | — | 121.696 | — | — | 111.840 | — | 121.136 |
| `wkc_R05` | 4 | — | — | — | — | 238.528 | — | — |
| `wkc_R02` | 4 | 144.608 | — | — | 133.984 | 123.664 | 132.096 | — |
| `mine_R04` | 4 | 166.032 | — | — | — | — | — | — |
| `moonhill_R02` | 5 | — | — | — | — | — | — | — |
| `village_R13` | 5 | — | — | — | — | — | — | — |
| `mine_R03` | 5 | — | 230.944 | 215.840 | — | — | 220.080 | — |
| Finishes / 11 | | 2 | 2 | 1 | 2 | 4 | 3 | 1 |

The 15 finishes all replayed with identical full commands and times. The
remaining outcomes were 34 `noProgress`, 18 `stuck` and 10 `fell`. Repeated
attempts on the same roads are correlated. D finished 7/33 vs H 6/33; H won
only the seed-62 comparison and lost the other two. None retained the parent's
Mine R04 finish. The [original development panel](road-diversity.md) had tied
at 2/5 across all six models, illustrating why one fixed panel is insufficient.

## Reproduce offline

Supply the full pinned checkout in `KARTSIM_ROOT`, the [second scout](novel-roads.md)'s
workspace containing the 21 prior tracks and render helper, and trusted local
weights. `GENERALIST` is the compact eight-track parent. Use the three
`--start-study` output directories in seed order (61, 62, 63).

```bash
just first-visits --init "$GENERALIST" --studies runs/start-61 runs/start-62 runs/start-63 --previous runs/novel-roads/repeat/workspace --packs "$KARTSIM_ROOT/mirror/p3553" --out runs/first-visits
```

Plan SHA256 `edde379fe2bd1f929a6987a5a0368f8ce7d68b5a5f01e5f83daeba1d7c83c651`;
screen SHA256 `9d5c4bb9c091ef5c11eff0ac0e219ee0075ba5258200ceffa5da946d036d233c`.
A second isolated execution reproduced `plan.json`, `screen.json` and
`summary.json` byte for byte (summary SHA256
`a65689524b5f89872d40547346be5fa392eb4f07175978f6aa5d0e982b980876`).
This is a reproducibility check, not another independent sample. The initial
sparse-checkout attempt stopped before registration, without reading geometry
or evaluating a policy. Keep the workspace, inputs and game resources local.

<!-- related-lessons:begin -->
## Related lessons

- [11 · Transfer](../learn/transfer.md)
<!-- related-lessons:end -->
